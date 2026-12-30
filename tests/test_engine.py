"""End-to-end test against a fake API server on localhost. No real key or internet needed."""
import json
import re
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run  # noqa: E402
from okf_v2.extract import check, extract  # noqa: E402
from okf_v2.llm import AllKeysDead, Pool, parse_json, parse_keys  # noqa: E402
from okf_v2.sources import chunks, load_book  # noqa: E402

SENTENCE = "Niacinamide at 4% reduces the appearance of hyperpigmentation in human skin."
PAGE = ("Niacinamide is a form of vitamin B3 that is widely used in topical products. " + SENTENCE +
        " It is generally well tolerated and it is stable over a broad range of pH values. "
        "Formulators add it to the water phase of emulsions after the emulsion has cooled down.")


class Fake(BaseHTTPRequestHandler):
    open = 0
    calls = []

    def log_message(self, *a):
        pass

    def reply(self, status, data, headers=()):
        body = json.dumps(data).encode()
        self.send_response(status)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if "NOMODEL" in self.headers.get("Authorization", ""):
            return self.reply(200, {"data": [{"id": "only-embed"}]})
        self.reply(200, {"data": [{"id": "text-embed"}, {"id": "test-chat"}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        key = self.headers.get("x-api-key") or self.headers["Authorization"].split()[1]
        Fake.calls.append((key, self.path, request, dict(self.headers)))
        if key == "HANG":
            time.sleep(1.5)
        if key.startswith("SLOT"):
            Fake.open += 1
            busy = Fake.open > 8
            time.sleep(0.05)
            Fake.open -= 1
            if busy:
                return self.reply(429, {"error": "you can run 8 requests at a time"})
        if key == "BUSY":
            return self.reply(503, {"error": "queue full"})
        if key == "BAD":
            return self.reply(401, {"error": "bad key BAD"})
        if key == "SLOW" and sum(c[0] == "SLOW" for c in Fake.calls) == 1:
            return self.reply(429, {}, [("retry-after", "0.2")])
        system = request.get("system") or request["messages"][0]["content"]
        user = request["messages"][-1]["content"]
        if "verdicts" in system:
            text = json.dumps({"verdicts": [{"i": x["i"], "supported": "stable" not in x["claim"]}
                                            for x in json.loads(user)]})
        else:
            fact = dict(type="efficacy", evidence="textbook_statement", conditions=["hyperpigmentation"],
                        ingredients=["Niacinamide", "Retinol"], topics=[])
            text = "```json\n" + json.dumps({"facts": [
                dict(fact, claim=SENTENCE, quote=SENTENCE),
                dict(fact, claim="Niacinamide at 10% reduces hyperpigmentation.", quote=SENTENCE),
                dict(fact, claim="Niacinamide cures all acne completely.",
                     quote="this sentence was invented by the model itself"),
                dict(fact, claim="Niacinamide is stable over a broad range of pH values.",
                     quote="it is stable over a broad range of pH values"),
            ]}) + "\n```"
        if "x-api-key" in {k.lower() for k in self.headers}:
            return self.reply(200, {"stop_reason": "end_turn",
                                    "content": [{"type": "text", "text": text}]})
        self.reply(200, {"choices": [{"finish_reason": "stop", "message": {"content": text}}]})


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"url=http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        Fake.calls.clear()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def books(self):
        pdf = self.root / "OKF_BOOKS" / "Book_A" / "03_OKF" / "pages"
        pdf.mkdir(parents=True)
        for n in (1, 2):
            (pdf / f"page_{n:04d}.md").write_text(
                f"---\ntype: Page\nbook: Book A\npage: {n}\n---\n\n# Book A - PDF page {n}\n\n"
                f"## Text\n\n{PAGE} Page variant {'one' if n == 1 else 'two'}.\n\n"
                "## Native PDF text\n\nDUPLICATE COPY\n", encoding="utf-8")
        epub = self.root / "OKF_BOOKS" / "Book_B"
        epub.mkdir()
        with zipfile.ZipFile(epub / "Book_B_OKF.zip", "w") as z:
            z.writestr("book/01/t.md", "---\ntype: topic\ntitle: Niacinamide\nbook: Book B\n"
                       f"chapter: Actives\n---\n\n# Niacinamide\n\n{PAGE}\n\n# Citations\n\n[1] x")

    def test_full_run_resume_and_no_key_leak(self):
        self.books()
        keys = f"custom:BAD {self.url}\ncustom:SLOW {self.url}\nanthropic:GOOD {self.url}\n"
        args = run.arguments(["--input", str(self.root / "OKF_BOOKS"), "--out", str(self.root / "out"),
                              "--workers", "1"])
        report = run.run(args, keys)
        self.assertTrue(report["complete"])
        self.assertEqual((report["books"], report["units"], report["failed"]), (2, 3, []))
        self.assertEqual(report["facts"], 3)             # one true fact per page/topic
        self.assertEqual(report["facts_rejected"], 9)    # wrong number, invented quote, judge
        self.assertIn("401", report["keys"][0]["dead"] + " 401")
        self.assertTrue(report["keys"][0]["dead"])
        bundle = self.root / "out" / "OKF_V2"
        concept = (bundle / "concepts/ingredients/niacinamide.md").read_text(encoding="utf-8")
        self.assertIn("[1] Book A", concept)
        self.assertIn("[2] Book B", concept)
        self.assertFalse((bundle / "concepts/ingredients/retinol.md").exists())  # not in the text
        everything = "".join(p.read_text(encoding="utf-8") for p in bundle.rglob("*") if p.is_file())
        self.assertNotIn("DUPLICATE COPY", everything)
        for secret in ("SLOW", "GOOD"):
            self.assertNotIn(secret, json.dumps(report))
        claude = [c for c in Fake.calls if c[0] == "GOOD"]
        if claude:
            self.assertEqual(claude[0][1], "/v1/messages")
            self.assertEqual(claude[0][2]["model"], "claude-opus-5-6")
            self.assertNotIn("temperature", claude[0][2])
        before = len(Fake.calls)
        again = run.run(args, keys)
        self.assertEqual((len(Fake.calls), again["facts"]), (before, 3))   # all from the cache

    def test_anthropic_request_and_reply(self):
        pool = Pool(parse_keys(f"anthropic:GOOD {self.url}"))
        reply, model = pool.json("sys", "Niacinamide page")
        self.assertEqual(model, "anthropic/claude-opus-5-6")
        self.assertTrue(reply["facts"])
        self.assertNotIn("temperature", Fake.calls[0][2])

    def test_all_keys_dead_still_builds(self):
        self.books()
        args = run.arguments(["--input", str(self.root / "OKF_BOOKS"), "--out", str(self.root / "out")])
        report = run.run(args, f"custom:BAD {self.url} model=m")
        self.assertFalse(report["complete"])
        self.assertIn("all keys stopped", report["stopped"])
        with self.assertRaises(AllKeysDead):
            Pool(parse_keys(f"custom:BAD {self.url} model=m")).json("s", "u")

    def test_bare_keys_are_recognised_and_paced(self):
        keys = parse_keys("hub_abc\ngsk_abc\nAIzaabc\nsk-or-abc\n")
        self.assertEqual([k.provider for k in keys], ["sybil", "groq", "gemini", "openrouter"])
        self.assertEqual(keys[0].url, "https://api.hub.sybil.com/v1")
        self.assertAlmostEqual(keys[0].gap, 60 / 9)

    def test_mixed_paste_like_the_rotator(self):
        account, warnings = "a" * 32, []
        paste = "\n".join([
            "# 1 === someone@example.com ===", "coa_" + "x" * 30, f"{account}:cfat_" + "y" * 30,
            "sk-or-v1-" + "z" * 30, "AQ." + "q" * 30, "cohere:" + "c" * 30, "tokenreply:sk-" + "t" * 30,
            "b" * 32 + ".secretpart12", "# [z.ai](https://z.ai)", "d" * 32 + ".secretpart34",
            "https://siliconflow.com/keys", "sk-" + "s" * 40, "# 2 === other ===", "sk-" + "u" * 40,
            '"hub_' + "h" * 30 + '",', "coa_" + "x" * 30])
        keys = parse_keys(paste, warn=warnings.append)
        self.assertEqual([k.provider for k in keys], ["coarena", "cloudflare", "openrouter", "gemini",
                         "cohere", "tokenreply", "zhipu", "zhipu", "siliconflow", "sybil"])
        self.assertIn(account, keys[1].url)
        self.assertTrue(keys[1].key.startswith("cfat_"))
        self.assertEqual(len(warnings), 1)              # the unnamed sk- key is not guessed
        self.assertNotIn("uuuu", warnings[0])

    def test_useless_keys_hand_over_to_a_good_one(self):
        pool = Pool(parse_keys(f"custom:NOMODEL {self.url}\ncustom:BUSY {self.url} model=m\n"
                               f"custom:BAD {self.url} model=m\ncustom:GOOD {self.url}"))
        for _ in range(6):
            reply, model = pool.json("sys", "Niacinamide page")
            self.assertEqual(model, "custom/test-chat")
        self.assertIn("no usable model", pool.keys[0].dead)
        self.assertEqual(sum(c[0] == "BUSY" for c in Fake.calls), 1)   # rests after failing
        self.assertIn("2 dropped", pool.summary())

    def test_a_stuck_key_is_raced_by_another(self):
        pool = Pool(parse_keys(f"custom:HANG {self.url} model=slow\ncustom:GOOD {self.url} model=fast"),
                    hedge_after=0.2)
        began = time.time()
        _, model = pool.json("sys", "Niacinamide page")
        self.assertEqual(model, "custom/fast")
        self.assertLess(time.time() - began, 1.2)
        pool.close()

    def test_provider_limit_on_open_requests(self):
        keys = parse_keys("\n".join(f"custom:SLOT{i} {self.url} model=m" for i in range(7)))
        for k in keys:
            k.provider, k.gap = "sybil", 0
        Fake.open = 0
        pool = Pool(keys, hedge_after=0)
        with ThreadPoolExecutor(max_workers=32) as ex:
            replies = list(ex.map(lambda _: pool.json("sys", "Niacinamide page"), range(32)))
        self.assertEqual(len(replies), 32)
        self.assertEqual(sum(k.limited for k in pool.keys), 0)
        pool.close()

    def test_units_and_qualifiers(self):
        for claim, quote in [
                ("The dose is 5 mg per application.", "The dose is 5 g per application."),
                ("Apply it for 30 days before testing.", "Apply it for 30 minutes before testing."),
                ("The filter is used at 5% in creams.", "The filter is used at up to 5% in creams."),
                ("The extract improves skin hydration.", "The extract may improve skin hydration."),
                ("The extract protects the skin cells.", "The extract protects the skin cells in vitro.")]:
            self.assertNotEqual(check(dict(claim=claim, quote=quote), quote), "", claim)
        quote = "The filter may be used at 5 to 10% in creams for 2 hours."
        self.assertEqual(check(dict(claim="The filter may be used at 5%-10% for 2 h.", quote=quote), quote), "")

    def test_missing_verdict_is_held_and_bad_reply_is_an_error(self):
        class Stub:
            def __init__(self, *replies):
                self.replies = list(replies)

            def json(self, system, user):
                return self.replies.pop(0), "stub/model"

        unit = dict(book="B", locator="PDF page 1", text=PAGE)
        found = {"facts": [dict(claim=SENTENCE, quote=SENTENCE)]}
        accepted, rejected = extract(Stub(found, {"verdicts": []}), unit)
        self.assertEqual(accepted, [])
        self.assertTrue(rejected[0]["reason"].startswith("held"))
        accepted, rejected = extract(Stub(found, {"verdicts": [{"i": "0", "supported": True}]}), unit)
        self.assertEqual(len(accepted), 1)
        accepted, rejected = extract(Stub(found), dict(unit, unchecked_ocr=True), judge=False)
        self.assertEqual((accepted, len(rejected)), ([], 1))
        with self.assertRaises(ValueError):
            extract(Stub({"answer": "none"}), unit)

    def test_tables_survive_and_image_ocr_is_marked(self):
        pages = self.root / "pages"
        pages.mkdir()
        (pages / "page_0001.md").write_text(
            f"---\ntype: Page\nbook: B\npage: 1\n---\n\n## Text\n\n{PAGE}\n\n| Filter | Max |\n|---|---|\n"
            f"| Avobenzone | 3% |\n\n## OCR text from page images (not checked)\n\n{PAGE}\n\n"
            "* [Table 1](/tables/x.md)\n", encoding="utf-8")
        units, _ = load_book("B", "folder", self.root)
        self.assertIn("| Avobenzone | 3% |", units[0]["text"])
        self.assertEqual([bool(u.get("unchecked_ocr")) for u in units], [False, True])
        rows = "\n".join(["| Filter | Max |", "|---|---|"] + [f"| filter {i} | {i}% |" for i in range(200)])
        parts = chunks(rows, 800)
        self.assertTrue(len(parts) > 1 and all(p.startswith("| Filter | Max |") for p in parts))
        self.assertEqual(sum(p.count("| filter ") for p in parts), 200)

    def test_checks_and_parsing(self):
        good = dict(claim=SENTENCE, quote=SENTENCE)
        self.assertEqual(check(good, PAGE), "")
        self.assertIn("negation", check(dict(claim="Niacinamide is safe for infants.",
                                             quote="Niacinamide is not safe for infants."),
                                        "Niacinamide is not safe for infants."))
        self.assertEqual(parse_json('<think>{x}</think> Sure: {"a": 1} bye'), {"a": 1})
        with self.assertRaises(ValueError):
            parse_keys("custom:abc url=http://evil.example.com/v1")
        self.assertEqual(parse_keys("nothing", warn=lambda m: None), [])


if __name__ == "__main__":
    unittest.main()
