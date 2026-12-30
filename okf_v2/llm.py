"""One pool for many providers and many keys: rotation, cooldown, failover."""
import json
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import requests

from .providers import HINTS, KNOWN, PREFIXES

# provider -> (base url, model name patterns tried in order against the /models list)
PROVIDERS = {
    "openai": ("https://api.openai.com/v1", [r"mini", r"gpt"]),
    "openrouter": ("https://openrouter.ai/api/v1",
                   [r"llama-3\.3-70b.*:free", r"gpt-oss-120b.*:free", r":free"]),
    "groq": ("https://api.groq.com/openai/v1",
             [r"llama-3\.3-70b", r"gpt-oss-120b", r"llama.*70b", r"qwen"]),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai",
               [r"gemini-[\d.]+-flash$", r"flash-latest", r"flash"]),
    "mistral": ("https://api.mistral.ai/v1", [r"small-latest", r"medium-latest", r"mistral"]),
    "deepseek": ("https://api.deepseek.com/v1", [r"chat", r"deepseek"]),
    "together": ("https://api.together.xyz/v1", [r"Llama-3\.3-70B.*Turbo", r"70B"]),
    "cerebras": ("https://api.cerebras.ai/v1", [r"gpt-oss-120b", r"llama.*70b", r"qwen"]),
    "nvidia": ("https://integrate.api.nvidia.com/v1", [r"llama-3\.3-70b", r"70b"]),
    "cloudflare": (None, [r"llama-3\.3-70b", r"llama"]),      # needs url=.../ai/v1
    "anthropic": ("https://api.anthropic.com/v1", []),
    "custom": (None, [r"."]),                                  # any OpenAI-compatible server
}
RPM = {}
for _name, (_url, _models, _rpm) in KNOWN.items():
    RPM[_name] = _rpm
    _base, _patterns = PROVIDERS.get(_name, (_url, [r"flash|llama|qwen|gemma|mistral|gpt-oss|deepseek"]))
    PROVIDERS[_name] = (_base, [rf"^{re.escape(m)}$" for m in _models] + _patterns)
ANTHROPIC_MODEL = "claude-opus-5-6"
NOT_CHAT = re.compile(r"embed|whisper|tts|audio|image|vision-only|guard|moderation|rerank|transcri", re.I)


class AllKeysDead(RuntimeError):
    """Every key was rejected or has no credit: stop the run, keep what is done."""


class UnitFailed(RuntimeError):
    """This one request could not be completed; other requests may still work."""


class KeyUnusable(RuntimeError):
    """This key cannot serve any request; use another one."""


class Key:
    def __init__(self, provider, key, model=None, url=None, number=0):
        if provider not in PROVIDERS:
            raise ValueError(f"line {number}: unknown provider '{provider}'")
        base = url or PROVIDERS[provider][0]
        if not base:
            raise ValueError(f"line {number}: provider '{provider}' needs url=https://...")
        if not base.startswith("https://") and not re.match(r"http://(127\.0\.0\.1|localhost)[:/]", base):
            raise ValueError(f"line {number}: url must be https (a key is sent to it)")
        self.provider, self.key, self.model = provider, key, model
        self.url = base.rstrip("/")
        self.name = f"{provider}#{number}"                     # never the key itself
        self.ready_at, self.dead, self.busy = 0.0, "", 0
        self.fixed, self.bad_models = bool(model), set()
        self.fails, self.latency = 0, 0.0              # fails in a row, seconds per reply
        self.ok = self.errors = self.limited = self.strikes = 0
        self.gap = 60 / RPM[provider] if RPM.get(provider) else 0     # stay under the free limit


def detect(secret):
    """provider for a key pasted without a 'provider:' prefix, or ''."""
    for prefixes, provider in PREFIXES:
        if secret.startswith(prefixes):
            return provider
    return ""


def _hint(text):
    """provider named by a comment, heading or website line, or None."""
    low = text.lower()
    for word, provider in HINTS.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", low):
            return provider
    for provider in PROVIDERS:
        if provider != "custom" and re.search(rf"(?<![a-z0-9]){provider}(?![a-z0-9])", low):
            return provider
    return None


def parse_keys(text, warn=print):
    """Keys from a mixed paste, the way the llmapiworld rotator accepts them.

    Bare keys, `provider:key`, `ACCOUNT_ID:token` (Cloudflare), headings and website lines that
    name the provider of the keys below them. Lines that cannot be identified are skipped and
    reported by number: a key is never sent to a provider it was not shown to belong to.
    """
    keys, skipped, seen = [], [], set()
    context = account = None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip().strip("\"'").rstrip(",").strip("\"'")
        if not line:
            continue
        cloudflare = re.search(r"dash\.cloudflare\.com/([0-9a-f]{32})", line, re.I)
        if cloudflare:
            account = cloudflare.group(1)
        low = line.lower()
        if line.startswith("#") or low.startswith(("http://", "https://")):
            found = _hint(line)
            if found or "===" in line:                # "=== name ===" starts a new account
                context = found
            continue
        if low.startswith(("curl ", "-h ", "-d ", "--")):
            continue
        head, *options = line.split("#", 1)[0].split()
        extra = dict(o.split("=", 1) for o in options if "=" in o)
        first, colon, rest = head.partition(":")
        provider = secret = own_account = None
        if colon and first.lower() in PROVIDERS:
            provider, secret = first.lower(), rest
        elif colon and re.fullmatch(r"[0-9a-f]{32}", first, re.I):
            provider, secret, own_account = "cloudflare", rest, first
        elif not options or extra:
            if re.fullmatch(r"[0-9a-f]{32}", head, re.I) and context in (None, "cloudflare"):
                account = head                        # an account id on its own line
                continue
            provider, secret = detect(head), head
            if not provider and re.fullmatch(r"[0-9a-f]{32}\.[A-Za-z0-9_-]{8,}", head, re.I):
                provider = "ollama" if context == "ollama" else "zhipu"
            if not provider and context and re.fullmatch(r"[A-Za-z0-9_.-]{24,}", head):
                provider = context
        if not provider:
            if len(line) >= 24 and " " not in line:
                skipped.append(number)
            else:
                context = _hint(line) or context      # a short heading such as "siliconflow"
            continue
        url = extra.get("url")
        if provider == "cloudflare" and not url:
            if ":" in secret:                         # cloudflare:ACCOUNT:token
                own_account, secret = secret.split(":", 1)
            own_account = own_account or account
            if not own_account:
                skipped.append(number)
                continue
            url = f"https://api.cloudflare.com/client/v4/accounts/{own_account}/ai/v1"
        if secret and (provider, secret, url) not in seen:
            seen.add((provider, secret, url))
            keys.append(Key(provider, secret, extra.get("model"), url, number))
    if skipped:
        warn(f"Skipped {len(skipped)} line(s), provider unknown (write provider:KEY): "
             f"line {', '.join(map(str, skipped))}")
    return keys


def parse_json(text):
    """The first JSON object in a model reply (code fences and chatter are ignored)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object in the reply")


# requests a provider accepts at the same time: (per key, all its keys together)
LIMITS = {"sybil": (2, 8)}


class Pool:
    def __init__(self, keys, timeout=90, attempts=12, sleep=time.sleep, hedge_after=25,
                 deadline=180):
        if not keys:
            raise ValueError("no API keys given")
        self.keys, self.timeout, self.attempts, self.sleep = keys, timeout, attempts, sleep
        self.lock = threading.Lock()
        self.hedge_after, self.deadline = hedge_after, deadline
        self.hedger = ThreadPoolExecutor(max_workers=96)

    def _free(self, key):
        """False while the provider already has as many requests open as it allows."""
        if key.provider not in LIMITS:
            return True
        per_key, together = LIMITS[key.provider]
        return key.busy < per_key and \
            sum(k.busy for k in self.keys if k.provider == key.provider) < together

    def _spare(self):
        now = time.time()
        with self.lock:
            return any(not k.dead and not k.busy and k.ready_at <= now and self._free(k)
                       for k in self.keys)

    def _take(self, avoid):
        """(key, seconds spent queueing for a free slot)."""
        queued = 0.0
        while True:
            with self.lock:
                alive = [k for k in self.keys if not k.dead]
                if not alive:
                    raise AllKeysDead("; ".join(f"{k.name}: {k.dead}" for k in self.keys))
                now = time.time()
                rested = [k for k in alive if k.ready_at <= now]
                ready = [k for k in rested if self._free(k)]
                if ready:
                    key = min(ready, key=lambda k: (k.name in avoid, k.fails, k.busy, k.latency,
                                                    k.ok + k.errors))
                    key.busy += 1
                    key.ready_at = now + key.gap
                    return key, queued
                wait = 0.2 if rested else min(k.ready_at for k in alive) - now
            pause = min(max(wait, 0.1), 5)
            self.sleep(pause)
            queued += pause if rested else 0.0

    def _rest(self, key, seconds=10):
        """A failing key waits longer each time, so healthy keys get the work."""
        key.fails += 1
        key.ready_at = time.time() + min(seconds * 2 ** (key.fails - 1), 600)
        if key.fails >= 6 and not key.ok:
            key.dead = "failed 6 times and never worked"

    def summary(self):
        now = time.time()
        with self.lock:
            dead = [k for k in self.keys if k.dead]
            resting = [k for k in self.keys if not k.dead and k.ready_at > now + 2]
            used = {}
            for k in self.keys:
                if k.ok:
                    used[k.provider] = used.get(k.provider, 0) + k.ok
        best = ", ".join(f"{p} {n}" for p, n in sorted(used.items(), key=lambda x: -x[1])[:6])
        return (f"keys: {len(self.keys) - len(dead) - len(resting)} ready, {len(resting)} resting, "
                f"{len(dead)} dropped | replies: {best or 'none yet'}")

    def _pick_model(self, key):
        if key.model:
            return key.model
        if key.provider == "anthropic":
            key.model = ANTHROPIC_MODEL
            return key.model
        r = requests.get(f"{key.url}/models", headers={"Authorization": f"Bearer {key.key}"},
                         timeout=60)
        listed = KNOWN.get(key.provider, (None, [], 0))[1]
        listed = [m for m in listed if m not in key.bad_models]
        if r.status_code not in (200, 401, 402, 403) and listed:
            key.model = listed[0]                    # this server has no model list
            return key.model
        r.raise_for_status()
        data = r.json()
        rows = data.get("data", data) if isinstance(data, dict) else data
        ids = [str(m.get("id", "")).removeprefix("models/") for m in rows]
        ids = [i for i in ids if i and not NOT_CHAT.search(i) and i not in key.bad_models]
        anything = [r"flash|llama|qwen|gemma|mistral|gpt-oss|deepseek|glm|kimi|mimo|nemotron|command|gpt",
                    r"."]
        for pattern in PROVIDERS[key.provider][1] + anything:
            found = sorted(i for i in ids if re.search(pattern, i, re.I))
            if found:
                key.model = found[-1]
                return key.model
        key.dead = "no usable model listed; add model=NAME"
        raise KeyUnusable(f"{key.name}: {key.dead}")

    def _send(self, key, model, system, user):
        if key.provider == "anthropic":
            headers = {"x-api-key": key.key, "anthropic-version": "2023-06-01",
                       "content-type": "application/json"}
            body = {"model": model, "max_tokens": 16000, "system": system,
                    "messages": [{"role": "user", "content": user}],
                    "output_config": {"effort": "medium"}}
            if model.startswith(("claude-opus-5", "claude-sonnet-5-", "claude-fable-5")):
                headers["anthropic-beta"] = "server-side-fallback-2026-07-01"
                body["fallbacks"] = "default"
            return requests.post(f"{key.url}/messages", headers=headers, json=body,
                                 timeout=self.timeout)
        body = {"model": model, "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]}
        return requests.post(f"{key.url}/chat/completions", json=body, timeout=self.timeout,
                             headers={"Authorization": f"Bearer {key.key}"})

    @staticmethod
    def _text(key, data):
        if key.provider == "anthropic":
            if data.get("stop_reason") != "end_turn":
                raise ValueError(f"stop_reason={data.get('stop_reason')}")
            return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("reply cut off (finish_reason=length)")
        return choice["message"]["content"] or ""

    def close(self):
        self.hedger.shutdown(wait=False, cancel_futures=True)

    def json(self, system, user):
        """Returns (object, 'provider/model'). A slow request gets a second key racing it."""
        if not self.hedge_after or len(self.keys) < 2:
            return self._ask(system, user)
        first = self.hedger.submit(self._ask, system, user)
        if wait([first], timeout=self.hedge_after).done or not self._spare():
            return first.result()                   # no idle key: a second request only adds load
        pending, error = {first, self.hedger.submit(self._ask, system, user)}, None
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    return future.result()          # the first good answer wins
                except AllKeysDead:
                    raise
                except Exception as e:
                    error = e
        raise error

    def _ask(self, system, user):
        """Ask until one key gives a parsable JSON object, or the time for this request is up."""
        tried, last, failures, bad_requests = set(), "", 0, 0
        end = time.time() + self.deadline
        while failures < self.attempts and time.time() < end:
            key, queued = self._take(tried)
            end += queued                                # waiting in our own queue is not the page's fault
            tried.add(key.name)
            try:
                model = self._pick_model(key)
                began = time.time()
                r = self._send(key, model, system, user)
                status = r.status_code
                if status == 200:
                    value = parse_json(self._text(key, r.json()))
                    key.ok += 1
                    key.strikes = key.fails = 0
                    took = time.time() - began
                    key.latency = took if not key.latency else 0.7 * key.latency + 0.3 * took
                    return value, f"{key.provider}/{model}"
                last = f"{key.name} HTTP {status}: {r.text[:200]}".replace(key.key, "***")
                key.errors += 1
                if status in (401, 402, 403):
                    key.dead = f"HTTP {status} (bad key or no credit)"
                    continue
                elif status == 429:                      # waiting is not a failure of the request
                    key.limited += 1
                    if re.search(r"at a time|at once|concurren", r.text, re.I):
                        key.ready_at = time.time() + 5   # too many open requests, the key is fine
                        continue
                    key.strikes += 1
                    try:
                        wait = float(r.headers.get("retry-after", ""))
                    except ValueError:
                        wait = min(30 * 2 ** (key.strikes - 1), 900)
                    key.ready_at = time.time() + wait
                    if key.strikes > 8:
                        key.dead = "rate limit never recovered"
                    continue
                elif status == 404:
                    key.bad_models.add(model)
                    if key.fixed or key.provider == "anthropic" or len(key.bad_models) >= 4:
                        key.dead = f"HTTP 404: model '{model}' or url not found"
                    else:
                        key.model = None                  # try the provider's next model
                    continue
                elif status in (400, 413, 422):          # usually the request, not the key
                    bad_requests += 1
                    if bad_requests >= 3:
                        raise UnitFailed(last)
                else:
                    self._rest(key, 5)
                failures += 1
            except KeyUnusable as e:
                last = str(e)
            except requests.HTTPError as e:              # from the /models call
                key.errors += 1
                failures += 1
                code = e.response.status_code
                last = f"{key.name} /models HTTP {code}"
                if code in (401, 402, 403, 404):
                    key.dead = last
                    failures -= 1
                else:
                    self._rest(key, 30)
            except requests.RequestException as e:
                key.errors += 1
                failures += 1
                self._rest(key)                          # timeout = stuck in a queue
                last = f"{key.name} network: {type(e).__name__}"
            except (ValueError, KeyError, IndexError, TypeError) as e:
                key.errors += 1
                failures += 1
                last = f"{key.name} bad reply: {e}".replace(key.key, "***")
                self._rest(key, 2)
            finally:
                with self.lock:
                    key.busy -= 1
        raise UnitFailed(last or "no key answered in time")

    def stats(self):
        return [dict(key=k.name, model=k.model, ok=k.ok, errors=k.errors, rate_limited=k.limited,
                     dead=k.dead) for k in self.keys]
