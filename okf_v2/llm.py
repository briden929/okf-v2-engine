"""One pool for many providers and many keys: rotation, cooldown, failover."""
import json
import re
import threading
import time

import requests

from .providers import KNOWN, PREFIXES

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
        self.ok = self.errors = self.limited = self.strikes = 0
        self.gap = 60 / RPM[provider] if RPM.get(provider) else 0     # stay under the free limit


def detect(secret):
    """provider for a key pasted without a 'provider:' prefix, or ''."""
    for prefixes, provider in PREFIXES:
        if secret.startswith(prefixes):
            return provider
    return ""


def parse_keys(text):
    """Lines of `provider:API_KEY [model=NAME] [url=BASE]`. '#' starts a comment."""
    keys = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        head, *options = line.split()
        provider, _, secret = head.partition(":")
        if provider.lower() not in PROVIDERS:
            found = detect(head)                      # a bare key, as copied from the website
            if not found:
                raise ValueError(f"line {number}: unknown key type, write provider:API_KEY")
            provider, secret = found, head
        extra = dict(o.split("=", 1) for o in options if "=" in o)
        if secret:
            keys.append(Key(provider.lower(), secret, extra.get("model"), extra.get("url"), number))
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


class Pool:
    def __init__(self, keys, timeout=180, attempts=8, sleep=time.sleep):
        if not keys:
            raise ValueError("no API keys given")
        self.keys, self.timeout, self.attempts, self.sleep = keys, timeout, attempts, sleep
        self.lock = threading.Lock()

    def _take(self, avoid):
        while True:
            with self.lock:
                alive = [k for k in self.keys if not k.dead]
                if not alive:
                    raise AllKeysDead("; ".join(f"{k.name}: {k.dead}" for k in self.keys))
                now = time.time()
                ready = [k for k in alive if k.ready_at <= now]
                if ready:
                    key = min(ready, key=lambda k: (k.name in avoid, k.busy, k.ok + k.errors))
                    key.busy += 1
                    key.ready_at = now + key.gap
                    return key
                wait = min(k.ready_at for k in alive) - now
            self.sleep(min(max(wait, 0.1), 30))

    def _pick_model(self, key):
        if key.model:
            return key.model
        if key.provider == "anthropic":
            key.model = ANTHROPIC_MODEL
            return key.model
        r = requests.get(f"{key.url}/models", headers={"Authorization": f"Bearer {key.key}"},
                         timeout=60)
        listed = KNOWN.get(key.provider, (None, [], 0))[1]
        if r.status_code not in (200, 401, 402, 403) and listed:
            key.model = listed[0]                    # this server has no model list
            return key.model
        r.raise_for_status()
        data = r.json()
        rows = data.get("data", data) if isinstance(data, dict) else data
        ids = [str(m.get("id", "")).removeprefix("models/") for m in rows]
        ids = [i for i in ids if i and not NOT_CHAT.search(i)]
        for pattern in PROVIDERS[key.provider][1]:
            found = sorted(i for i in ids if re.search(pattern, i, re.I))
            if found:
                key.model = found[-1]
                return key.model
        raise UnitFailed(f"{key.name}: no usable model listed; add model=NAME")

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

    def json(self, system, user):
        """Ask until one key gives a parsable JSON object. Returns (object, 'provider/model')."""
        tried, last, failures, bad_requests = set(), "", 0, 0
        while failures < self.attempts:
            key = self._take(tried)
            tried.add(key.name)
            try:
                model = self._pick_model(key)
                r = self._send(key, model, system, user)
                status = r.status_code
                if status == 200:
                    value = parse_json(self._text(key, r.json()))
                    key.ok += 1
                    key.strikes = 0
                    return value, f"{key.provider}/{model}"
                last = f"{key.name} HTTP {status}: {r.text[:200]}".replace(key.key, "***")
                key.errors += 1
                if status in (401, 402, 403):
                    key.dead = f"HTTP {status} (bad key or no credit)"
                elif status == 429:                      # waiting is not a failure of the request
                    key.limited += 1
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
                    key.dead = f"HTTP 404: model '{model}' or url not found"
                elif status in (400, 413, 422):          # usually the request, not the key
                    bad_requests += 1
                    if bad_requests >= 3:
                        raise UnitFailed(last)
                else:
                    key.ready_at = time.time() + 5
                failures += 1
            except requests.HTTPError as e:              # from the /models call
                key.errors += 1
                failures += 1
                code = e.response.status_code
                last = f"{key.name} /models HTTP {code}"
                if code in (401, 402, 403, 404):
                    key.dead = last
                else:
                    key.ready_at = time.time() + 30
            except requests.RequestException as e:
                key.errors += 1
                failures += 1
                key.ready_at = time.time() + 10
                last = f"{key.name} network: {type(e).__name__}"
            except (ValueError, KeyError, IndexError, TypeError) as e:
                key.errors += 1
                failures += 1
                last = f"{key.name} bad reply: {e}".replace(key.key, "***")
            finally:
                with self.lock:
                    key.busy -= 1
        raise UnitFailed(last or "no attempt succeeded")

    def stats(self):
        return [dict(key=k.name, model=k.model, ok=k.ok, errors=k.errors, rate_limited=k.limited,
                     dead=k.dead) for k in self.keys]
