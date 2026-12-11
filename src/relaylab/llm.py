"""Ollama client with an append-only on-disk cache, so every run is reproducible and resumable."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434"


class LLM:
    def __init__(self, model: str, cache_path: Path, url: str = OLLAMA_URL):
        self.model = model
        self.url = url.rstrip("/")
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec
        self.hits = 0
        self.calls = 0

    def _key(self, prompt: str, system: str, options: dict) -> str:
        raw = json.dumps([self.model, system, prompt, sorted(options.items())], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def generate(self, prompt: str, system: str = "", temperature: float = 0.0, seed: int = 0,
                 num_predict: int = 160, retries: int = 3) -> str:
        options = {"temperature": temperature, "seed": seed, "num_predict": num_predict}
        key = self._key(prompt, system, options)
        with self._lock:
            if key in self._cache:
                self.hits += 1
                return self._cache[key]["response"]
        body = {"model": self.model, "prompt": prompt, "system": system, "stream": False, "options": options}
        last: Exception | None = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    f"{self.url}/api/generate",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                t0 = time.time()
                resp = json.loads(urllib.request.urlopen(req, timeout=600).read())
                text = resp["response"].strip()
                rec = {
                    "key": key,
                    "model": self.model,
                    "system": system,
                    "prompt": prompt,
                    "options": options,
                    "response": text,
                    "latency_s": round(time.time() - t0, 3),
                    "eval_count": resp.get("eval_count"),
                }
                with self._lock:
                    self._cache[key] = rec
                    with self.cache_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    self.calls += 1
                return text
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last = exc
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Ollama call failed after {retries} attempts: {last}")
