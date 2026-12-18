"""
Optional LLM hook for the investigation prompt bar.

The deterministic parser in `query_engine` is always available and needs no keys.
If a chat-completions compatible endpoint is configured, prompts are first
sent to it for translation into a `QuerySpec`; anything that fails (no key, network
error, timeout, malformed or off-schema JSON) silently falls back to the parser.

The model only ever returns a JSON *spec*. It never writes SQL: the spec is validated
by `QuerySpec.from_dict` (strict whitelist) and compiled to SQL by `query_engine.to_sql`.

Environment variables (the hook is enabled only when the first three are all set):
    LLM_API_KEY    bearer token
    LLM_API_BASE   base URL of the API; `/chat/completions` is appended
    LLM_MODEL      model name passed through to the endpoint
    LLM_TIMEOUT_S  optional request timeout in seconds (default 8)
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from src.query_engine import (CHANNELS, LABELS, NUMERIC_FIELDS, OPS, RANK_METRICS, RULE_NAMES,
                              TIERS, QuerySpec, parse_prompt)

log = logging.getLogger(__name__)

REQUIRED_ENV = ("LLM_API_KEY", "LLM_API_BASE", "LLM_MODEL")
MAX_PROMPT_CHARS = 500

SYSTEM_PROMPT = f"""You translate a bank auditor's question into a JSON filter spec.
Reply with ONE JSON object and nothing else. Omit keys you do not need. Allowed keys:
  intent: "filter" | "top_accounts" | "compare"
  tiers: subset of {TIERS}
  rules: subset of {sorted(RULE_NAMES)}
  conditions: list of [field, op, number]; field in {sorted(NUMERIC_FIELDS)}, op in {sorted(OPS)}
              (amount is USD, triage and ml are 0-100 scores)
  foreign: true | false
  countries: ISO country codes, e.g. ["US", "KY"]
  channels: subset of {sorted(CHANNELS)}
  accounts: account ids such as "ACC00563"
  off_hours: true for 00:00-05:59
  date_from, date_to: "YYYY-MM-DD"
  label: one of {sorted(LABELS)} (ground-truth questions only)
  exceptions_only: true | false
  top_n: integer (with intent "top_accounts")
  rank_by: one of {sorted(RANK_METRICS)}
  limit: integer row cap
Never invent fields. Never write SQL."""


@dataclass
class Interpretation:
    spec: QuerySpec
    source: str          # "llm" | "rules"
    detail: str = ""


def llm_enabled() -> bool:
    return all(os.environ.get(k, "").strip() for k in REQUIRED_ENV)


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ```json fences)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def _call_endpoint(prompt: str) -> str:
    base = os.environ["LLM_API_BASE"].strip().rstrip("/")
    if not base.startswith(("https://", "http://localhost", "http://127.0.0.1")):
        raise ValueError("LLM_API_BASE must be an https URL (or a localhost endpoint)")
    body = json.dumps({
        "model": os.environ["LLM_MODEL"].strip(),
        "temperature": 0,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": prompt[:MAX_PROMPT_CHARS]}],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {os.environ['LLM_API_KEY'].strip()}"})
    timeout = float(os.environ.get("LLM_TIMEOUT_S", "8"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - configured https endpoint
        payload = json.loads(resp.read().decode("utf-8"))
    return payload["choices"][0]["message"]["content"]


def interpret(prompt: str, use_llm: bool = True) -> Interpretation:
    """Translate a prompt into a validated QuerySpec, preferring the LLM when configured."""
    prompt = (prompt or "").strip()
    if use_llm and llm_enabled() and prompt:
        try:
            spec = QuerySpec.from_dict(_extract_json(_call_endpoint(prompt)))
            return Interpretation(spec=spec, source="llm", detail="Interpreted by the configured LLM endpoint.")
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, TypeError,
                ValueError, json.JSONDecodeError) as exc:
            log.warning("LLM interpretation failed, using deterministic parser: %s", exc)
            return Interpretation(spec=parse_prompt(prompt), source="rules",
                                  detail="LLM endpoint unavailable - used the deterministic parser.")
    return Interpretation(spec=parse_prompt(prompt), source="rules",
                          detail="Deterministic parser (no API key required).")
