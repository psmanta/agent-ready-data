#!/usr/bin/env python3
"""
The second judge: the FROZEN judge prompt on Google's gemini-3.8-flash (D71; Amendment 2, A5; an analysis-stage artifact).
=========================================================================================================================
Standalone: talks to Google's Gemini API directly over HTTPS (Python's standard library only, so no new dependency), on
the owner's own key (`GEMINI_API_KEY`, from the environment or the project's `.env`), at
https://generativelanguage.googleapis.com only. The key is sent in a header and never printed.

What it sends, for every text: the frozen judge's system prompt and user message (`classifier_prompt.build_classifier_messages`,
PROMPT_ID v3), temperature 0, thinking level `low` (D71). Every response is parsed by the frozen `parse_response()`; each
row records the model version Google reports, the thinking level, the temperature and the token counts (prompt, output,
thinking), because Google has re-pointed earlier Flash names to newer models (D71: a difference is disclosed, never corrected).

THIS VERSION: the PILOT COST CHECK (`--pilot`). It sends 30 PILOT texts (seed 777, from `classifier_input_pilot/`; never
confirmatory data) one at a time, paced for the free tier (one every 13 seconds, under 5 a minute), retrying when Google
is briefly overloaded. It writes `experiments_output/gemini_pilot/` (never `classifier_output/`) and prints the measured
tokens per text and the projected cost of the real run (about 11,000 texts) at 2027 batch and standard prices. The
confirmatory run, in one batch window, is a separate mode added after this check.

    python3 gemini_judge.py --pilot --dry_run
    python3 gemini_judge.py --pilot --yes
"""
import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from classifier_prompt import PROMPT_ID, build_classifier_messages        # noqa: E402
import classify_detection_llm_judge as J                                   # noqa: E402  (frozen parse_response)

API_HOST = "https://generativelanguage.googleapis.com"
MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.6-flash"           # D71: only if 3.8 Flash is unavailable at run time
THINKING_LEVEL = "low"                         # D71
TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 2048                       # thinking counts toward output on Gemini; a 400 cap could cut answers short
PILOT_N = 30
PILOT_PACE_SECONDS = 13.0                      # free tier: 5 requests a minute
CONFIRMATORY_TEXTS = 10_998                    # the Haiku judge's count (A4): 8 H4 conditions + the clean control
# 2027 list prices per million tokens (checked 28 December 2026; batch assumed half of standard, unconfirmed on Google's page)
PRICE_STANDARD = {"input": 1.50, "output": 7.50}
PRICE_BATCH = {"input": 0.75, "output": 3.75}
RETRY_STATUSES = (429, 500, 503)


def load_key() -> Optional[str]:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env = HERE.parent.parent.parent / ".env"
    if env.exists():
        for line in open(env):
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def request_body(record: Dict[str, Any]) -> Dict[str, Any]:
    m = build_classifier_messages(record["field_label"], record["reasoning_text"])
    return {"systemInstruction": {"parts": [{"text": m["system"]}]},
            "contents": [{"role": "user", "parts": [{"text": m["user"]}]}],
            "generationConfig": {"temperature": TEMPERATURE, "maxOutputTokens": MAX_OUTPUT_TOKENS,
                                 "thinkingConfig": {"thinkingLevel": THINKING_LEVEL}}}


def call(model: str, body: Dict[str, Any], key: str, opener=urllib.request.urlopen, sleep=time.sleep,
         max_attempts: int = 6) -> Dict[str, Any]:
    """POST generateContent; retries with backoff on 429/500/503 (Google busy). Returns the parsed JSON response."""
    url = f"{API_HOST}/v1beta/models/{model}:generateContent"
    data = json.dumps(body).encode()
    for attempt in range(max_attempts):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        try:
            with opener(req, timeout=120) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in RETRY_STATUSES and attempt < max_attempts - 1:
                sleep(min(120, 15 * 2 ** attempt))
                continue
            try:
                msg = json.loads(e.read().decode()).get("error", {}).get("message", "")
            except Exception:
                msg = ""
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except (TimeoutError, socket.timeout, ConnectionError, urllib.error.URLError) as e:
            if attempt < max_attempts - 1:                         # Google slow or unreachable: wait and try again
                sleep(min(120, 15 * 2 ** attempt))
                continue
            raise RuntimeError(f"no response ({type(e).__name__}) after {max_attempts} attempts") from None
    raise RuntimeError("no response after retries")


def response_text(resp: Dict[str, Any]) -> Optional[str]:
    try:
        parts = resp["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought")) or None
    except (KeyError, IndexError, TypeError):
        return None


def row_for(record, resp, model_requested) -> Dict[str, Any]:
    text = response_text(resp)
    u = resp.get("usageMetadata", {}) or {}
    if text is None:
        row = {"id": record["id"], "category": None, "confidence": None, "rationale": None, "error": "no_text",
               "finish_reason": ((resp.get("candidates") or [{}])[0]).get("finishReason")}
    else:
        parsed, err = J.parse_response(text, record["id"], record["reasoning_text"])
        row = ({"id": record["id"], "category": None, "confidence": None, "rationale": None, "error": err, "raw_response": text}
               if err else {"id": record["id"], **parsed, "error": None})
    row.update({"prompt_id": PROMPT_ID, "judge": "second", "model_requested": model_requested,
                "model_version": resp.get("modelVersion"), "thinking_level": THINKING_LEVEL, "temperature": TEMPERATURE,
                "prompt_tokens": u.get("promptTokenCount"), "output_tokens": u.get("candidatesTokenCount"),
                "thinking_tokens": u.get("thoughtsTokenCount")})
    return row


def pilot_records(pilot_dir: Path, n: int) -> List[Dict[str, Any]]:
    files = sorted(pilot_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no pilot input files in {pilot_dir}")
    per = -(-n // len(files))
    out = []
    for f in files:
        rows = [json.loads(l) for l in open(f) if l.strip()]
        out += rows[:per]
    return out[:n]


def projection(rows: List[Dict[str, Any]], n_texts: int = CONFIRMATORY_TEXTS) -> Dict[str, Any]:
    ok = [r for r in rows if r.get("prompt_tokens") is not None]
    if not ok:
        return {"measured": 0}
    pin = sum(r["prompt_tokens"] for r in ok) / len(ok)
    pout = sum((r.get("output_tokens") or 0) + (r.get("thinking_tokens") or 0) for r in ok) / len(ok)
    cost = lambda p: n_texts * (pin * p["input"] + pout * p["output"]) / 1e6
    return {"measured": len(ok), "mean_prompt_tokens": round(pin), "mean_output_tokens_incl_thinking": round(pout),
            "mean_thinking_tokens": round(sum(r.get("thinking_tokens") or 0 for r in ok) / len(ok)),
            "projected_texts": n_texts, "projected_cost_batch_2027": round(cost(PRICE_BATCH), 2),
            "projected_cost_standard_2027": round(cost(PRICE_STANDARD), 2)}


def main(argv=None, opener=urllib.request.urlopen, sleep=time.sleep) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="the pilot cost check (30 pilot texts, one at a time)")
    ap.add_argument("--pilot_dir", type=Path, default=HERE / "classifier_input_pilot")
    ap.add_argument("--out", type=Path, default=HERE / "experiments_output" / "gemini_pilot")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n", type=int, default=PILOT_N)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)
    if not a.pilot:
        print("only --pilot exists in this version; the confirmatory batch run is added after the pilot check.")
        return 2
    if a.model not in (MODEL, FALLBACK_MODEL):
        raise SystemExit(f"the second judge is {MODEL} (fallback {FALLBACK_MODEL}) under D71")
    recs = pilot_records(a.pilot_dir, a.n)
    print(f"pilot cost check: {len(recs)} pilot texts (seed 777, never confirmatory) on {a.model}, thinking {THINKING_LEVEL}, "
          f"temperature {TEMPERATURE}, prompt {PROMPT_ID}; one every {PILOT_PACE_SECONDS:.0f} s (about {len(recs) * PILOT_PACE_SECONDS / 60:.0f} min)")
    if a.dry_run:
        print("dry run: nothing was sent.")
        return 0
    if not a.yes:
        print("❌ this would call Google's API. Re-run with --yes (or --dry_run to just look).")
        return 2
    key = load_key()
    if not key:
        print("❌ GEMINI_API_KEY is not set (environment or the project's .env). Nothing was sent.")
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    res_path = a.out / "pilot_results.jsonl"
    rows = [json.loads(l) for l in open(res_path) if l.strip()] if res_path.exists() else []
    done = {x["id"] for x in rows if x.get("error") is None or not str(x.get("error", "")).startswith("api_failure")}
    rows = [x for x in rows if x["id"] in done]
    if done:
        print(f"  resuming: {len(done)} pilot text(s) already done")
    sent = 0
    for i, r in enumerate(recs, 1):
        if r["id"] in done:
            continue
        if sent:
            sleep(PILOT_PACE_SECONDS)
        sent += 1
        try:
            resp = call(a.model, request_body(r), key, opener=opener, sleep=sleep)
            row = row_for(r, resp, a.model)
        except RuntimeError as e:
            row = {"id": r["id"], "category": None, "error": f"api_failure: {e}", "prompt_id": PROMPT_ID, "model_requested": a.model}
        rows.append(row)
        res_path.write_text("".join(json.dumps(x) + "\n" for x in rows))      # saved after every text, so a stop loses nothing
        print(f"  {i:>2}/{len(recs)}: {'ok' if row.get('error') is None else row['error'][:60]}"
              f"{'' if row.get('prompt_tokens') is None else ' | tokens in ' + str(row['prompt_tokens']) + ', out ' + str((row.get('output_tokens') or 0) + (row.get('thinking_tokens') or 0))}")
    p = projection(rows)
    versions = sorted({str(x.get("model_version")) for x in rows if x.get("model_version")})
    summary = {"model_requested": a.model, "model_versions_reported": versions, "rows": len(rows),
               "errors": sum(1 for x in rows if x.get("error")), **p}
    (a.out / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nmodel version(s) Google reported: {', '.join(versions) or 'none'}")
    print(f"errors: {summary['errors']} of {len(rows)}")
    if p.get("measured"):
        print(f"per text: about {p['mean_prompt_tokens']} input tokens and {p['mean_output_tokens_incl_thinking']} output tokens "
              f"(of which {p['mean_thinking_tokens']} thinking)")
        print(f"projected for {p['projected_texts']:,} texts at 2027 prices: about ${p['projected_cost_batch_2027']:.2f} in batch "
              f"(if batch is half price), ${p['projected_cost_standard_2027']:.2f} standard")
    print(f"saved: {a.out / 'pilot_summary.json'} (no label is printed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
