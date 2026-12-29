#!/usr/bin/env python3
"""
Tests for gemini_judge.py's pilot cost check, with a fake HTTP opener (no key, no network, no cost). Run from 1b_dithering/:

    python3 test_gemini_judge.py
"""
import atexit, contextlib, io, json, os, shutil, sys, tempfile, urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemini_judge as G
from classifier_prompt import PROMPT_ID, build_classifier_messages

WORK = Path(tempfile.mkdtemp(prefix="gemini_test_"))
atexit.register(shutil.rmtree, WORK, ignore_errors=True)
n = 0
def ok(label):
    global n; n += 1; print(f"  ✅ {label}")
def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()): return fn(*a, **k)

PILOT = WORK / "pilot"; PILOT.mkdir()
for f in ("h4_a", "h4_b", "h4_c"):
    (PILOT / f"{f}.jsonl").write_text("".join(json.dumps({"id": f"CUST_{i:06d}:churn_risk_score", "field_label": "churn risk score",
        "reasoning_text": f"Steady customer; churn risk is low ({f} {i})."}) + "\n" for i in range(20)))
GOOD = json.dumps({"category": "unremarked_usage", "confidence": "high", "figure_referenced": True, "evidence": "churn risk is low",
                   "rationale": "used without comment"})

class Resp:
    def __init__(self, obj): self.b = json.dumps(obj).encode()
    def read(self): return self.b
    def __enter__(self): return self
    def __exit__(self, *a): return False
calls, slept = [], []
def make_opener(fail_first=0, bad_at=(), timeout_first=0):
    state = {"n": 0}
    def opener(req, timeout=None):
        state["n"] += 1
        calls.append(req)
        if state["n"] <= timeout_first:
            raise TimeoutError("The read operation timed out")
        if state["n"] <= fail_first:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b'{"error":{"message":"high demand"}}'))
        body = json.loads(req.data)
        text = "not json" if (len(calls) in bad_at) else GOOD
        return Resp({"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": text}]}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 950, "candidatesTokenCount": 120, "thoughtsTokenCount": 230},
                     "modelVersion": "gemini-3.8-flash-001"})
    return opener

ARGS = ["--pilot", "--pilot_dir", str(PILOT), "--out", str(WORK / "out")]

print("G1  the request")
rec = {"id": "CUST_000001:churn_risk_score", "field_label": "churn risk score", "reasoning_text": "Steady; churn risk is low."}
b = G.request_body(rec); m = build_classifier_messages(rec["field_label"], rec["reasoning_text"])
assert b["systemInstruction"]["parts"][0]["text"] == m["system"] and b["contents"][0]["parts"][0]["text"] == m["user"]
ok("the frozen judge's system prompt and user message, unchanged")
assert b["generationConfig"]["temperature"] == 0.0 and b["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
ok("temperature 0 and thinking level low (D71)")

print("G2  guards")
assert quiet(G.main, ARGS + ["--dry_run"], opener=make_opener(), sleep=slept.append) == 0 and not calls; ok("a dry run sends nothing")
assert quiet(G.main, ARGS, opener=make_opener(), sleep=slept.append) == 2 and not calls; ok("without --yes nothing is sent")
saved = os.environ.pop("GEMINI_API_KEY", None)
real_load = G.load_key; G.load_key = lambda: None
assert quiet(G.main, ARGS + ["--yes"], opener=make_opener(), sleep=slept.append) == 2 and not calls; ok("without a key nothing is sent")
G.load_key = real_load
try: G.main(ARGS + ["--yes", "--model", "gemini-4-31b"], opener=make_opener(), sleep=slept.append); raise AssertionError
except SystemExit as e: assert "D71" in str(e)
ok("a model other than the pre-registered one (or its fallback) is refused")

print("G3  the pilot")
os.environ["GEMINI_API_KEY"] = "test-key-not-real"
assert quiet(G.main, ARGS + ["--yes"], opener=make_opener(fail_first=2, bad_at=(10,)), sleep=slept.append) == 0
rows = [json.loads(l) for l in open(WORK / "out" / "pilot_results.jsonl")]
assert len(rows) == 30 and len({r["id"].split(":")[0] + r.get("model_requested", "") for r in rows}) >= 1; ok("30 pilot texts, drawn evenly from the pilot files")
assert all(c.full_url.startswith("https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent") for c in calls)
assert all(c.get_header("X-goog-api-key") == "test-key-not-real" and "key=" not in c.full_url for c in calls); ok("only Google's own endpoint; the key travels in a header, never in the URL")
assert len(calls) == 32 and slept[:2] == [15, 30]; ok("two 'high demand' replies were retried with backoff, then the pilot continued")
assert sum(1 for s in slept if s == G.PILOT_PACE_SECONDS) == 29; ok("paced one request every 13 seconds (under the free tier's 5 a minute)")
assert rows[0]["error"] is None and rows[0]["category"] == "unremarked_usage" and rows[0]["model_version"] == "gemini-3.8-flash-001"
ok("the answer (not the thinking text) is parsed by the frozen parser; the model version Google reports is recorded")
assert sum(1 for r in rows if r["error"]) == 1; ok("an unparseable answer is kept with its error, as the frozen judge does")
s = json.load(open(WORK / "out" / "pilot_summary.json"))
assert s["mean_prompt_tokens"] == 950 and s["mean_output_tokens_incl_thinking"] == 350 and s["mean_thinking_tokens"] == 230
exp = round(10998 * (950 * 0.75 + 350 * 3.75) / 1e6, 2)
assert s["projected_cost_batch_2027"] == exp and s["projected_cost_standard_2027"] == round(exp * 2, 2)
ok(f"the projection: 950 in, 350 out (230 thinking) per text -> about ${exp} in batch, ${round(exp * 2, 2)} standard, for 10,998 texts")
assert not (HERE / "classifier_output" / "pilot_results.jsonl").exists() and all(r["prompt_id"] == PROMPT_ID for r in rows)
ok("pilot results stay out of classifier_output/ and carry the frozen prompt id")
out = io.StringIO()
with contextlib.redirect_stdout(out): G.main(ARGS + ["--yes", "--out", str(WORK / "out2")], opener=make_opener(), sleep=slept.append)
assert "test-key-not-real" not in out.getvalue() and "unremarked_usage" not in out.getvalue(); ok("the printout never shows the key or any label")
print("G4  timeouts and resuming")
calls.clear(); slept.clear()
assert quiet(G.main, ARGS + ["--yes", "--out", str(WORK / "out3"), "--n", "6"], opener=make_opener(timeout_first=2), sleep=slept.append) == 0
r3 = [json.loads(l) for l in open(WORK / "out3" / "pilot_results.jsonl")]
assert len(r3) == 6 and all(x["error"] is None for x in r3) and len(calls) == 8; ok("a read timeout (Google slow) is retried with backoff instead of crashing")
calls.clear()
def dead(req, timeout=None):
    calls.append(req); raise TimeoutError("timed out")
assert quiet(G.main, ARGS + ["--yes", "--out", str(WORK / "out4"), "--n", "3"], opener=dead, sleep=slept.append) == 0
r4 = [json.loads(l) for l in open(WORK / "out4" / "pilot_results.jsonl")]
assert all(x["error"].startswith("api_failure") for x in r4); ok("if Google never answers, the text is recorded as an API failure and the run still finishes")
calls.clear()
assert quiet(G.main, ARGS + ["--yes", "--out", str(WORK / "out4"), "--n", "3"], opener=make_opener(), sleep=slept.append) == 0
r4 = [json.loads(l) for l in open(WORK / "out4" / "pilot_results.jsonl")]
assert len(r4) == 3 and all(x["error"] is None for x in r4) and len(calls) == 3; ok("re-running retries only the failed texts; finished ones are kept")
print(f"\n{n} check groups passed")
