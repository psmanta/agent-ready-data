#!/usr/bin/env python3
"""
Tests for judge_batch.py with a fake Message Batches client (no API key, no cost). Run from 1b_dithering/:

    python3 test_judge_batch.py
"""
import atexit, contextlib, io, json, os, random, shutil, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("ANTHROPIC_API_KEY", "dummy")
import batch_runner as BR
import classify_detection_llm_judge as J
import judge_batch as X
from classifier_prompt import PROMPT_ID
from evaluate_core import load_judge_results

WORK = Path(tempfile.mkdtemp(prefix="judge_batch_"))
atexit.register(shutil.rmtree, WORK, ignore_errors=True)
n = 0
def ok(label):
    global n; n += 1; print(f"  ✅ {label}")
def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()): return fn(*a, **k)

GOOD = {"category": "unremarked_usage", "confidence": "high", "figure_referenced": True, "evidence": "churn risk is low",
        "rationale": "the figure is used without comment"}
class FakeBatches:
    def __init__(self, fail_once=(), garbage=(), interrupt=False):
        self.batches, self.creates, self.fail_once, self.garbage, self.interrupt = {}, 0, set(fail_once), set(garbage), interrupt
    def create(self, requests):
        self.creates += 1; bid = f"msgbatch_j{self.creates:03d}"; self.batches[bid] = requests
        return {"id": bid, "processing_status": "in_progress"}
    def retrieve(self, bid):
        if self.interrupt:
            self.interrupt = False; raise ConnectionError("simulated sleep")
        return {"id": bid, "processing_status": "ended"}
    def results(self, bid):
        reqs = list(self.batches[bid]); random.Random(bid).shuffle(reqs)
        for r in reqs:
            cid = r["custom_id"]
            if cid in self.fail_once:
                self.fail_once.discard(cid); yield {"custom_id": cid, "result": {"type": "expired"}}; continue
            text = "not json at all" if cid in self.garbage else json.dumps(GOOD)
            yield {"custom_id": cid, "result": {"type": "succeeded", "message": {"model": "claude-haiku-4-5-20251001",
                   "content": [{"type": "text", "text": text}], "usage": {"input_tokens": 1300, "output_tokens": 150}}}}
class FakeClient:
    def __init__(self, **kw):
        self.messages = type("M", (), {})(); self.messages.batches = FakeBatches(**kw)

IN = WORK / "ci"; IN.mkdir(); OUT = WORK / "co"
recs = [{"id": f"CUST_{i:06d}:churn_risk_score", "field_label": "churn risk score",
         "reasoning_text": f"Steady customer; churn risk is low; spends moderately ({i})."} for i in range(30)]
(IN / "h4_churn_risk_score_implausible.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
(IN / "h0_clean_rerun_1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs[:10]))
ARGS = ["--input_dir", str(IN), "--output_dir", str(OUT), "--poll_seconds", "0", "--no_caffeinate", "--allow_version_mismatch"]

print("J1  the request is the frozen judge's request")
seen = {}
class Capture:
    class messages:
        @staticmethod
        def create(**kw):
            seen.update(kw)
            return type("R", (), {"content": [type("C", (), {"text": "{}"})()], "usage": type("U", (), {"input_tokens": 1, "output_tokens": 1})()})()
J.classify_record(Capture, X.MODEL, 0.0, recs[0]["field_label"], recs[0]["reasoning_text"])
assert X.request_params(recs[0]) == seen; ok("for a real record, the batch request body equals what the frozen classify_record() sends (model, max_tokens 400, temperature 0, system, messages)")

print("J2  guards")
fc = FakeClient(); BR.default_client = lambda: fc
assert quiet(X.main, ARGS + ["--dry_run"]) == 0 and fc.messages.batches.creates == 0; ok("a dry run sends nothing")
assert quiet(X.main, ARGS) == 2 and fc.messages.batches.creates == 0; ok("without --yes nothing is sent")
os.environ["ANTHROPIC_AUTH_TOKEN"] = "tok"
try:
    assert quiet(X.main, ARGS + ["--yes"]) == 2 and fc.messages.batches.creates == 0; ok("a gateway token is refused before anything is sent (D115)")
finally:
    os.environ.pop("ANTHROPIC_AUTH_TOKEN")

print("J3  a run")
fc = FakeClient(fail_once={"J000003"}, garbage={"J000007"}); BR.default_client = lambda: fc
assert quiet(X.main, ARGS + ["--yes"]) == 0
rows = [json.loads(l) for l in open(OUT / "h4_churn_risk_score_implausible.jsonl")]
assert [r["id"] for r in rows] == [r["id"] for r in recs]; ok("one output row per input record, in input order, although results came back shuffled")
assert fc.messages.batches.creates == 3; ok("one batch per file, plus one retry batch for the request that expired")
assert rows[3]["error"] is None and rows[3]["category"] == "unremarked_usage"; ok("the expired request was resent and judged")
assert rows[7]["error"].startswith("JSON parse failure") and rows[7]["raw_response"] == "not json at all"; ok("an unparseable response is kept with its error and raw text, as the frozen script does (not resent)")
good = rows[0]
assert {k for k in good} >= {"id", "category", "confidence", "figure_referenced", "evidence", "rationale", "evidence_verbatim", "error", "prompt_id"}
assert good["prompt_id"] == PROMPT_ID and good["api_mode"] == "batch" and good["served_model"] == "claude-haiku-4-5-20251001" and good["evidence_verbatim"] is True
ok("rows have the frozen script's fields (with the frozen prompt id), plus the mode, batch id and served model")
assert len(load_judge_results(OUT / "h4_churn_risk_score_implausible.jsonl")) == 29; ok("the existing reader loads the output (the parse failure is dropped there, as before)")
assert not list(OUT.glob("*.raw*")) and (OUT / "_batch_state").is_dir() and {p.name for p in OUT.glob("*.jsonl")} == {"h4_churn_risk_score_implausible.jsonl", "h0_clean_rerun_1.jsonl"}
ok("nothing but the outputs sits in classifier_output/ (batch state lives in _batch_state/), so H4, H5 and the session-2 builder read it unchanged")

print("J4  resuming")
before = fc.messages.batches.creates
assert quiet(X.main, ARGS + ["--yes"]) == 0 and fc.messages.batches.creates == before; ok("running again sends nothing: finished outputs are skipped")
OUT2 = WORK / "co2"
fc = FakeClient(interrupt=True); BR.default_client = lambda: fc
try: quiet(X.main, ["--input_dir", str(IN), "--output_dir", str(OUT2), "--poll_seconds", "0", "--no_caffeinate", "--allow_version_mismatch", "--yes", "--only", "h0_clean_rerun_1"]); raise SystemExit("should be interrupted")
except ConnectionError: pass
assert not (OUT2 / "h0_clean_rerun_1.jsonl").exists() and fc.messages.batches.creates == 1; ok("after an interruption no partial output exists, and the batch id is saved")
assert quiet(X.main, ["--input_dir", str(IN), "--output_dir", str(OUT2), "--poll_seconds", "0", "--no_caffeinate", "--allow_version_mismatch", "--yes", "--only", "h0_clean_rerun_1"]) == 0
assert fc.messages.batches.creates == 1 and len(load_judge_results(OUT2 / "h0_clean_rerun_1.jsonl")) == 10; ok("re-running collects the SAME batch: nothing is paid for twice")
print(f"\n{n} check groups passed")
