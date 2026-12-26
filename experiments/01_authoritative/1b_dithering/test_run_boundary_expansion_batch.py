#!/usr/bin/env python3
"""
Tests for run_boundary_expansion_batch.py with a fake Message Batches client (no API key, no cost). Run from 1b_dithering/:

    python3 test_run_boundary_expansion_batch.py
"""
import atexit, contextlib, io, json, os, random, shutil, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("ANTHROPIC_API_KEY", "dummy")
import batch_runner as BR
import run_boundary_expansion_batch as X
from refine_boundary_convergence import load_batch_decisions

WORK = Path(tempfile.mkdtemp(prefix="bx_test_"))
atexit.register(shutil.rmtree, WORK, ignore_errors=True)
n = 0
def ok(label):
    global n; n += 1; print(f"  ✅ {label}")
def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()): return fn(*a, **k)

# a customer's "true" tendency: C1 always HIGH (converges fast), C2 70/30, C3 a near 50/50 (needs the cap)
TRUE = {"CUST_A": 1.0, "CUST_B": 0.7, "CUST_C": 0.5}
class FakeBatches:
    def __init__(self, fail_first=()):
        self.batches, self.creates, self.fail_first = {}, 0, set(fail_first)
    def create(self, requests):
        self.creates += 1; bid = f"msgbatch_fake{self.creates:04d}"
        self.batches[bid] = requests
        return {"id": bid, "created_at": "2027-01-02T10:00:00+00:00", "processing_status": "in_progress"}
    def retrieve(self, bid):
        return {"id": bid, "processing_status": "ended", "created_at": "2027-01-02T10:00:00+00:00", "ended_at": "2027-01-02T10:01:00+00:00",
                "request_counts": {}}
    def results(self, bid):
        rng = random.Random(bid)
        for r in self.batches[bid]:
            cid = r["custom_id"]
            if cid in self.fail_first:
                self.fail_first.discard(cid); yield {"custom_id": cid, "result": {"type": "errored"}}; continue
            p = TRUE[REC2CUST[cid]]
            d = "HIGH_PRIORITY" if rng.random() < p else "MEDIUM_PRIORITY"
            body = json.dumps({"business_decision": d, "agent_confidence": 0.8, "decision_reasoning": "fake", "key_factors": []})
            yield {"custom_id": cid, "result": {"type": "succeeded", "message": {"model": "claude-haiku-4-5-20251001", "stop_reason": "end_turn",
                   "content": [{"type": "text", "text": body}], "usage": {"input_tokens": 1500, "output_tokens": 200}}}}
class FakeClient:
    def __init__(self, **kw):
        self.messages = type("M", (), {})(); self.messages.batches = FakeBatches(**kw)

# a minimal baseline: three boundary customers among five
EO = WORK / "eo"; (EO / "baseline" / "agent_input").mkdir(parents=True)
CUSTS = ["CUST_A", "CUST_B", "CUST_C", "CUST_D", "CUST_E"]
REC2CUST = {f"BASE_{i:04d}": c for i, c in enumerate(CUSTS)}
recs = [{"record_id": r, "name": f"Customer {c}", "total_spend": 100 + i, "nps_score": 7} for i, (r, c) in enumerate(REC2CUST.items())]
(EO / "baseline" / "agent_input" / "baseline_customers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
(EO / "baseline" / "record_id_map.json").write_text(json.dumps(REC2CUST))
tiers = {"CUST_A": "lightly_boundary", "CUST_B": "lightly_boundary", "CUST_C": "deeply_boundary", "CUST_D": "stable", "CUST_E": "stable"}
ref = {"customers": {c: {"stability": tiers[c], "majority_decision": "HIGH_PRIORITY",
                         "run_details": [{"business_decision": d} for d in (["HIGH_PRIORITY"] * 4 + ["MEDIUM_PRIORITY"])]} for c in CUSTS}}
(EO / "baseline" / "baseline_reference.json").write_text(json.dumps(ref))
ARGS = ["--baseline_reference", str(EO / "baseline" / "baseline_reference.json"), "--baseline_input", str(EO / "baseline" / "agent_input" / "baseline_customers.jsonl"),
        "--record_id_map", str(EO / "baseline" / "record_id_map.json"), "--out", str(EO / "baseline" / "boundary_expansion"),
        "--poll_seconds", "0", "--no_caffeinate", "--allow_version_mismatch"]

print("X1  guards")
fc = FakeClient(); BR.default_client = lambda: fc
assert quiet(X.main, ARGS + ["--dry_run"]) == 0 and fc.messages.batches.creates == 0; ok("a dry run sends nothing")
assert quiet(X.main, ARGS) == 2 and fc.messages.batches.creates == 0; ok("without --yes nothing is sent")
os.environ["ANTHROPIC_BASE_URL"] = "https://llm-gateway.example.internal"
try:
    assert quiet(X.main, ARGS + ["--yes"]) == 2 and fc.messages.batches.creates == 0; ok("a gateway endpoint is refused before anything is sent (D115)")
finally:
    os.environ.pop("ANTHROPIC_BASE_URL")

print("X2  the expansion")
fc = FakeClient(fail_first={"BASE_0001"}); BR.default_client = lambda: fc
assert quiet(X.main, ARGS + ["--yes"]) == 0
dd = EO / "baseline" / "boundary_expansion" / "decisions"
runs = sorted(dd.glob("batch*_run*.decisions.jsonl"))
first_round = [p for p in runs if p.name.startswith("batch1_")]
assert len(first_round) == 10 and all(len(X.read_jsonl(p)) == 3 for p in first_round); ok("round 1: ten runs, each its own batch of one copy of each of the 3 boundary customers")
assert all(len(set(q["custom_id"] for q in b)) == len(b) for b in fc.messages.batches.batches.values()) and \
       all(len(b) <= 3 for b in fc.messages.batches.batches.values()); ok("no customer is repeated inside a batch (copies inside one batch would agree)")
assert fc.messages.batches.creates == sum(1 for p in runs) + 1; ok("a failed request is resent in a retry batch, and only valid decisions reach the run file")
by = load_batch_decisions(dd)
assert set(by) == {"BASE_0000", "BASE_0001", "BASE_0002"} and all(d in X.VALID for v in by.values() for d in v); ok("the frozen convergence reader sees only the run files' valid decisions")
rc = json.load(open(EO / "baseline" / "boundary_expansion" / "refined_classification.json"))
assert rc["CUST_A"]["status"] == "converged" and rc["CUST_A"]["n_runs"] < 60; ok(f"a consistent customer converges early (n = {rc['CUST_A']['n_runs']})")
assert rc["CUST_C"]["n_runs"] <= 60 and rc["CUST_C"]["status"] in ("converged", "did_not_converge_at_cap"); ok(f"a near 50/50 customer runs on toward the 60-run cap (n = {rc['CUST_C']['n_runs']}, {rc['CUST_C']['status']})")
assert "CUST_D" not in rc; ok("stable customers are never expanded")

print("X3  resuming")
before = fc.messages.batches.creates
assert quiet(X.main, ARGS + ["--yes"]) == 0 and fc.messages.batches.creates == before; ok("running again sends nothing: every finished run is skipped")
print(f"\n{n} check groups passed")
