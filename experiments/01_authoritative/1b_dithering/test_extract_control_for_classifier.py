#!/usr/bin/env python3
"""
Tests for extract_control_for_classifier.py on a generated population (no API calls). Run from 1b_dithering/:

    python3 test_extract_control_for_classifier.py
"""
import atexit, json, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_control_for_classifier as X
import extract_for_classifier as F
from evaluate_core import load_judge_results

WORK = Path(tempfile.mkdtemp(prefix="ctl_extract_"))
atexit.register(shutil.rmtree, WORK, ignore_errors=True)
n = 0
def ok(label):
    global n; n += 1; print(f"  ✅ {label}")

EO = WORK / "eo"
g = subprocess.run([sys.executable, "generate_dithered_data.py", "--n", "40", "--seed", "31", "--clean-reruns", "1", "--out", str(EO)],
                   capture_output=True, text=True, cwd=HERE)
assert g.returncode == 0, g.stderr[-300:]
CTL = EO / "conditions" / "h0_clean_rerun_1"
ref = json.load(open(CTL / "dither_reference.json"))
rows = []
for i, r in enumerate(ref):
    dec = "MEDIUM_PRIORITY" if i % 10 else "PARSE_ERROR"            # every tenth record unusable
    text = "" if i == 7 else f"Steady customer with moderate spend. Medium priority. ({r['customer_id']})"
    rows.append({"record_id": r["record_id"], "business_decision": dec, "decision_reasoning": text})
(CTL / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))

out = WORK / "ci" / "h0_clean_rerun_1.jsonl"
res = X.extract(CTL, out)
usable = sum(1 for i in range(40) if i % 10 and i != 7)
assert res == {"customers": 40, "skipped": 40 - usable, "rows": usable * 3}; ok(f"one row per usable customer and H4 field ({usable} x 3 = {usable * 3}); unusable records skipped and counted")
got = [json.loads(l) for l in open(out)]
assert set(got[0]) == {"id", "field_label", "reasoning_text"}; ok("the rows follow the frozen classifier's input contract exactly")
assert {r["field_label"] for r in got} == {F.FIELD_LABELS[f] for f in ("churn_risk_score", "total_spend", "tenure_months")}
ok("the three H4 fields, with the frozen plain-language labels")
assert all(r["id"].split(":", 1)[1] in X.H4_FIELDS and r["id"].split(":", 1)[0].startswith("CUST") for r in got) and len({r["id"] for r in got}) == len(got)
ok("ids are customer:field, unique, as build_session2.py and load_judge_results expect")
jf = WORK / "co" / "h0_clean_rerun_1.jsonl"; jf.parent.mkdir()
jf.write_text("".join(json.dumps({"id": r["id"], "category": "unremarked_usage", "prompt_id": "v3-test"}) + "\n" for r in got))
assert len(load_judge_results(jf)) == len(got); ok("a judge output on these rows loads with the existing reader")
for bad, why in ((EO / "conditions" / "h4_churn_risk_score_implausible", "no control.json"),):
    try: X.extract(bad, WORK / "x.jsonl"); raise AssertionError("should refuse")
    except SystemExit as e: assert why in str(e)
ok("a dithered condition is refused (this script is for the clean control only)")
(CTL / "dither_reference.json").write_text(json.dumps([dict(ref[0], _dither_applied=True, _dither_fields=["churn_risk_score"])] + ref[1:]))
try: X.extract(CTL, WORK / "y.jsonl"); raise AssertionError("should refuse")
except SystemExit as e: assert "not a clean control" in str(e)
ok("a control with any dithered record is refused")
print(f"\n{n} check groups passed")
