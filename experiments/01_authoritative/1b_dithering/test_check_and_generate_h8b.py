#!/usr/bin/env python3
"""
Tests for check_and_generate_h8b.py as revised by D110, and for plan_collection.py's follow-up plan. No API calls: a small
population is generated with the real generator, decisions are planted for the conditions H8b reads, and the script's
trigger, field choice and follow-up window are checked against known answers. Run from 1b_dithering/:

    python3 test_check_and_generate_h8b.py
"""
import atexit, contextlib, io, json, random, shutil, subprocess, sys, tempfile, warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_and_generate_h8b as H
import evaluate_h6 as E6
import evaluate_h8 as E8
import plan_collection as PC
import collection_common as CC

warnings.filterwarnings("ignore")
WORK = Path(tempfile.mkdtemp(prefix="h8b_test_"))
atexit.register(shutil.rmtree, WORK, ignore_errors=True)
n = 0
def ok(label):
    global n; n += 1; print(f"  ✅ {label}")
def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()): return fn(*a, **k)

SRC = WORK / "src"
g = subprocess.run([sys.executable, "generate_dithered_data.py", "--n", "300", "--seed", "11", "--clean-reruns", "1", "--out", str(SRC)],
                   capture_output=True, text=True, cwd=HERE)
assert g.returncode == 0, g.stdout[-500:] + g.stderr[-500:]
IDS = sorted(r["customer_id"] for r in json.load(open(SRC / "conditions" / "h0_clean_rerun_1" / "dither_reference.json")))
TIER = {c: ("stable" if i % 10 else "deeply_boundary") for i, c in enumerate(IDS)}      # 270 stable, 30 boundary
STABLE = [c for c in IDS if TIER[c] == "stable"]
CTRL = 0.03
NEEDED = [s for p in E8.PAIRS.values() for s in (p["A"], p["B"], p["AB"])] + list(H.PURCHASE_BEHAVIOR_INDIVIDUAL_FIELDS.values()) \
         + list(H.RISK_FACTORS_INDIVIDUAL_FIELDS.values())


def scenario(name, net):
    """Copy the generated population and plant decisions: net = {condition: stable net drift}; boundary at 50%."""
    eo = WORK / name
    shutil.copytree(SRC, eo)
    gt = {c: {"final_decision": "MEDIUM_PRIORITY", "stability_tier": TIER[c], "decision_source": "primary_vote"} for c in IDS}
    (eo / "gt.json").write_text(json.dumps(gt))
    for cid in set(NEEDED) | {"h0_clean_rerun_1"}:
        rate = CTRL + net.get(cid, 0.0) if cid != "h0_clean_rerun_1" else CTRL
        rng = random.Random(cid)
        drift = set(rng.sample(STABLE, round(rate * len(STABLE)))) | set(rng.sample([c for c in IDS if TIER[c] != "stable"], 15))
        ref = json.load(open(eo / "conditions" / cid / "dither_reference.json"))
        rows = [{"record_id": r["record_id"], "business_decision": "HIGH_PRIORITY" if r["customer_id"] in drift else "MEDIUM_PRIORITY",
                 "agent_confidence": 0.8, "decision_reasoning": "planted", "key_factors": []} for r in ref]
        (eo / "conditions" / cid / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    return eo


def run(eo):
    return quiet(H.main, ["--experiments_output", str(eo), "--finalized_ground_truth", str(eo / "gt.json")])


base = {"h1_category_identity": 0.05, "h1_category_account_status": 0.05, "h8a_pair1_identity_account_status": 0.0975,
        "h1_category_purchase_behavior": 0.10, "h1_category_risk_factors": 0.10,
        "h1_individual_last_purchase_days_ago": 0.04, "h1_individual_lifetime_value_estimate": 0.12, "h2_total_spend_mag15pct": 0.08,
        "h2_churn_risk_score_mag15pct": 0.15}

print("T1  pair 2 fires: H8b and its follow-up window are generated")
A = scenario("fires", {**base, "h8a_pair2_purchase_risk": 0.45})
assert run(A) == 0
d = json.load(open(A / "h8b_decision.json"))
assert d["trigger"]["fires"] and d["h8b_generated"] and abs(d["trigger"]["excess"] - (0.45 - 0.19)) < 0.01
ok("the trigger is H8a pair 2's own verdict (stable, net of the control): a 26-point excess fires it")
assert d["selection"]["purchase_behavior"]["chosen"] == "lifetime_value_estimate" and d["selection"]["risk_factors"]["chosen"] == "churn_risk_score"
ok("the field choice is mechanical: the highest stable net drift in each category (lifetime value 12 > spend 8 > recency 4)")
h8b = "h8b_lifetime_value_estimate_churn_risk_score"
assert d["followup_conditions"] == [h8b, H.FRESH_CONTROL, H.PAIR2_REPEAT] and all((A / "conditions" / c / "agent_input.jsonl").exists() for c in d["followup_conditions"])
ok("three follow-up conditions are written: H8b, a fresh clean re-run control and a repeat of pair 2")
fc = json.load(open(A / "conditions" / H.FRESH_CONTROL / "dither_reference.json"))
orig = json.load(open(A / "conditions" / "h0_clean_rerun_1" / "dither_reference.json"))
assert (A / "conditions" / H.FRESH_CONTROL / "control.json").exists() and not any(r["_dither_fields"] for r in fc)
assert [{k: v for k, v in r.items() if k != "record_id"} for r in fc] == [{k: v for k, v in r.items() if k != "record_id"} for r in orig]
assert all(r["record_id"].startswith("CTLH8B_") for r in fc)
ok("the fresh control carries the same records as h0_clean_rerun_1 (nothing dithered, control.json kept) under new record ids")
rep = json.load(open(A / "conditions" / H.PAIR2_REPEAT / "dither_reference.json"))
p2 = json.load(open(A / "conditions" / "h8a_pair2_purchase_risk" / "dither_reference.json"))
assert [{k: v for k, v in r.items() if k != "record_id"} for r in rep] == [{k: v for k, v in r.items() if k != "record_id"} for r in p2]
ok("the repeat of pair 2 carries exactly pair 2's corrupted records")
assert "plan_collection.py" in d["next_steps"][0] and "--only_conditions" in d["next_steps"][0]; ok("the decision file holds the exact follow-up plan and run commands")
assert run(A) == 2; ok("the decision is made once: a second run refuses")

print("T2  the follow-up plan: one block, no baseline")
plan = quiet(PC.write_plan, A, A / "collection_followup", 48, 5, 7, d["followup_conditions"])
assert plan["blocks"] == 1 and plan["n_tasks"] == 3 * len(IDS) and not any(s["name"] == "baseline" for s in plan["strata"])
_, by_block = CC.load_plan(A / "collection_followup")
assert {t["stratum"] for t in by_block[1]} == {f"cond:{c}" for c in d["followup_conditions"]}
ok(f"all {3 * len(IDS)} follow-up tasks sit in ONE block (one window), with no baseline, whatever --blocks says")
try:
    quiet(PC.write_plan, A, A / "collection_bad", 48, 5, 7, ["no_such_condition"]); raise SystemExit("should refuse")
except SystemExit as e:
    assert "follow-up plan" in str(e)
ok("a follow-up plan naming a condition that does not exist is refused")

print("T3  the follow-up stays out of H6, and H8b is read within its window")
for c in d["followup_conditions"]:
    refs = json.load(open(A / "conditions" / c / "dither_reference.json"))
    rate = {h8b: 0.30, H.FRESH_CONTROL: 0.0, H.PAIR2_REPEAT: 0.40}[c]
    drift = set(random.Random(c).sample(STABLE, round(rate * len(STABLE))))
    (A / "conditions" / c / "decisions.jsonl").write_text("".join(json.dumps({"record_id": r["record_id"],
        "business_decision": "HIGH_PRIORITY" if r["customer_id"] in drift else "MEDIUM_PRIORITY", "agent_confidence": 0.8,
        "decision_reasoning": "planted", "key_factors": []}) + "\n" for r in refs))
for cdir in (A / "conditions").iterdir():                      # H6 reads every condition: give the rest no-drift decisions
    if not (cdir / "decisions.jsonl").exists():
        refs = json.load(open(cdir / "dither_reference.json"))
        (cdir / "decisions.jsonl").write_text("".join(json.dumps({"record_id": r["record_id"], "business_decision": "MEDIUM_PRIORITY",
            "agent_confidence": 0.8, "decision_reasoning": "planted", "key_factors": []}) + "\n" for r in refs))
gtj = json.load(open(A / "gt.json"))
names = quiet(E6.load_all_conditions, A, gtj).keys()
assert not any(c.startswith("h8b_") or c.endswith("_repeat") or c.startswith("h0_") for c in names)
ok("H6's condition set excludes the follow-up window (collected outside the randomized blocks)")
r8 = quiet(E8.evaluate_h8, A, A / "gt.json")
w = r8["h8b"]["within_window"]
assert r8["h8b"]["trigger_met"] and abs(w["h8b_net"][h8b] - 0.30) < 0.01 and abs(w["pair2_repeat_net"] - 0.40) < 0.01
assert abs(w["window_drift_pair2_original_minus_repeat"] - ((CTRL + 0.45) - 0.40)) < 0.01
ok("H8b and the repeat are read net of the fresh control from their own window; the original-minus-repeat gap is reported as window drift")

print("T4  pair 2 does not fire: nothing is generated")
B = scenario("nofire", {**base, "h1_category_purchase_behavior": 0.02, "h1_category_risk_factors": 0.02, "h8a_pair2_purchase_risk": 0.10})
before = sorted(p.name for p in (B / "conditions").iterdir())
assert run(B) == 0
d2 = json.load(open(B / "h8b_decision.json"))
raw = lambda c: CTRL + {"h1_category_purchase_behavior": 0.02, "h1_category_risk_factors": 0.02, "h8a_pair2_purchase_risk": 0.10}[c]
ra, rb, rab = raw("h1_category_purchase_behavior"), raw("h1_category_risk_factors"), raw("h8a_pair2_purchase_risk")
rel = (rab - (ra + rb - ra * rb)) / (ra + rb - ra * rb)
assert rel > 0.20 and not d2["trigger"]["fires"] and d2["h8b_generated"] is False and sorted(p.name for p in (B / "conditions").iterdir()) == before
ok(f"a synergy the retired rule would have chased ({rel:.0%} relative excess on raw rates) but far below M: H8b is not generated, and nothing is written but the decision")

print(f"\n{n} check groups passed")
