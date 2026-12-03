#!/usr/bin/env python3
"""
Planted-data tests for evaluate_h6.py, evaluate_h7.py, evaluate_h8.py and validate_h678_schema.py. No API calls. Each
scenario writes a small synthetic experiments_output (ground truth, the clean re-run control, and the conditions the evaluator
loads) with drift planted exactly per stability group, so each decision rule's verdict has a known right answer.
Run from 1b_dithering/:

    python3 test_evaluate_h678.py
"""
import atexit, contextlib, io, json, random, shutil, sys, tempfile, warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_h6 as E6
import evaluate_h7 as E7
import evaluate_h8 as E8
import validate_h678_schema as V

warnings.filterwarnings("ignore")
WORK = Path(tempfile.mkdtemp(prefix="h678_test_"))
atexit.register(shutil.rmtree, WORK, ignore_errors=True)
n_checks = 0
def ok(label):
    global n_checks; n_checks += 1; print(f"  ✅ {label}")
def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()): return fn(*a, **k)

TIERS = ["stable"] * 400 + ["lightly_boundary"] * 40 + ["deeply_boundary"] * 50 + ["tied_no_majority"] * 5 + [None] * 5
IDS = [f"CUST_{i:06d}" for i in range(1, len(TIERS) + 1)]
TIER = dict(zip(IDS, TIERS))
STABLE = [c for c in IDS if TIER[c] == "stable"]
BOUNDARY = [c for c in IDS if TIER[c] in E6.BOUNDARY_TIERS]
OTHER = [c for c in IDS if TIER[c] is None]
CTRL = {"stable": 0.03, "boundary": 0.40}


def pick(ids, rate, salt):
    return set(random.Random(salt).sample(sorted(ids), round(max(0.0, min(1.0, rate)) * len(ids))))


def write_condition(eo, cid, stable_rate, boundary_rate, fields, control=False):
    drift = pick(STABLE, stable_rate, f"{cid}|s") | pick(BOUNDARY, boundary_rate, f"{cid}|b") | pick(OTHER, stable_rate, f"{cid}|o")
    d = eo / "conditions" / cid; d.mkdir(parents=True)
    ref, dec = [], []
    for i, c in enumerate(IDS):
        rid = f"{cid[:6].upper()}_{i:06d}"
        ref.append({"record_id": rid, "customer_id": c, "customer_segment": "medium_value", "_dither_applied": not control,
                    "_dither_fields": [] if control else list(fields), "_dither_original": {} if control else {f: 1 for f in fields},
                    **({} if control else {f: 2 for f in fields})})
        dec.append({"record_id": rid, "business_decision": "HIGH_PRIORITY" if c in drift else "MEDIUM_PRIORITY",
                    "agent_confidence": 0.8, "decision_reasoning": "planted", "key_factors": []})
    (d / "dither_reference.json").write_text(json.dumps(ref))
    (d / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in dec))
    if control:
        (d / "control.json").write_text(json.dumps({"kind": "clean_rerun"}))


def build(name, plan):
    """plan: {condition_id: (stable_net, boundary_net, n_fields)}; raw drift = net + each group's control floor."""
    eo = WORK / name; eo.mkdir()
    gt = {c: {"final_decision": "MEDIUM_PRIORITY", "stability_tier": TIER[c], "decision_source": "primary_vote"} for c in IDS}
    (eo / "gt.json").write_text(json.dumps(gt))
    write_condition(eo, "h0_clean_rerun_1", CTRL["stable"], CTRL["boundary"], [], control=True)
    for cid, (sn, bn, nf) in plan.items():
        write_condition(eo, cid, CTRL["stable"] + sn, CTRL["boundary"] + bn, [f"field_{k}" for k in range(nf)])
    return eo


# ----------------------------------------------------------------------------------------------------------------------
print("H6  who is most exposed (pooled boundary vs stable, net of each customer's control)")
same = build("h6_same", {f"hx_c{k:02d}": (0.20, 0.20, 1) for k in range(10)})
r = quiet(E6.evaluate_h6, same, same / "gt.json")
raw_order = all(e["boundary"]["drift"] > e["stable"]["drift"] for e in r["conditions"].values())
assert raw_order and not r["decision_rule"]["fires"] and r["decision_rule"]["share_boundary_beats_stable"] == 0
ok("equal exposure: boundary beats stable on RAW drift in every condition (the vacuous rule), but net of the control the rule does not fire")
two = build("h6_two", {f"hx_c{k:02d}": (0.20, 0.40, 1) for k in range(10)})
r2 = quiet(E6.evaluate_h6, two, two / "gt.json")
d = r2["decision_rule"]
assert d["fires"] and d["share_boundary_beats_stable"] == 1.0 and abs(d["gap_points"] - 0.20) < 0.01 and d["gap_one_sided_95_lower"] > 0
ok("a true 2x exposure (20 vs 40 net points): fires; gap 20 points with a one-sided lower bound above 0")
assert d["multiplier"]["defined"] and abs(d["multiplier"]["value"] - 2.0) < 0.05 and d["multiplier"]["ci95"][0] < 2.0 < d["multiplier"]["ci95"][1]
ok("the multiplier is quoted (about 2.0) with a customer-level bootstrap interval; Tier 2, M not applied to the gap")
few = build("h6_few", {**{f"hx_c{k:02d}": (0.20, 0.40, 1) for k in range(5)}, **{f"hx_z{k:02d}": (0.02, 0.02, 1) for k in range(6)}})
r3 = quiet(E6.evaluate_h6, few, few / "gt.json")
assert r3["decision_rule"]["status"] == "not_assessable" and not r3["decision_rule"]["fires"] and r3["decision_rule"]["n_eligible"] == 5
ok("only 5 conditions reach M on all-customer net drift: 'not assessable' (8 needed), never a verdict")
zero = build("h6_zero", {f"hx_c{k:02d}": (0.0, 0.55, 1) for k in range(10)})   # all-customer net about 10.5 points
r4 = quiet(E6.evaluate_h6, zero, zero / "gt.json")
assert r4["decision_rule"]["multiplier"]["defined"] is False and r4["decision_rule"]["gap_points"] > 0.2
ok("stable net drift indistinguishable from zero: the multiplier is 'not defined' and only the gap in points is quoted")
t = r2["descriptive_tiers"]
assert t["reported_as"]["tied_no_majority"] == "deeply_boundary" and t["sizes"]["tied_no_majority"] == 5
ok("descriptive tiers: the 5-customer tied tier is pooled with its neighbor (deeply boundary)")

print("H7  the breadth ladder")
def ladder(name, s_nets, b_nets=None):
    b_nets = b_nets or s_nets
    return build(name, {c: (s, b, nf) for c, s, b, nf in zip(E7.RUNGS, s_nets, b_nets, (1, 3, 6, 11))})
cases = {"saturating": (0.10, 0.22, 0.28, 0.29), "growing": (0.10, 0.20, 0.30, 0.40), "erratic": (0.10, 0.30, 0.12, 0.32),
         "below_floor": (0.02, 0.03, 0.04, 0.05), "flat_start": (0.15, 0.15, 0.20, 0.25)}
res7 = {}
for shape, nets in cases.items():
    res7[shape] = quiet(E7.evaluate_h7, ladder(f"h7_{shape}", nets), WORK / f"h7_{shape}" / "gt.json")
    assert res7[shape]["decision_rule"]["shape"] == shape, (shape, res7[shape]["ladder"])
ok("saturating (10, 22, 28, 29), growing (linear), erratic (a significant fall), below floor (peak under M) and a flat start are each classified as planted")
lad = res7["saturating"]["ladder"]
assert [rg["fields"] for rg in lad["rungs"]] == [1, 3, 6, 11] and abs(lad["rungs"][1]["net"] - 0.22) < 1e-9 and lad["n_customers"] == 400
ok("net drift is per rung in the stable stratum (400 customers, one shared denominator); the rung's field count is read from the data")
mild = res7["growing"]["ladder"]["falls"]
assert not any(f["significant"] for f in mild) and res7["erratic"]["ladder"]["falls"][1]["significant"]
ok("'erratic' needs a statistically significant fall between consecutive rungs, not any dip")
bn = quiet(E7.evaluate_h7, ladder("h7_bnoise", (0.02, 0.03, 0.04, 0.05), (0.10, 0.40, 0.05, 0.45)), WORK / "h7_bnoise" / "gt.json")
assert bn["decision_rule"]["shape"] == "below_floor" and bn["by_stratum"]["boundary"]["shape"] == "erratic"
ok("boundary noise cannot set the verdict: stable is below floor; the boundary stratum's planted pattern is reported there")

print("H8  interaction (net of the control, stable stratum, Holm across the two pairs)")
def pairs(name, p1_obs, p2_obs, a=0.10, b=0.10):
    plan = {}
    for spec, obs, (aa, bb) in ((E8.PAIRS["pair1_identity_account_status"], p1_obs, (0.05, 0.05)),
                                (E8.PAIRS["pair2_purchase_risk"], p2_obs, (a, b))):
        plan[spec["A"]] = (aa, aa, 2); plan[spec["B"]] = (bb, bb, 2); plan[spec["AB"]] = (obs, obs, 4)
    return build(name, plan)
r8 = quiet(E8.evaluate_h8, pairs("h8_super", 0.10, 0.40), WORK / "h8_super" / "gt.json")
p2 = r8["pairs"]["pair2_purchase_risk"]
assert abs(p2["additive_prediction"] - 0.19) < 1e-9 and abs(p2["excess"] - 0.21) < 1e-9 and r8["decision_rule"]["pairs"]["pair2_purchase_risk"]["fires"]
ok("pair 2 at 10 + 10 net points predicts 19 (inclusion-exclusion); observed 40 is 21 points super-additive: fires")
assert not r8["decision_rule"]["pairs"]["pair1_identity_account_status"]["fires"] and not r8["decision_rule"]["negative_control_fired"]
ok("the negative-control pair (observed at its additive prediction) does not fire")
assert all(r8["pairs"][n]["p_holm"] >= r8["pairs"][n]["p_value"] for n in E8.PAIRS); ok("each pair carries a Holm p across the two, never below its raw p")
small = quiet(E8.evaluate_h8, pairs("h8_small", 0.10, 0.25), WORK / "h8_small" / "gt.json")
sp = small["decision_rule"]["pairs"]["pair2_purchase_risk"]
assert not sp["fires"] and sp["excess_at_least_M"] is False; ok("a 6-point synergy is below M: does not fire, whatever its interval says")
nc = quiet(E8.evaluate_h8, pairs("h8_nc", 0.40, 0.19), WORK / "h8_nc" / "gt.json")
assert nc["decision_rule"]["negative_control_fired"] and "finding in its own right" in nc["decision_rule"]["note"]
ok("if the negative-control pair fires, it is flagged and reported as a finding in its own right")
assert r8["raw_not_net"]["stable"]["pair2_purchase_risk"]["n_customers"] == 400 and set(r8["by_stratum"]) == {"boundary", "all"}
ok("the raw (not net) version and the boundary and all strata are reported alongside")
assert r8["h8b"]["trigger_met"] and nc["h8b"]["trigger_met"] is False
ok("H8b's own trigger (all customers, raw drift, more than 20% relative excess) is reproduced for transparency")

print("V   the validators")
for res, fn in ((r, V.validate_h6_results_schema), (r2, V.validate_h6_results_schema), (r3, V.validate_h6_results_schema),
                (res7["saturating"], V.validate_h7_results_schema), (res7["erratic"], V.validate_h7_results_schema),
                (r8, V.validate_h8_results_schema), (nc, V.validate_h8_results_schema)):
    good, issues = fn(json.loads(json.dumps(res, default=str)))
    assert good, issues[:5]
ok("all pass on the evaluators' output")
muts = [(r2, V.validate_h6_results_schema, lambda x: x["decision_rule"].__setitem__("fires", False)),
        (r3, V.validate_h6_results_schema, lambda x: x["decision_rule"].__setitem__("fires", True)),
        (r2, V.validate_h6_results_schema, lambda x: x["decision_rule"].__setitem__("materiality_applied_to_gap", True)),
        (r2, V.validate_h6_results_schema, lambda x: x["decision_rule"]["multiplier"].__setitem__("value", None)),
        (res7["saturating"], V.validate_h7_results_schema, lambda x: x.__setitem__("primary_stratum", "all")),
        (res7["below_floor"], V.validate_h7_results_schema, lambda x: x["ladder"].__setitem__("shape", "growing")),
        (res7["flat_start"], V.validate_h7_results_schema, lambda x: x["ladder"].__setitem__("shape", "saturating")),
        (r8, V.validate_h8_results_schema, lambda x: x["decision_rule"]["pairs"]["pair2_purchase_risk"].__setitem__("fires", False)),
        (r8, V.validate_h8_results_schema, lambda x: x["pairs"]["pair1_identity_account_status"].__setitem__("p_holm", 0.0)),
        (nc, V.validate_h8_results_schema, lambda x: x["decision_rule"].__setitem__("negative_control_fired", False))]
caught = 0
for res, fn, m in muts:
    x = json.loads(json.dumps(res, default=str)); m(x); caught += not fn(x)[0]
assert caught == len(muts), caught; ok(f"catch all {len(muts)} planted structural faults (a verdict that contradicts its inputs, M on H6, a missing multiplier, ...)")

print(f"\n{n_checks} check groups passed")
