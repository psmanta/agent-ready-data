#!/usr/bin/env python3
"""
Evaluate H8a and H8b — Interaction ("does corrupting two categories together move more decisions than the sum?")
=================================================================================================================
The Agentic Data Contract · Pillar 1: Authoritative · Experiment 1b

H8a, two category pairs, each compared with its two "alone" conditions from H1:
  pair 1 (negative control): h1_category_identity + h1_category_account_status -> h8a_pair1_identity_account_status
  pair 2:                    h1_category_purchase_behavior + h1_category_risk_factors -> h8a_pair2_purchase_risk

Additive prediction (inclusion-exclusion): a + b - a*b. Excess = observed combined drift minus the prediction.

DECISION RULE (R3-12 / D58, approved): super-additive if the 95% customer-level bootstrap interval for the excess lies above 0
(Holm across the two pairs) AND the point estimate is at least M = 10 points. If the negative-control pair fires, that is
itself reported as a finding.
  LOCKED READING (D109, approved by the owner 2026-12-07): the rule is computed in the STABLE stratum (R3-9) on drift
  NET of the clean re-run control (R3-12: "effects are net of the clean re-run control"): a = drift(A) - control,
  b = drift(B) - control, observed = drift(AB) - control, each on the same customers, with a and b floored at 0 inside the
  prediction. The raw (not net) version is reported alongside, as is every stratum.
  The bootstrap p-value is two-sided (twice the smaller tail), so "interval above 0 after Holm" means p_holm < 0.05 with a
  positive excess.

H8b (D110): generated only if pair 2 FIRES under the rule above (check_and_generate_h8b.py calls this evaluator), and
collected later in ONE follow-up block with a fresh clean re-run control (h0_clean_rerun_h8b) and a repeat of pair 2
(h8a_pair2_purchase_risk_repeat). If those exist, H8b is reported within that window: H8b and the repeat, each net of the fresh
control among stable customers, and the window drift (original pair 2 minus its repeat, raw, stable customers).
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_core import load_condition
from evaluate_h2 import CONTROL_CONDITION, load_control
from evaluate_h3 import in_stratum, holm

PAIRS = {
    "pair1_identity_account_status": {"A": "h1_category_identity", "B": "h1_category_account_status",
                                      "AB": "h8a_pair1_identity_account_status", "negative_control": True},
    "pair2_purchase_risk":           {"A": "h1_category_purchase_behavior", "B": "h1_category_risk_factors",
                                      "AB": "h8a_pair2_purchase_risk", "negative_control": False},
}
STRATA = ("stable", "boundary", "all")
PRIMARY_STRATUM = "stable"
MATERIALITY_M = 0.10
ALPHA = 0.05
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261204


def load_pairs(experiments_output_dir: Path, ground_truth: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    cdir = experiments_output_dir / "conditions"
    ids = sorted({c for p in PAIRS.values() for c in (p["A"], p["B"], p["AB"])})
    loaded = {c: load_condition(cdir / c, ground_truth) for c in ids}
    for c in ids:
        print(f"  Loaded {c}: {len(loaded[c])} records")
    followup = sorted(d.name for d in cdir.iterdir() if d.is_dir() and (d / "decisions.jsonl").exists()
                      and (d.name.startswith("h8b_") or d.name in ("h0_clean_rerun_h8b", "h8a_pair2_purchase_risk_repeat")))
    for c in followup:
        loaded[c] = load_condition(cdir / c, ground_truth)
    return loaded


def _excess(a, b, ab, c, net: bool):
    if net:
        a, b, ab = a - c, b - c, ab - c
    a0, b0 = max(a, 0.0), max(b, 0.0)
    pred = a0 + b0 - a0 * b0
    return a, b, ab, pred, ab - pred


def pair_analysis(spec, loaded, control, stratum: str, net: bool, seed_salt: str) -> Dict[str, Any]:
    ctrl = {r["customer_id"]: bool(r["drifted"]) for r in control if in_stratum(r, stratum)}
    by = {k: {r["customer_id"]: bool(r["drifted"]) for r in loaded[spec[k]] if in_stratum(r, stratum)} for k in ("A", "B", "AB")}
    ids = sorted(i for i in ctrl if all(i in by[k] for k in ("A", "B", "AB")))
    if not ids:
        return {"n_customers": 0}
    vec = [(by["A"][i], by["B"][i], by["AB"][i], ctrl[i]) for i in ids]
    n = len(vec)
    mean = lambda j, v: sum(x[j] for x in v) / len(v)
    a, b, ab, pred, ex = _excess(mean(0, vec), mean(1, vec), mean(2, vec), mean(3, vec), net)
    rng = random.Random(f"{BOOTSTRAP_SEED}|{seed_salt}|{stratum}|{net}")
    boots = []
    for _ in range(BOOTSTRAP_REPS):
        s = [vec[rng.randrange(n)] for _ in range(n)]
        boots.append(_excess(mean(0, s), mean(1, s), mean(2, s), mean(3, s), net)[4])
    boots.sort()
    lo, hi = boots[int(0.025 * (BOOTSTRAP_REPS - 1))], boots[int(0.975 * (BOOTSTRAP_REPS - 1))]
    tail = min(sum(x <= 0 for x in boots), sum(x >= 0 for x in boots)) / BOOTSTRAP_REPS
    p = min(1.0, 2 * tail)
    return {"n_customers": n, "control_drift": round(mean(3, vec), 4),
            "a": round(a, 4), "b": round(b, 4), "observed_combined": round(ab, 4),
            "additive_prediction": round(pred, 4), "excess": round(ex, 4),
            "ci95": [round(lo, 4), round(hi, 4)], "p_value": round(p, 6)}


def decision_rule(primary: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    names = list(PAIRS)
    adj = holm([primary[n].get("p_value") for n in names])
    out = {}
    for n, ph in zip(names, adj):
        r = primary[n]
        r["p_holm"] = None if ph is None else round(ph, 6)
        sig = ph is not None and ph < ALPHA and r["excess"] > 0
        material = r.get("excess", 0) >= MATERIALITY_M
        verdict = "super_additive" if (sig and material) else (
            "sub_additive_descriptive" if (ph is not None and ph < ALPHA and r["excess"] < 0) else "additive_or_no_interaction")
        out[n] = {"fires": sig and material, "interval_above_zero_after_holm": sig, "excess_at_least_M": material,
                  "verdict": verdict, "negative_control": PAIRS[n]["negative_control"]}
    nc = [n for n in names if PAIRS[n]["negative_control"] and out[n]["fires"]]
    return {"M": MATERIALITY_M, "alpha": ALPHA, "holm_family": names, "pairs": out,
            "negative_control_fired": bool(nc),
            "note": ("the negative-control pair fired: reported as a finding in its own right" if nc else
                     "the negative-control pair did not fire")}


FRESH_CONTROL = "h0_clean_rerun_h8b"
PAIR2_REPEAT = "h8a_pair2_purchase_risk_repeat"


def h8b_section(loaded, rule) -> Dict[str, Any]:
    conds = sorted(c for c in loaded if c.startswith("h8b_"))
    out = {"trigger_rule": "D110: H8a pair 2 fires under the rule above",
           "trigger_met": bool(rule["pairs"]["pair2_purchase_risk"]["fires"]), "h8b_conditions_found": conds}
    if not conds or FRESH_CONTROL not in loaded or PAIR2_REPEAT not in loaded:
        out["within_window"] = None
        return out
    stable = lambda recs: {r["customer_id"]: bool(r["drifted"]) for r in recs if r["stability_tier"] == "stable"}
    ctrl, rep, orig = stable(loaded[FRESH_CONTROL]), stable(loaded[PAIR2_REPEAT]), stable(loaded[PAIRS["pair2_purchase_risk"]["AB"]])
    def net(recs):
        d = stable(recs)
        ids = [i for i in d if i in ctrl]
        return round(sum(d[i] for i in ids) / len(ids) - sum(ctrl[i] for i in ids) / len(ids), 4) if ids else None
    ids = [i for i in orig if i in rep]
    out["within_window"] = {
        "h8b_net": {c: net(loaded[c]) for c in conds},
        "pair2_repeat_net": net(loaded[PAIR2_REPEAT]),
        "window_drift_pair2_original_minus_repeat": round(sum(orig[i] for i in ids) / len(ids) - sum(rep[i] for i in ids) / len(ids), 4)
        if ids else None,
        "note": "H8b is compared with the repeat of pair 2 and the fresh control from the same window"}
    return out


def evaluate_h8(experiments_output_dir: Path, finalized_ground_truth_path: Path) -> Dict[str, Any]:
    with open(finalized_ground_truth_path) as f:
        ground_truth = json.load(f)
    print("Loading the H8a pairs, their alone conditions and the clean re-run control...")
    loaded = load_pairs(experiments_output_dir, ground_truth)
    control = load_control(experiments_output_dir, ground_truth)
    net = {s: {n: pair_analysis(sp, loaded, control, s, True, n) for n, sp in PAIRS.items()} for s in STRATA}
    raw = {s: {n: pair_analysis(sp, loaded, control, s, False, n) for n, sp in PAIRS.items()} for s in STRATA}
    rule = decision_rule(net[PRIMARY_STRATUM])
    return {
        "hypothesis": "H8a/H8b",
        "primary_stratum": PRIMARY_STRATUM,
        "control_condition": CONTROL_CONDITION,
        "stratum_sizes": {s: net[s]["pair2_purchase_risk"].get("n_customers", 0) for s in STRATA},
        "pairs": net[PRIMARY_STRATUM],
        "by_stratum": {s: net[s] for s in STRATA if s != PRIMARY_STRATUM},
        "raw_not_net": raw,
        "decision_rule": rule,
        "locked_reading_net_stable": "D109, approved 2026-12-07",
        "overlap_note": "pair 2 touches fields that carry weight in H2 and H4; H8a pair 2 and H8b examine the same territory "
                        "at different granularities and are not independent confirmations of each other",
        "h8b": h8b_section(loaded, rule),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments_output", default="experiments_output")
    ap.add_argument("--finalized_ground_truth", default="experiments_output/finalized_ground_truth.json")
    ap.add_argument("--out", default="experiments_output/evaluation/h8_results.json")
    a = ap.parse_args()
    res = evaluate_h8(Path(a.experiments_output), Path(a.finalized_ground_truth))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
