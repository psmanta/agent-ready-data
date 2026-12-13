#!/usr/bin/env python3
"""
Evaluate H6 — Boundary Customer Vulnerability ("who is most exposed?")
=======================================================================
The Agentic Data Contract · Pillar 1: Authoritative · Experiment 1b

Are boundary customers (whose clean baseline runs disagreed) more exposed to corrupted data than stable customers, beyond the
flipping they do on their own?

DECISION RULE (R3-12 / D58, approved). Raw drift cannot answer this: boundary customers flip at their own floor whatever the
corruption does, so every comparison is NET of each customer's own clean re-run control (h0_clean_rerun_1).
  1. Eligible conditions: all-customer net drift (condition drift minus control drift, same customers) at least M = 10 points.
     Fewer than 8 eligible conditions: "not assessable".
  2. The boundary tiers (lightly + deeply + tied) are pooled for the rule, and reported separately, descriptively.
  3. Fires if the pooled boundary tier's net drift beats stable's in at least 75% of eligible conditions AND a customer-level
     one-sided 95% bootstrap interval for the mean boundary-minus-stable net drift is above 0. Each customer's net drift is
     their average drift over the eligible conditions minus their own control-run drift.
  4. Tier 2 (descriptive, never a headline): the gap is quoted in points and as a multiplier (boundary mean net / stable mean
     net) with a customer-level bootstrap 95% interval; if stable's net drift is not distinguishable from zero (its 95%
     interval includes zero), the multiplier is "not defined" and only the gap in points is quoted.
  M is deliberately NOT applied to the gap (owner's decision): H6 is a claim about relative exposure.

Descriptive extras: per-tier net drift per condition (a tier under 30 customers is pooled with its neighbor: tied with deeply,
deeply with lightly); a per-condition Fisher check (descriptive only); the "general fragility" cross-tab (boundary-minus-stable
net drift on low-importance conditions such as h1_category_identity and h1_individual_email).

Not built here (needs data outside the decision files): the refined-run enrichments (primary-vote reliability, a continuous
boundary measure, "confidently wrong, round 2"), which read refine_boundary_convergence.py's output, and the confidence
enrichment, which needs each customer's baseline confidence.
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_core import load_condition, fishers_exact_tier_check
from evaluate_h2 import CONTROL_CONDITION, load_control

MATERIALITY_M = 0.10            # D57
MIN_ELIGIBLE = 8
SHARE_REQUIRED = 0.75
MIN_TIER_SIZE = 30
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261203
BOUNDARY_TIERS = ("lightly_boundary", "deeply_boundary", "tied_no_majority")
LOW_IMPORTANCE_CONDITIONS = ("h1_category_identity", "h1_individual_email")


def group_of(tier):
    return "stable" if tier == "stable" else ("boundary" if tier in BOUNDARY_TIERS else None)


def load_all_conditions(experiments_output_dir: Path, ground_truth: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Every dithered condition in conditions/ (anything that is not the clean control)."""
    cdir = experiments_output_dir / "conditions"
    loaded = {}
    for d in sorted(p for p in cdir.iterdir() if p.is_dir()):
        if (d / "control.json").exists() or d.name.startswith("h0_") or d.name.startswith("h8b_") or d.name.endswith("_repeat"):
            continue                      # the control, and D110's follow-up window (collected outside the randomized blocks)
        loaded[d.name] = load_condition(d, ground_truth)
    print(f"  Loaded {len(loaded)} dithered conditions")
    return loaded


def _rate(xs):
    return sum(xs) / len(xs) if xs else None


def _pct(sorted_vals, q):
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def condition_table(loaded, control) -> Dict[str, Dict[str, Any]]:
    """Per condition: net drift for all customers, stable, the pooled boundary tier and each boundary tier."""
    ctrl = {r["customer_id"]: (bool(r["drifted"]), r["stability_tier"]) for r in control}
    out = {}
    for cid, recs in loaded.items():
        rows = [(bool(r["drifted"]), ctrl[r["customer_id"]][0], r["stability_tier"]) for r in recs if r["customer_id"] in ctrl]
        def net(pred):
            sel = [(d, c) for d, c, t in rows if pred(t)]
            if not sel:
                return {"n": 0, "drift": None, "control": None, "net": None}
            d, c = _rate([x[0] for x in sel]), _rate([x[1] for x in sel])
            return {"n": len(sel), "drift": round(d, 4), "control": round(c, 4), "net": round(d - c, 4),
                    "drifted": sum(x[0] for x in sel)}
        entry = {"all": net(lambda t: True), "stable": net(lambda t: t == "stable"),
                 "boundary": net(lambda t: t in BOUNDARY_TIERS)}
        entry["tiers"] = {t: net(lambda tt, t=t: tt == t) for t in BOUNDARY_TIERS}
        s, b = entry["stable"], entry["boundary"]
        entry["fisher_boundary_vs_stable"] = (fishers_exact_tier_check(b["drifted"], b["n"], s["drifted"], s["n"])
                                              if s["n"] and b["n"] else None)
        out[cid] = entry
    return out


def pooled_tiers(control) -> Dict[str, Any]:
    """Descriptive tiers, with any tier under 30 customers pooled with its neighbor (tied -> deeply -> lightly)."""
    sizes = {t: sum(1 for r in control if r["stability_tier"] == t) for t in BOUNDARY_TIERS}
    mapping = {t: t for t in BOUNDARY_TIERS}
    if sizes["tied_no_majority"] < MIN_TIER_SIZE:
        mapping["tied_no_majority"] = "deeply_boundary"
    deep_total = sum(n for t, n in sizes.items() if mapping[t] == "deeply_boundary")
    if deep_total < MIN_TIER_SIZE:
        for t in BOUNDARY_TIERS:
            if mapping[t] == "deeply_boundary":
                mapping[t] = "lightly_boundary"
    return {"sizes": sizes, "reported_as": mapping, "min_tier_size": MIN_TIER_SIZE}


def decision_rule(loaded, control, table) -> Dict[str, Any]:
    eligible = sorted(c for c, e in table.items() if e["all"]["net"] is not None and e["all"]["net"] >= MATERIALITY_M)
    base = {"M": MATERIALITY_M, "eligible_conditions": eligible, "n_eligible": len(eligible), "min_eligible": MIN_ELIGIBLE,
            "tier": 2, "materiality_applied_to_gap": False}
    if len(eligible) < MIN_ELIGIBLE:
        return {**base, "status": "not_assessable", "fires": False,
                "reason": f"only {len(eligible)} condition(s) have all-customer net drift of at least M (need {MIN_ELIGIBLE})"}

    beats = [c for c in eligible if table[c]["boundary"]["net"] is not None and table[c]["stable"]["net"] is not None
             and table[c]["boundary"]["net"] > table[c]["stable"]["net"]]
    share = len(beats) / len(eligible)

    # customer-level net drift over the eligible conditions, net of each customer's own control run
    ctrl = {r["customer_id"]: (bool(r["drifted"]), r["stability_tier"]) for r in control}
    drift = {c: {r["customer_id"]: bool(r["drifted"]) for r in loaded[c]} for c in eligible}
    ids = [i for i in ctrl if group_of(ctrl[i][1]) and all(i in drift[c] for c in eligible)]
    netc = {i: sum(drift[c][i] for c in eligible) / len(eligible) - ctrl[i][0] for i in ids}
    S = [netc[i] for i in ids if ctrl[i][1] == "stable"]
    B = [netc[i] for i in ids if ctrl[i][1] in BOUNDARY_TIERS]
    if not S or not B:
        return {**base, "status": "not_assessable", "fires": False, "reason": "a group (stable or boundary) is empty"}
    ms, mb = sum(S) / len(S), sum(B) / len(B)
    rng = random.Random(BOOTSTRAP_SEED)
    gaps, mults, smeans = [], [], []
    for _ in range(BOOTSTRAP_REPS):
        s = [S[rng.randrange(len(S))] for _ in S]
        b = [B[rng.randrange(len(B))] for _ in B]
        a, c = sum(s) / len(s), sum(b) / len(b)
        gaps.append(c - a); smeans.append(a)
        mults.append(c / a if a > 0 else None)
    gaps.sort(); smeans.sort()
    lower_one_sided = _pct(gaps, 0.05)
    stable_ci = [_pct(smeans, 0.025), _pct(smeans, 0.975)]
    stable_distinguishable = stable_ci[0] > 0 or stable_ci[1] < 0
    if stable_distinguishable and ms > 0 and all(m is not None for m in mults):
        ms_sorted = sorted(mults)
        multiplier = {"defined": True, "value": round(mb / ms, 3),
                      "ci95": [round(_pct(ms_sorted, 0.025), 3), round(_pct(ms_sorted, 0.975), 3)]}
    else:
        multiplier = {"defined": False, "value": None, "ci95": None,
                      "reason": "stable customers' net drift is not distinguishable from zero"}
    fires = share >= SHARE_REQUIRED and lower_one_sided > 0
    return {**base, "status": "assessed", "fires": fires,
            "n_conditions_boundary_beats_stable": len(beats), "share_boundary_beats_stable": round(share, 4),
            "share_required": SHARE_REQUIRED, "share_met": share >= SHARE_REQUIRED,
            "n_stable_customers": len(S), "n_boundary_customers": len(B),
            "stable_mean_net_drift": round(ms, 4), "boundary_mean_net_drift": round(mb, 4),
            "gap_points": round(mb - ms, 4), "gap_one_sided_95_lower": round(lower_one_sided, 4),
            "gap_interval_above_zero": lower_one_sided > 0,
            "stable_mean_ci95": [round(x, 4) for x in stable_ci], "multiplier": multiplier,
            "bootstrap": f"{BOOTSTRAP_REPS} customer-level resamples within each group, seed {BOOTSTRAP_SEED}",
            "wording": ("boundary customers were more exposed (Tier 2: quote the gap in points"
                        + (" and the multiplier)" if multiplier["defined"] else "; the multiplier is not defined)"))
                       if fires else "no differential exposure shown (Tier 2)"}


def fragility_crosstab(table) -> Dict[str, Any]:
    out = {}
    for c in LOW_IMPORTANCE_CONDITIONS:
        if c in table:
            s, b = table[c]["stable"]["net"], table[c]["boundary"]["net"]
            out[c] = {"stable_net": s, "boundary_net": b,
                      "boundary_minus_stable": round(b - s, 4) if s is not None and b is not None else None}
    return {"note": "elevated boundary drift on low-importance conditions suggests general fragility; descriptive only",
            "conditions": out}


def evaluate_h6(experiments_output_dir: Path, finalized_ground_truth_path: Path) -> Dict[str, Any]:
    with open(finalized_ground_truth_path) as f:
        ground_truth = json.load(f)
    print("Loading every dithered condition and the clean re-run control...")
    loaded = load_all_conditions(experiments_output_dir, ground_truth)
    control = load_control(experiments_output_dir, ground_truth)
    table = condition_table(loaded, control)
    sizes = {"stable": sum(1 for r in control if r["stability_tier"] == "stable"),
             "boundary": sum(1 for r in control if r["stability_tier"] in BOUNDARY_TIERS),
             "all": len(control)}
    return {
        "hypothesis": "H6",
        "control_condition": CONTROL_CONDITION,
        "groups": {"stable": "stability_tier == stable", "boundary": "lightly + deeply + tied (pooled for the rule)"},
        "group_sizes": sizes,
        "descriptive_tiers": pooled_tiers(control),
        "n_conditions": len(table),
        "conditions": table,
        "decision_rule": decision_rule(loaded, control, table),
        "general_fragility": fragility_crosstab(table),
        "not_built": ["refined-run enrichments (refine_boundary_convergence.py output)", "confidence enrichment (baseline confidence)"],
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments_output", default="experiments_output")
    ap.add_argument("--finalized_ground_truth", default="experiments_output/finalized_ground_truth.json")
    ap.add_argument("--out", default="experiments_output/evaluation/h6_results.json")
    a = ap.parse_args()
    res = evaluate_h6(Path(a.experiments_output), Path(a.finalized_ground_truth))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
