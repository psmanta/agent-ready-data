#!/usr/bin/env python3
"""
Evaluate H7 — Breadth Effects ("does it keep compounding as fields pile up, or saturate?")
==========================================================================================
The Agentic Data Contract · Pillar 1: Authoritative · Experiment 1b

A fixed accumulation ladder: 1 field (churn risk), 3, 6, then all (about 11) fields, each at 15% per-field magnitude.

DECISION RULE (R3-12 / D58, approved; the owner's rule with three definitions made exact):
  * Net drift: each rung's drift minus the clean re-run control's drift, on the same customers, in the STABLE stratum
    (primary; boundary and all are reported alongside). The primary population is the stable customers present in every
    rung and in the control, so every rung shares one denominator.
  * Below floor: if the peak net drift is under M = 10 points, the shape is not assessed.
  * Erratic: a statistically significant FALL between consecutive rungs (one-sided exact McNemar on the paired customers,
    p < 0.05), not any dip.
  * Saturating: the increase from 6 fields to all is under 0.25 of the increase from 1 to 3.
  * Growing: otherwise.
  Order of checks: below floor, then erratic, then saturating or growing.
  LOCKED READING (proposed, needs the owner's approval like D74): if the increase from 1 to 3 is zero or negative and no fall
  is significant, the ratio is undefined and the shape is "flat start" (descriptive), never "saturating".

CAVEAT (goes in the text): the ladder adds the most important fields first, so a flattening may mean "the remaining fields
matter little", not "the agent saturates"; H1's single-field rates can help separate the two (exploratory).
"""

import json
import sys
from math import comb
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_core import load_condition
from evaluate_h2 import CONTROL_CONDITION, load_control
from evaluate_h3 import in_stratum

RUNGS = ["h7_breadth_1field", "h7_breadth_3fields", "h7_breadth_6fields", "h7_breadth_all"]
STRATA = ("stable", "boundary", "all")
PRIMARY_STRATUM = "stable"
MATERIALITY_M = 0.10
SATURATION_RATIO = 0.25
ALPHA_FALL = 0.05


def load_rungs(experiments_output_dir: Path, ground_truth: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    cdir = experiments_output_dir / "conditions"
    loaded = {c: load_condition(cdir / c, ground_truth) for c in RUNGS}
    for c in RUNGS:
        print(f"  Loaded {c}: {len(loaded[c])} records")
    return loaded


def fall_test(upper: List[bool], lower: List[bool]) -> Dict[str, Any]:
    """One-sided exact McNemar for a FALL from rung k (upper) to rung k+1 (lower), paired by customer."""
    b = sum(1 for u, l in zip(upper, lower) if u and not l)      # drifted at k, not at k+1
    c = sum(1 for u, l in zip(upper, lower) if l and not u)
    n = b + c
    p = sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n if n else 1.0
    return {"drifted_only_at_lower_rung": b, "drifted_only_at_higher_rung": c, "p_one_sided_fall": round(p, 6)}


def n_fields(records: List[Dict[str, Any]]) -> int:
    return max((len(r["dither_fields"]) for r in records), default=0)


def ladder(loaded, control, stratum: str) -> Dict[str, Any]:
    ctrl = {r["customer_id"]: bool(r["drifted"]) for r in control if in_stratum(r, stratum)}
    by = {c: {r["customer_id"]: bool(r["drifted"]) for r in loaded[c] if in_stratum(r, stratum)} for c in RUNGS}
    ids = sorted(i for i in ctrl if all(i in by[c] for c in RUNGS))
    if not ids:
        return {"n_customers": 0, "shape": "no_data"}
    n = len(ids)
    c_rate = sum(ctrl[i] for i in ids) / n
    rungs = []
    for c in RUNGS:
        d = sum(by[c][i] for i in ids) / n
        rungs.append({"condition": c, "fields": n_fields(loaded[c]), "drift": round(d, 4), "net": round(d - c_rate, 4)})
    falls = []
    for k in range(len(RUNGS) - 1):
        t = fall_test([by[RUNGS[k]][i] for i in ids], [by[RUNGS[k + 1]][i] for i in ids])
        falls.append({"from": RUNGS[k], "to": RUNGS[k + 1], **t, "significant": t["p_one_sided_fall"] < ALPHA_FALL})
    net = [r["net"] for r in rungs]
    peak = max(net)
    inc13, inc6all = net[1] - net[0], net[3] - net[2]
    if peak < MATERIALITY_M:
        shape = "below_floor"
    elif any(f["significant"] for f in falls):
        shape = "erratic"
    elif inc13 <= 0:
        shape = "flat_start"
    elif inc6all < SATURATION_RATIO * inc13:
        shape = "saturating"
    else:
        shape = "growing"
    return {"n_customers": n, "control_drift": round(c_rate, 4), "rungs": rungs, "falls": falls,
            "peak_net": round(peak, 4), "increase_1_to_3": round(inc13, 4), "increase_6_to_all": round(inc6all, 4),
            "ratio_6all_over_13": round(inc6all / inc13, 4) if inc13 > 0 else None, "shape": shape}


def evaluate_h7(experiments_output_dir: Path, finalized_ground_truth_path: Path) -> Dict[str, Any]:
    with open(finalized_ground_truth_path) as f:
        ground_truth = json.load(f)
    print("Loading the H7 ladder and the clean re-run control...")
    loaded = load_rungs(experiments_output_dir, ground_truth)
    control = load_control(experiments_output_dir, ground_truth)
    per = {s: ladder(loaded, control, s) for s in STRATA}
    primary = per[PRIMARY_STRATUM]
    return {
        "hypothesis": "H7",
        "primary_stratum": PRIMARY_STRATUM,
        "control_condition": CONTROL_CONDITION,
        "stratum_sizes": {s: per[s]["n_customers"] for s in STRATA},
        "ladder": primary,
        "by_stratum": {s: per[s] for s in STRATA if s != PRIMARY_STRATUM},
        "decision_rule": {"M": MATERIALITY_M, "saturation_ratio": SATURATION_RATIO, "alpha_fall": ALPHA_FALL,
                          "shape": primary["shape"],
                          "locked_reading_flat_start": "proposed; needs owner approval",
                          "caveat": "the ladder adds the most important fields first, so a flattening may mean the remaining "
                                    "fields matter little, not that the agent saturates"},
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments_output", default="experiments_output")
    ap.add_argument("--finalized_ground_truth", default="experiments_output/finalized_ground_truth.json")
    ap.add_argument("--out", default="experiments_output/evaluation/h7_results.json")
    a = ap.parse_args()
    res = evaluate_h7(Path(a.experiments_output), Path(a.finalized_ground_truth))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
