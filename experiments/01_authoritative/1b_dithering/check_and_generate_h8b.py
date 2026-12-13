#!/usr/bin/env python3
"""
Check and Generate H8b — Experiment 1b: Dithering
==================================================
The Agentic Data Contract · Pillar 1: Authoritative

H8b's locked decision rule, as revised by D110 (owner, 2026-12-07; Revision 3, R3-19). Run AFTER the main collection has been
collected (collect_results.py), so that h8a_pair2_purchase_risk, its two "alone" conditions and the clean re-run control have
decisions. This script makes no API calls.

1. TRIGGER. H8b is generated only if H8a's pair 2 FIRES under the H8a decision rule (R3-12, read per D109): stable customers,
   drift net of the clean re-run control, excess over the inclusion-exclusion prediction at least M = 10 points with its 95%
   interval above 0 after Holm across the two pairs. The trigger is computed by evaluate_h8.py itself, so the follow-up can
   never contradict its parent result. (The amendment's original trigger, all customers, raw drift, more than 20% relative
   excess, is retired; it could generate H8b for a synergy H8a does not find.)
2. FIELD CHOICE (mechanical, unchanged in spirit): within Purchase Behavior and within Risk Factors, the field whose single-field
   condition has the highest drift NET of the control among STABLE customers.
3. THE FOLLOW-UP WINDOW. H8b is generated after the main run, so it cannot sit in the randomized blocks. To keep the window
   effect out of its comparison, three conditions are generated together and collected in ONE block (one window):
     h8b_<field_a>_<field_b>               the H8b condition
     h0_clean_rerun_h8b                     a fresh clean re-run control (same records as h0_clean_rerun_1)
     h8a_pair2_purchase_risk_repeat         a repeat of H8a pair 2 (same records)
   H8b is compared with the repeat and the fresh control from the same window; the gap between the original and the repeated
   pair 2 is reported as that window's drift. The script prints the follow-up plan and run commands.

If the trigger does not fire, nothing is generated: "no category-level interaction, so no field-level tracing was needed" is a
complete result. Either way the decision is written to <experiments_output>/h8b_decision.json.

Usage (from 1b_dithering/):
    python3 check_and_generate_h8b.py --experiments_output experiments_output \\
        --finalized_ground_truth experiments_output/finalized_ground_truth.json
"""

import argparse
import contextlib
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

current_file = Path(__file__).resolve()
sys.path.insert(0, str(current_file.parent))
sys.path.insert(0, str(current_file.parent.parent.parent.parent / "shared" / "data_generation"))

from dither_engine import DitherEngine, build_h8b_condition   # noqa: E402
from evaluate_core import load_condition                      # noqa: E402
import evaluate_h8                                            # noqa: E402
from evaluate_h2 import load_control                          # noqa: E402

# Fields with a single-field condition, per category (the candidates for H8b's mechanical field choice).
PURCHASE_BEHAVIOR_INDIVIDUAL_FIELDS = {
    "last_purchase_days_ago":  "h1_individual_last_purchase_days_ago",
    "lifetime_value_estimate": "h1_individual_lifetime_value_estimate",
    "total_spend":             "h2_total_spend_mag15pct",
}
RISK_FACTORS_INDIVIDUAL_FIELDS = {
    "churn_risk_score": "h2_churn_risk_score_mag15pct",
}

FRESH_CONTROL = "h0_clean_rerun_h8b"
PAIR2_REPEAT = "h8a_pair2_purchase_risk_repeat"
FOLLOWUP_PLAN_DIR = "collection_followup"

INTERNAL_ONLY_FIELDS = {"customer_id"}


def strip_internal_fields(customer: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in customer.items() if k not in INTERNAL_ONLY_FIELDS and not k.startswith("_dither")}


def assign_record_ids(customers: List[Dict[str, Any]], prefix: str = "H8B") -> List[Dict[str, Any]]:
    out = []
    for c in customers:
        c = dict(c)
        c["record_id"] = f"{prefix}_{hashlib.md5(c['customer_id'].encode()).hexdigest()[:12].upper()}"
        out.append(c)
    return out


def verify_uniqueness(records: List[Dict[str, Any]], context: str, id_field: str = "record_id") -> None:
    ids = [r.get(id_field) for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate {id_field} detected in {context}: investigate before proceeding.")


def trigger(experiments_output: Path, gt_path: Path) -> Dict[str, Any]:
    """H8a's own evaluation, reused: H8b runs only if pair 2 fires."""
    with contextlib.redirect_stdout(io.StringIO()):
        res = evaluate_h8.evaluate_h8(experiments_output, gt_path)
    p2 = res["pairs"]["pair2_purchase_risk"]
    v = res["decision_rule"]["pairs"]["pair2_purchase_risk"]
    return {"rule": "H8a pair 2 fires (R3-12, D109): stable, net of the control, excess >= M with its 95% interval above 0 after Holm",
            "fires": bool(v["fires"]), "excess": p2.get("excess"), "ci95": p2.get("ci95"), "p_holm": p2.get("p_holm"),
            "additive_prediction": p2.get("additive_prediction"), "observed_combined": p2.get("observed_combined"),
            "n_customers": p2.get("n_customers")}


def stable_net_drift(records, control) -> float:
    ctrl = {r["customer_id"]: bool(r["drifted"]) for r in control if r["stability_tier"] == "stable"}
    pairs = [(bool(r["drifted"]), ctrl[r["customer_id"]]) for r in records if r["customer_id"] in ctrl]
    if not pairs:
        raise ValueError("no stable customers in common with the control")
    return sum(d for d, _ in pairs) / len(pairs) - sum(c for _, c in pairs) / len(pairs)


def select_top_field(candidates: Dict[str, str], experiments_output: Path, ground_truth, control) -> Tuple[str, Dict[str, float]]:
    rates = {}
    for field, cid in candidates.items():
        cdir = experiments_output / "conditions" / cid
        if not (cdir / "decisions.jsonl").exists():
            raise FileNotFoundError(f"{cid} has no decisions.jsonl: collect the main run before checking H8b")
        rates[field] = round(stable_net_drift(load_condition(cdir, ground_truth), control), 6)
    top = max(sorted(rates), key=lambda f: rates[f])        # ties: alphabetical, so the choice is deterministic
    return top, rates


def _write_condition(cond_dir: Path, records: List[Dict[str, Any]]) -> None:
    cond_dir.mkdir(parents=True, exist_ok=False)
    (cond_dir / "agent_input.jsonl").write_text("".join(json.dumps(strip_internal_fields(r), default=str) + "\n" for r in records))
    (cond_dir / "dither_reference.json").write_text(json.dumps(records, indent=2, default=str))


def generate_h8b_data(field_a: str, field_b: str, experiments_output: Path, seed: int) -> str:
    customers = json.load(open(experiments_output / "ground_truth" / "canonical_customers.json"))
    config = build_h8b_condition(field_a=field_a, field_b=field_b, seed=seed)
    recs = assign_record_ids(DitherEngine(config).apply(customers), prefix="H8B")
    verify_uniqueness(recs, f"{config.condition_id} agent input")
    _write_condition(experiments_output / "conditions" / config.condition_id, recs)
    return config.condition_id


def copy_condition(experiments_output: Path, source: str, target: str, prefix: str) -> None:
    """A repeat of an existing condition: the same records (same inputs) under new record ids."""
    src = experiments_output / "conditions" / source
    recs = json.load(open(src / "dither_reference.json"))
    recs = [{**r, "record_id": f"{prefix}_{r['record_id']}"} for r in recs]
    verify_uniqueness(recs, f"{target} agent input")
    _write_condition(experiments_output / "conditions" / target, recs)
    if (src / "control.json").exists():
        shutil.copy(src / "control.json", experiments_output / "conditions" / target / "control.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments_output", type=Path, default=Path("experiments_output"))
    ap.add_argument("--finalized_ground_truth", type=Path, default=Path("experiments_output/finalized_ground_truth.json"))
    ap.add_argument("--seed", type=int, default=999, help="seed for H8b's dithering (unchanged from the original script)")
    a = ap.parse_args(argv)
    eo, gt_path = a.experiments_output, a.finalized_ground_truth
    out_path = eo / "h8b_decision.json"
    if out_path.exists():
        print(f"❌ {out_path} already exists: the H8b decision is made once. Delete it yourself only if nothing was generated.")
        return 2

    t = trigger(eo, gt_path)
    result: Dict[str, Any] = {"decision_version": "D110", "trigger": t}
    if not t["fires"]:
        result["h8b_generated"] = False
        result["finding"] = ("no category-level interaction between Purchase Behavior and Risk Factors under the H8a rule, "
                             "so no field-level tracing was needed (a complete result)")
        out_path.write_text(json.dumps(result, indent=2, default=str))
        print("H8a pair 2 did not fire: H8b is not generated. Decision saved to", out_path)
        return 0

    ground_truth = json.load(open(gt_path))
    with contextlib.redirect_stdout(io.StringIO()):
        control = load_control(eo, ground_truth)
    field_a, rates_a = select_top_field(PURCHASE_BEHAVIOR_INDIVIDUAL_FIELDS, eo, ground_truth, control)
    field_b, rates_b = select_top_field(RISK_FACTORS_INDIVIDUAL_FIELDS, eo, ground_truth, control)
    h8b = generate_h8b_data(field_a, field_b, eo, a.seed)
    copy_condition(eo, evaluate_h8.CONTROL_CONDITION, FRESH_CONTROL, "CTLH8B")
    copy_condition(eo, "h8a_pair2_purchase_risk", PAIR2_REPEAT, "P2REP")
    followup = [h8b, FRESH_CONTROL, PAIR2_REPEAT]
    result.update({"h8b_generated": True, "selection": {"purchase_behavior": {"chosen": field_a, "stable_net_drift": rates_a},
                                                        "risk_factors": {"chosen": field_b, "stable_net_drift": rates_b}},
                   "followup_conditions": followup,
                   "next_steps": [
                       f"python3 plan_collection.py --experiments_output {eo} --only_conditions {','.join(followup)} "
                       f"--out_dir {eo / FOLLOWUP_PLAN_DIR}",
                       f"python3 run_collection.py --plan_dir {eo / FOLLOWUP_PLAN_DIR} --yes",
                       f"python3 collect_results.py --plan_dir {eo / FOLLOWUP_PLAN_DIR} --experiments_output {eo}"]})
    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"H8a pair 2 fired: generated {h8b} with {field_a} + {field_b}, plus {FRESH_CONTROL} and {PAIR2_REPEAT}.")
    print("Collect all three in ONE follow-up block (one window):")
    for s in result["next_steps"]:
        print("   ", s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
