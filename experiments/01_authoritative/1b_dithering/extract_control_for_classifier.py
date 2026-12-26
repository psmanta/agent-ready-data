#!/usr/bin/env python3
"""
Extract the clean re-run control's texts for the blind judge (D114, Revision 3; an analysis-stage artifact).
================================================================================================================
The frozen `extract_for_classifier.py` emits one row per DITHERED field, and the clean control has none, so it would emit
nothing. The amendment (H5, judged scope) says the control's texts are judged once for each of the three H4 fields, so the
human audit's clean negatives have judge labels and the judge's false-positive rate on unaltered data can be measured. This
script writes exactly that input, in the frozen classifier's {id, field_label, reasoning_text} contract, for the frozen
`classify_detection_llm_judge.py` to run on unchanged. The labels enter no pre-registered test.

    python3 extract_control_for_classifier.py \\
        --condition_dir experiments_output/conditions/h0_clean_rerun_1 \\
        --output classifier_input/h0_clean_rerun_1.jsonl

One row per (customer, H4 field): about 3,000 rows for 1,000 customers. A record without reasoning text, or with a decision
that is not HIGH, MEDIUM or LOW, is skipped and counted. Refuses a directory that is not a clean control.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_for_classifier import FIELD_LABELS     # noqa: E402  (frozen labels, reused, never redefined)
from evaluate_h4 import FIELDS as H4_FIELDS          # noqa: E402  (churn risk, total spend, tenure)

VALID = ("HIGH_PRIORITY", "MEDIUM_PRIORITY", "LOW_PRIORITY")


def extract(condition_dir: Path, output_path: Path) -> Dict[str, int]:
    if not (condition_dir / "control.json").exists():
        raise SystemExit(f"{condition_dir} has no control.json: this script is for the clean re-run control only")
    ref = json.load(open(condition_dir / "dither_reference.json"))
    if any(r.get("_dither_applied") or r.get("_dither_fields") for r in ref):
        raise SystemExit(f"{condition_dir}: a record is marked as dithered; not a clean control")
    decisions = {}
    for line in open(condition_dir / "decisions.jsonl"):
        if line.strip():
            d = json.loads(line)
            decisions[d["record_id"]] = d
    missing = [f for f in H4_FIELDS if f not in FIELD_LABELS]
    if missing:
        raise SystemExit(f"no frozen label for {missing}")
    rows: List[Dict[str, str]] = []
    skipped = 0
    for r in sorted(ref, key=lambda x: x["customer_id"]):
        d = decisions.get(r["record_id"])
        text = (d or {}).get("decision_reasoning") or ""
        if d is None or not text.strip() or d.get("business_decision") not in VALID:
            skipped += 1
            continue
        for field in H4_FIELDS:
            rows.append({"id": f"{r['customer_id']}:{field}", "field_label": FIELD_LABELS[field], "reasoning_text": text})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return {"customers": len(ref), "skipped": skipped, "rows": len(rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition_dir", type=Path, default=HERE / "experiments_output" / "conditions" / "h0_clean_rerun_1")
    ap.add_argument("--output", type=Path, default=HERE / "classifier_input" / "h0_clean_rerun_1.jsonl")
    a = ap.parse_args(argv)
    r = extract(a.condition_dir, a.output)
    print(f"Wrote {r['rows']} classifier input rows ({r['customers'] - r['skipped']} customers x {len(H4_FIELDS)} H4 fields; "
          f"{r['skipped']} skipped) to {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
