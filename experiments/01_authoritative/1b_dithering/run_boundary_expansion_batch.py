#!/usr/bin/env python3
"""
Boundary expansion through the Message Batches API (D117; Amendment 2, A2; an analysis-stage artifact).
=======================================================================================================
Amendment 1 sends every confirmatory call through batch mode and never mixes modes, including boundary-expansion runs;
the frozen `run_boundary_expansion.py` calls the agent one request at a time. This driver keeps the frozen loop's logic
(the same boundary subset, the same rounds of up to 10 extra runs, the same 60-run cap and convergence rule, reusing the
frozen functions) and changes only how each run is sent:

  * **One batch per run.** Each of a round's runs is its own batch holding one copy of every customer still being refined,
    submitted after the previous run's batch has ended. Copies inside one batch agree (the October batch smoke check), so
    repeating a customer inside a batch would sample nothing; separate batches, in sequence, are separate draws.
  * **Only valid decisions count.** Each run's batch writes to a raw file; requests that fail or return no HIGH, MEDIUM or
    LOW decision are resent (up to two more batches), and only valid decisions are copied to the run's decisions file,
    which the frozen convergence check reads.
  * **Resumable.** A run whose decisions file exists is skipped; an interrupted batch is resumed, never paid for twice.
  * **The same guards as the collection:** the pinned request libraries, the endpoint guard (D115), `--yes` before any
    call, and keeping the Mac awake while it runs.

Refined runs never change the reference decision of a stable, lightly boundary or deeply boundary customer; they only
establish tied customers' reference decisions and feed H6's descriptive extras. Disclosed: the refined runs are minutes
apart, whereas the five baseline runs were nine blocks apart, so the refined spread may understate a customer's wobble
(use --gap_seconds to space the runs).

    python3 run_boundary_expansion_batch.py --dry_run
    python3 run_boundary_expansion_batch.py --yes
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_boundary_subset import load_boundary_customer_ids, extract_subset      # noqa: E402
from prepare_next_batch import prepare_batch_input                                  # noqa: E402
from refine_boundary_convergence import MAX_TOTAL_RUNS, PRECISION_THRESHOLD_PP      # noqa: E402
from run_boundary_expansion import BATCH_SIZE, PRIMARY_RUNS, SAFETY_MAX_ROUNDS, run_convergence_check  # noqa: E402

EO = HERE / "experiments_output"
VALID = ("HIGH_PRIORITY", "MEDIUM_PRIORITY", "LOW_PRIORITY")
RETRIES = 2


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one_run(records, run_name: str, decisions_dir: Path, model: str, client, poll: float, log) -> Dict[str, Any]:
    """One run = one batch (plus retry batches for anything not valid). Writes <run_name>.decisions.jsonl."""
    import batch_runner as BR
    final = decisions_dir / f"{run_name}.decisions.jsonl"
    if final.exists():
        return {"skipped": True, "valid": len(read_jsonl(final))}
    raw = decisions_dir / f"{run_name}.raw.jsonl"
    state = decisions_dir / f"{run_name}.batches.json"
    meta = decisions_dir / f"{run_name}.meta.jsonl"
    inp = decisions_dir / f"{run_name}.input.jsonl"
    inp.write_text("".join(json.dumps(r, default=str) + "\n" for r in records))
    by_id = {r["record_id"]: r for r in records}
    valid: Dict[str, Dict[str, Any]] = {}
    for attempt in range(RETRIES + 1):
        need = [by_id[i] for i in by_id if i not in valid]
        if not need:
            break
        BR.run_batch(need, decisions_path=raw, state_path=state, meta_path=meta, input_path=inp, model=model,
                     temperature=0.0, client=client, poll_seconds=poll, log=log)
        for row in read_jsonl(raw):
            if row.get("record_id") in by_id and row.get("business_decision") in VALID:
                valid[row["record_id"]] = row
    final.write_text("".join(json.dumps(valid[i]) + "\n" for i in by_id if i in valid))
    return {"skipped": False, "valid": len(valid), "missing": len(by_id) - len(valid)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline_reference", type=Path, default=EO / "baseline" / "baseline_reference.json")
    ap.add_argument("--baseline_input", type=Path, default=EO / "baseline" / "agent_input" / "baseline_customers.jsonl")
    ap.add_argument("--record_id_map", type=Path, default=EO / "baseline" / "record_id_map.json")
    ap.add_argument("--out", type=Path, default=EO / "baseline" / "boundary_expansion")
    ap.add_argument("--model", default="claude-haiku-4-5-20251001")
    ap.add_argument("--poll_seconds", type=float, default=20.0)
    ap.add_argument("--gap_seconds", type=float, default=0.0, help="wait between runs (spaces the draws in time)")
    ap.add_argument("--no_caffeinate", action="store_true")
    ap.add_argument("--allow_version_mismatch", action="store_true", help="never for confirmatory data")
    ap.add_argument("--allow_other_endpoint", action="store_true", help="never for confirmatory data")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)

    by_tier = load_boundary_customer_ids(a.baseline_reference)
    ids = by_tier["deeply_boundary"] + by_tier["lightly_boundary"] + by_tier["tied_no_majority"]
    print(f"boundary customers: {len(ids)} (deeply {len(by_tier['deeply_boundary'])}, lightly {len(by_tier['lightly_boundary'])}, "
          f"tied {len(by_tier['tied_no_majority'])}); at most {len(ids) * (MAX_TOTAL_RUNS - PRIMARY_RUNS):,} calls, "
          f"one batch per run, cap {MAX_TOTAL_RUNS} runs, precision +-{PRECISION_THRESHOLD_PP / 2:.0f} points")
    if not ids:
        print("nothing to expand.")
        return 0
    if a.dry_run:
        print("dry run: nothing was sent.")
        return 0
    if not a.yes:
        print("❌ this would make real API calls. Re-run with --yes (or --dry_run to just look).")
        return 2
    import business_decision_agent as BDA
    import batch_runner as BR
    import run_collection as RC
    if BDA.request_stack_mismatches() and not a.allow_version_mismatch:
        print("❌ the request libraries differ from the pinned versions; nothing was sent.")
        return 2
    if BDA.endpoint_problems() and not a.allow_other_endpoint:
        print("❌ the calls would not go straight to Anthropic's API on your own key:\n   " + "\n   ".join(BDA.endpoint_problems()))
        return 2
    RC.keep_awake(a.no_caffeinate)
    client = BR.default_client()

    decisions_dir = a.out / "decisions"
    decisions_dir.mkdir(parents=True, exist_ok=True)
    if not (a.out / "boundary_subset.jsonl").exists():
        extract_subset(ids, a.baseline_input, a.record_id_map, a.out)
    current_n, round_num, log = PRIMARY_RUNS, 1, print
    while round_num <= SAFETY_MAX_ROUNDS:
        size = min(BATCH_SIZE, MAX_TOTAL_RUNS - current_n)
        if size <= 0:
            break
        inp = decisions_dir / f"batch{round_num}_input.jsonl"
        n = prepare_batch_input(a.out, round_num, inp)
        if n == 0:
            print("everyone has resolved.")
            break
        records = read_jsonl(inp)
        print(f"round {round_num}: {n} customer(s), {size} run(s) (n {current_n} -> {current_n + size})")
        for k in range(1, size + 1):
            r = one_run(records, f"batch{round_num}_run{k}", decisions_dir, a.model, client, a.poll_seconds, log)
            print(f"  run {k}: {'already done' if r['skipped'] else str(r['valid']) + ' valid' + (', ' + str(r['missing']) + ' still missing' if r.get('missing') else '')}")
            if a.gap_seconds and not r["skipped"] and k < size:
                time.sleep(a.gap_seconds)
        current_n += size
        res = run_convergence_check(a.baseline_reference, a.out, decisions_dir)
        status = {s: sum(1 for x in res.values() if x["status"] == s) for s in ("converged", "needs_more_runs", "did_not_converge_at_cap")}
        print(f"  convergence at n={current_n}: {status}")
        if status["needs_more_runs"] == 0:
            break
        round_num += 1
    print(f"done: refined_classification.json in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
