#!/usr/bin/env python3
"""
Run the planned blocks through the agent (macro-review decision D25).
====================================================================
Runs each block file through the agent, in block order, so an interrupted run loses nothing and a re-run only does the
missing work. Two modes, same prompt, same parser, same output rows (business_decision_agent.py's shared builders):

  --mode batch     (default; every confirmatory call) each block is ONE Message Batches API batch, at half price. The next
                   block is submitted only after the previous batch has ended, so a block is still one window and the
                   blocks stay in sequence. The batch id is saved before waiting, so a re-run resumes the same batch.
  --mode standard  one call at a time through business_decision_agent.py with --resume (diagnostics only: confirmatory
                   data must not mix modes).

On macOS the runner keeps the machine awake while it runs (caffeinate -i -w <pid>), so idle sleep cannot stall it;
closing the lid can still sleep a laptop on battery. If it does stop, re-run the same command. A block is "complete" only when every task in it has a valid decision
(a real priority, on exactly the input the plan expects); anything else is retried, then reported.

    python3 run_collection.py --plan_dir experiments_output/collection --dry_run        # count, cost, nothing sent
    python3 run_collection.py --plan_dir experiments_output/collection --yes             # run everything
    python3 run_collection.py --plan_dir experiments_output/collection --yes --shard 1/4 # worker 1 of 4

Several workers (--shard i/N) can run at the same time in different terminals: block b belongs to worker
((b - 1) mod N) + 1, so every worker still touches every part of the design, and windows stay mixed. In batch mode
workers' batches overlap in time; one worker (the default) keeps blocks strictly sequential.
Each block records when it started and finished (block_NNNN.window.json) for window analysis; the agent also
writes a run fingerprint (block_NNNN.decisions.meta.jsonl).
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collection_common import (block_paths, block_status, load_plan, read_jsonl, sha256_file,  # noqa: E402
                               DEFAULT_BUDGET_USD, spend_so_far, failure_summary, compute_eras)


def parse_blocks(spec: str, n_blocks: int) -> List[int]:
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    bad = sorted(b for b in out if not 1 <= b <= n_blocks)
    if bad:
        raise SystemExit(f"❌ block(s) {bad} are outside 1..{n_blocks}")
    return sorted(out)


def parse_shard(spec: str):
    try:
        i, n = (int(x) for x in spec.split("/"))
    except ValueError:
        raise SystemExit(f"❌ --shard must look like 2/4, got {spec!r}")
    if not (1 <= i <= n):
        raise SystemExit(f"❌ --shard {spec}: need 1 <= i <= N")
    return i, n


def keep_awake(disabled: bool):
    """macOS: keep the machine from idle-sleeping while this process lives (caffeinate exits when we do)."""
    if disabled or platform.system() != "Darwin" or not shutil.which("caffeinate"):
        return None
    try:
        return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    except Exception as e:
        print(f"  (could not start caffeinate: {e}; keep the machine awake yourself)")
        return None


def run_block_batch(a, b, paths, tasks, n_blocks, log_fn=print):
    """Batch mode for one block: resend whatever is still missing or invalid, one batch per attempt."""
    import batch_runner as BR
    records = {r["record_id"]: r for r in read_jsonl(paths["input"])}
    batches, attempts = [], 0
    st = block_status(a.plan_dir, b, tasks)
    # An unfinished batch from an earlier session is collected first, even if the block now looks complete.
    pending_open = any(not x.get("collected") for x in BR.load_state(paths["batches"]).get("batches", []))
    while (pending_open or not st["complete"]) and attempts <= a.retries:
        attempts += 1
        need = st["missing"] + st["invalid"] + st["bad_hash"]
        t0 = time.time()
        res = BR.run_batch([records[t] for t in need], decisions_path=paths["decisions"], state_path=paths["batches"],
                           meta_path=paths["meta"], input_path=paths["input"], model=a.model,
                           temperature=a.temperature, poll_seconds=a.poll_seconds, log=log_fn)
        if res["batch_id"]:
            batches.append({k: res[k] for k in ("batch_id", "created_at", "ended_at", "counts", "resumed")})
        pending_open = False
        st = block_status(a.plan_dir, b, tasks)
        print(f"  block {b:>3}/{n_blocks}: batch attempt {attempts}, {len(st['valid'])}/{st['n']} valid "
              f"({time.time() - t0:,.0f}s)")
    return st, attempts, batches


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan_dir", type=Path, default=Path("experiments_output/collection"))
    ap.add_argument("--blocks", type=str, default=None, help="e.g. 1-6,9 (default: all)")
    ap.add_argument("--shard", type=str, default=None, help="i/N: run only the blocks belonging to worker i of N")
    ap.add_argument("--agent", type=Path, default=Path(__file__).resolve().parent / "business_decision_agent.py")
    ap.add_argument("--model", type=str, default="claude-haiku-4-5-20251001")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--retries", type=int, default=2, help="extra attempts per block if tasks are still missing or invalid")
    ap.add_argument("--mode", choices=("batch", "standard"), default="batch",
                    help="batch (default; Message Batches API, half price) or standard (one call at a time; diagnostics)")
    ap.add_argument("--poll_seconds", type=float, default=60.0, help="batch mode: seconds between status checks")
    ap.add_argument("--no_caffeinate", action="store_true", help="do not keep the machine awake (macOS)")
    ap.add_argument("--allow_other_endpoint", action="store_true",
                    help="run even if ANTHROPIC_BASE_URL or ANTHROPIC_AUTH_TOKEN would route calls elsewhere (never for confirmatory data)")
    ap.add_argument("--allow_version_mismatch", action="store_true",
                    help="run even if the installed request libraries differ from the pinned versions (never for confirmatory data)")
    ap.add_argument("--cost_per_call", type=float, default=0.00256, help="standard price per call, for the estimate only")
    ap.add_argument("--budget_usd", type=float, default=DEFAULT_BUDGET_USD,
                    help=f"pause before a block would take recorded spend past this (default ${DEFAULT_BUDGET_USD:.0f}); "
                         "finished blocks are kept: raise it and re-run to continue")
    ap.add_argument("--dry_run", action="store_true", help="show what would run; send nothing")
    ap.add_argument("--yes", action="store_true", help="confirm that real API calls should be made")
    a = ap.parse_args()

    plan, by_block = load_plan(a.plan_dir)
    n_blocks = plan["blocks"]
    chosen = parse_blocks(a.blocks, n_blocks) if a.blocks else list(range(1, n_blocks + 1))
    if a.shard:
        i, n = parse_shard(a.shard)
        chosen = [b for b in chosen if (b - 1) % n == i - 1]

    todo, done_tasks, todo_tasks = [], 0, 0
    for b in chosen:
        st = block_status(a.plan_dir, b, by_block[b])
        if st["complete"]:
            done_tasks += st["n"]
        else:
            todo.append(b)
            todo_tasks += st["n"] - len(st["valid"])
            done_tasks += len(st["valid"])
    print(f"plan: {plan['n_tasks']:,} tasks in {n_blocks} blocks | selected {len(chosen)} blocks: "
          f"{len(chosen) - len(todo)} complete, {len(todo)} to run ({todo_tasks:,} tasks, about "
          f"${todo_tasks * a.cost_per_call * (0.5 if a.mode == 'batch' else 1.0):,.2f} in {a.mode} mode)")
    if a.dry_run:
        print("dry run: nothing was sent.")
        return 0
    if not todo:
        print("✅ nothing to do: every selected block is complete.")
        return 0
    if not a.yes:
        print("❌ this would make real API calls. Re-run with --yes to confirm (or --dry_run to just look).")
        return 2

    import business_decision_agent as BDA
    mismatches = BDA.request_stack_mismatches()
    if mismatches and not a.allow_version_mismatch:
        print("❌ the request libraries differ from the pinned versions (business_decision_agent.PINNED_PACKAGES):\n   "
              + "\n   ".join(mismatches) + "\n   Install the pinned versions (requirements.txt), or pass --allow_version_mismatch "
              "for a non-confirmatory run. Nothing was sent.")
        return 2
    problems = BDA.endpoint_problems()
    if problems and not a.allow_other_endpoint:
        print("❌ the calls would not go straight to Anthropic's API on your own key:\n   " + "\n   ".join(problems)
              + "\n   Fix the environment (or .env), or pass --allow_other_endpoint for a non-confirmatory run. Nothing was sent.")
        return 2
    keep_awake(a.no_caffeinate)
    failed = []
    fallback = a.cost_per_call * (0.5 if a.mode == "batch" else 1.0)
    for b in todo:
        paths = block_paths(a.plan_dir, b)
        # G1: the budget guard, checked only between blocks; a batch already sent always finishes
        sp = spend_so_far(a.plan_dir, n_blocks)
        per = sp["mean_per_row"] if sp["priced_rows"] >= 100 else fallback
        need = len(by_block[b]) - len(block_status(a.plan_dir, b, by_block[b])["valid"]) if by_block[b] else 0
        estimate = need * per
        if sp["usd"] + estimate > a.budget_usd:
            print(f"\n⏸  PAUSED before block {b}: recorded spend ${sp['usd']:,.2f} + this block's estimate ${estimate:,.2f} "
                  f"would pass the ${a.budget_usd:,.2f} budget. Every finished block is kept. If this is expected, re-run "
                  f"the same command with --budget_usd set higher; if not, investigate before continuing.")
            return 3
        if sha256_file(paths["input"]) != plan["block_input_sha256"][b - 1]:
            print(f"❌ block {b}: the block input file does not match the plan (it was altered); refusing to run it.")
            failed.append(b)
            continue
        started = datetime.now(timezone.utc).isoformat()
        attempts, batches = 0, []
        st = block_status(a.plan_dir, b, by_block[b])
        if a.mode == "batch":
            st, attempts, batches = run_block_batch(a, b, paths, by_block[b], n_blocks)
        while a.mode == "standard" and not st["complete"] and attempts <= a.retries:
            attempts += 1
            cmd = [sys.executable, str(a.agent), "--input", str(paths["input"]), "--output", str(paths["decisions"]),
                   "--resume", "--model", a.model, "--temperature", str(a.temperature)]
            t0 = time.time()
            with open(paths["log"], "a") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            st = block_status(a.plan_dir, b, by_block[b])
            print(f"  block {b:>3}/{n_blocks}: attempt {attempts}, exit {rc}, {len(st['valid'])}/{st['n']} valid "
                  f"({time.time() - t0:,.0f}s)")
        if st["complete"]:
            paths["window"].write_text(json.dumps({"block": b, "mode": a.mode, "started_at": started,
                                                   "finished_at": datetime.now(timezone.utc).isoformat(),
                                                   "attempts": attempts, "batches": batches}, indent=2))
        else:
            failed.append(b)
            print(f"  ❌ block {b} is still incomplete after {attempts} attempt(s): {len(st['missing'])} missing, "
                  f"{len(st['invalid'])} invalid, {len(st['bad_hash'])} on the wrong input. See {paths['log']}.")
    eras = compute_eras(a.plan_dir, n_blocks)
    for g in eras["gaps_over_threshold"]:
        print(f"  ⓘ era break: {g['hours']:.1f} h between block {g['after_block']} and block {g['before_block']} "
              f"(over {eras['gap_hours_threshold']:.0f} h); the analysis reports eras separately (pre-mortem G1)")
    fs = failure_summary(a.plan_dir, by_block, chosen)
    if fs["over_ceiling"]:
        print(f"\n🛑 STOP: {fs['failed']:,} of {fs['tasks']:,} attempted tasks ({fs['rate']:.1%}) are still failed calls after "
              f"retries, over the {fs['ceiling']:.0%} ceiling (pre-mortem G4). Investigate before any analysis; "
              "collect_results.py refuses to write while this holds.")
        return 4
    if failed:
        print(f"\n❌ {len(failed)} block(s) incomplete: {failed}. Re-run the same command to retry them.")
        return 1
    print(f"\n✅ all {len(todo)} selected block(s) complete. Failed calls: {fs['rate']:.2%} of attempted tasks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
