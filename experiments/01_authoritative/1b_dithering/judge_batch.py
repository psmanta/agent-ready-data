#!/usr/bin/env python3
"""
The blind judge through the Message Batches API (D119; Amendment 2, A4; an analysis-stage artifact).
====================================================================================================
Runs the FROZEN judge (`classify_detection_llm_judge.py`, prompt `classifier_prompt.py`, PROMPT_ID v3) on the classifier
input files, one batch per file, instead of one request at a time. Nothing about the judgment changes:

  * the request body is built exactly as the frozen `classify_record()` builds it (same model, max_tokens 400, temperature
    0, system and user messages from `build_classifier_messages()`); a test checks the two are identical;
  * every response is parsed by the frozen `parse_response()`, and each output row has the frozen script's shape
    ({id, category, confidence, figure_referenced, evidence, rationale, evidence_verbatim, error, prompt_id} on success;
    {id, category None, ..., error, raw_response} on a parse failure; error "api_failure" if the request never succeeded),
    plus three fields that record how it was sent (api_mode, batch_id, served_model);
  * the output goes to classifier_output/<condition>.jsonl, in input order, where H4, H5 and the session-2 builder read it.

What changes: cost (half price), time (one batch per condition), and resumability (each file's batch ids are saved before
waiting, so an interrupted run resumes the same batch and never pays twice; a finished output file is skipped). Requests a
batch fails or lets expire are resent, up to two more batches. The same guards as the collection apply: pinned request
libraries, the endpoint guard (D115), `--yes`, and keeping the Mac awake. Disclosed (D119): the judge was developed on the
pilot one request at a time; every confirmatory judgment is sent in batch mode, so the confirmatory labels are internally
consistent, and any difference between modes is a stated limit, not something this study tests.

    python3 judge_batch.py --dry_run
    python3 judge_batch.py --yes                        # every classifier_input/*.jsonl without a finished output
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import classify_detection_llm_judge as J      # noqa: E402  (frozen: classify_record, parse_response)
from classifier_prompt import PROMPT_ID, build_classifier_messages   # noqa: E402

MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 400                               # as in the frozen classify_record()
TEMPERATURE = 0.0
RETRIES = 2
EST_COST_PER_RECORD = 0.0011                   # batch price; for the dry-run estimate only


def request_params(record: Dict[str, Any], model: str = MODEL, temperature: float = TEMPERATURE) -> Dict[str, Any]:
    m = build_classifier_messages(record["field_label"], record["reasoning_text"])
    return {"model": model, "max_tokens": MAX_TOKENS, "temperature": temperature, "system": m["system"],
            "messages": [{"role": "user", "content": m["user"]}]}


def _get(o, k, d=None):
    return o.get(k, d) if isinstance(o, dict) else getattr(o, k, d)


def result_row(rec, raw_text, batch_id, served_model) -> Dict[str, Any]:
    if raw_text is None:
        row = {"id": rec["id"], "category": None, "confidence": None, "rationale": None, "error": "api_failure"}
    else:
        parsed, err = J.parse_response(raw_text, rec["id"], rec["reasoning_text"])
        row = ({"id": rec["id"], "category": None, "confidence": None, "rationale": None, "error": err, "raw_response": raw_text}
               if err else {"id": rec["id"], **parsed, "error": None})
    row["prompt_id"] = PROMPT_ID
    row.update({"api_mode": "batch", "batch_id": batch_id, "served_model": served_model})
    return row


def judge_file(inp: Path, out: Path, state_dir: Path, client, poll: float, log=print) -> Dict[str, Any]:
    if out.exists():
        return {"skipped": True}
    records = [json.loads(l) for l in open(inp) if l.strip()]
    cid_of = {f"J{i:06d}": r for i, r in enumerate(records)}
    state_p = state_dir / f"{inp.stem}.batches.json"
    state = json.load(open(state_p)) if state_p.exists() else {"batches": []}
    if state.get("submitting"):
        raise SystemExit(f"{state_p.name}: a submission started at {state['submitting']} without a saved batch id; check the "
                         "account's batches, then remove the 'submitting' key. Nothing was sent.")
    done: Dict[str, Dict[str, Any]] = {}
    for b in state["batches"]:                                        # results already collected in an earlier session
        done.update({k: v for k, v in b.get("results", {}).items()})
    cost = sum(b.get("cost_usd", 0.0) for b in state["batches"])
    import batch_runner as BR
    for attempt in range(RETRIES + 1):
        open_b = [b for b in state["batches"] if not b.get("collected")]
        if open_b:
            entry = open_b[0]
        else:
            need = [c for c in cid_of if c not in done or done[c].get("error") == "api_failure"]
            if not need:
                break
            state["submitting"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state_p.write_text(json.dumps(state))
            batch = client.messages.batches.create(requests=[{"custom_id": c, "params": request_params(cid_of[c])} for c in need])
            entry = {"batch_id": _get(batch, "id"), "n": len(need), "collected": False}
            state["batches"].append(entry); state.pop("submitting")
            state_p.write_text(json.dumps(state))
            log(f"    {inp.stem}: submitted {entry['batch_id']} ({len(need)} requests)")
        while _get(client.messages.batches.retrieve(entry["batch_id"]), "processing_status") != "ended":
            time.sleep(poll)
        res, c_in, c_out = {}, 0, 0
        for item in client.messages.batches.results(entry["batch_id"]):
            cid, r = _get(item, "custom_id"), _get(item, "result")
            if _get(r, "type") == "succeeded":
                msg = _get(r, "message")
                usage = _get(msg, "usage")
                c_in += _get(usage, "input_tokens", 0) or 0; c_out += _get(usage, "output_tokens", 0) or 0
                text = _get(_get(msg, "content")[0], "text")
                res[cid] = result_row(cid_of[cid], text, entry["batch_id"], _get(msg, "model"))
            else:
                res[cid] = result_row(cid_of[cid], None, entry["batch_id"], None)
        entry["results"], entry["collected"] = res, True
        entry["cost_usd"] = BR.batch_cost(MODEL, c_in, c_out) or 0.0
        cost += entry["cost_usd"]
        done.update(res)
        state_p.write_text(json.dumps(state))
    rows = [done.get(c) or result_row(cid_of[c], None, None, None) for c in cid_of]
    tmp = out.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(out)                                                  # the output appears whole, or not at all
    counts = {"records": len(rows), "api_failures": sum(r["error"] == "api_failure" for r in rows),
              "parse_failures": sum(r["error"] not in (None, "api_failure") for r in rows), "cost_usd": round(cost, 4)}
    return {"skipped": False, **counts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_dir", type=Path, default=HERE / "classifier_input")
    ap.add_argument("--output_dir", type=Path, default=HERE / "classifier_output")
    ap.add_argument("--only", type=str, default=None, help="comma-separated condition names (default: every input file)")
    ap.add_argument("--poll_seconds", type=float, default=30.0)
    ap.add_argument("--no_caffeinate", action="store_true")
    ap.add_argument("--allow_version_mismatch", action="store_true", help="never for confirmatory data")
    ap.add_argument("--allow_other_endpoint", action="store_true", help="never for confirmatory data")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)
    files = sorted(a.input_dir.glob("*.jsonl"))
    if a.only:
        want = set(a.only.split(","))
        files = [f for f in files if f.stem in want]
    todo = [f for f in files if not (a.output_dir / f.name).exists()]
    n = sum(sum(1 for l in open(f) if l.strip()) for f in todo)
    print(f"judge input files: {len(files)}; to run: {len(todo)} ({n:,} records, about ${n * EST_COST_PER_RECORD:,.2f} at batch price); "
          f"prompt {PROMPT_ID}, {MODEL}, temperature {TEMPERATURE}")
    if not todo:
        print("nothing to do.")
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
    a.output_dir.mkdir(parents=True, exist_ok=True)
    state_dir = a.output_dir / "_batch_state"; state_dir.mkdir(exist_ok=True)
    total = 0.0
    for f in todo:
        r = judge_file(f, a.output_dir / f.name, state_dir, client, a.poll_seconds)
        total += r.get("cost_usd", 0.0)
        print(f"  {f.stem}: {r['records']} judged, {r['api_failures']} API failures, {r['parse_failures']} parse failures, ${r['cost_usd']}")
    print(f"done: ${total:.2f} in total (counts only; no label is printed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
