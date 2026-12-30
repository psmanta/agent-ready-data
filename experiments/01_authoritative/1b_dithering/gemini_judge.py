#!/usr/bin/env python3
"""
The second judge: the FROZEN judge prompt on Google's gemini-3.8-flash (D71; Amendment 2, A5; an analysis-stage artifact).
=========================================================================================================================
Standalone: talks to Google's Gemini API directly over HTTPS (Python's standard library only, so no new dependency), on
the owner's own key (`GEMINI_API_KEY`, from the environment or the project's `.env`), at
https://generativelanguage.googleapis.com only. The key is sent in a header and never printed.

What it sends, for every text: the frozen judge's system prompt and user message (`classifier_prompt.build_classifier_messages`,
PROMPT_ID v3), temperature 0, thinking level `low` (D71). Every response is parsed by the frozen `parse_response()`; each
row records the model version Google reports, the thinking level, the temperature and the token counts (prompt, output,
thinking), because Google has re-pointed earlier Flash names to newer models (D71: a difference is disclosed, never corrected).

TWO MODES.

`--pilot`, the PILOT COST CHECK (run 29 December 2026). It sends 30 PILOT texts (seed 777, from `classifier_input_pilot/`;
never confirmatory data) one at a time, paced, retrying when Google is briefly overloaded. It writes
`experiments_output/gemini_pilot/` and prints the measured tokens per text and the projected cost of the real run.

`--confirmatory`, THE REAL RUN (D71: the paid Batch API, once, in a single window, on every judged text). It reads every
`classifier_input/*.jsonl` (the texts the Haiku judge judged, A4), uploads them as JSONL files through Google's File API, and
runs them as Batch API jobs ONE AFTER ANOTHER: Google caps the tokens a Tier 1 project may have queued for one model (3
million for 3.8 Flash, checked 29 December 2026), and the run is about 8 million, so it is split into jobs that each fit
(`--enqueued_limit`; a Tier 2 project can pass 400000000 and run one job). Each job's raw response file is archived
unchanged, then every answer is parsed with the frozen parser. Requests a job fails, or a job that fails or expires, are
resent, up to two more rounds. Resumable: every upload, job name and download is saved before the next step, so an
interrupted run picks up the same jobs and never pays twice (job creation is not idempotent on Google's side; a creation
cut off mid-call is looked up by its unique display name before anything is resent). Output:
`classifier_output_gemini/<condition>.jsonl`, in input order, plus `gemini_run_summary.json`. The labels are sealed until the
analysis freeze: only counts, token totals and model versions are printed.

    python3 gemini_judge.py --pilot --dry_run
    python3 gemini_judge.py --pilot --yes
    python3 gemini_judge.py --confirmatory --dry_run
    python3 gemini_judge.py --confirmatory --yes
"""
import argparse
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from classifier_prompt import PROMPT_ID, build_classifier_messages        # noqa: E402
import classify_detection_llm_judge as J                                   # noqa: E402  (frozen parse_response)

API_HOST = "https://generativelanguage.googleapis.com"
MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.6-flash"           # D71: only if 3.8 Flash is unavailable at run time
THINKING_LEVEL = "low"                         # D71
TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 2048                       # thinking counts toward output on Gemini; a 400 cap could cut answers short
PILOT_N = 30
PILOT_PACE_SECONDS = 13.0                      # free tier: 5 requests a minute
CONFIRMATORY_TEXTS = 10_998                    # the Haiku judge's count (A4): 8 H4 conditions + the clean control
# List prices per million tokens for gemini-3.8-flash (Google's pricing page, checked 29 December 2026; output includes
# thinking). Batch is half of standard. Prices double on 1 January 2027. Estimates only: Google's bill is authoritative.
PRICE_STANDARD = {"input": 1.50, "output": 7.50}              # from 1 January 2027
PRICE_BATCH = {"input": 0.75, "output": 3.75}                 # from 1 January 2027
PRICE_BATCH_2026 = {"input": 0.375, "output": 1.875}          # through 31 December 2026
RETRY_STATUSES = (429, 500, 503)
# Batch mode
TIER1_ENQUEUED_LIMIT = 3_000_000                # Batch enqueued tokens, gemini-3.8-flash, Tier 1 (rate-limits page, 29 Dec 2026)
LIMIT_HEADROOM = 0.8                            # each job is planned to at most 80% of the limit
CHARS_PER_TOKEN = 4.0                           # planning estimate; the pilot measured 4.5 to 4.7 characters per token
BATCH_RETRY_ROUNDS = 2
TERMINAL = ("SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED")
OUT_DIR = "classifier_output_gemini"


def load_key() -> Optional[str]:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env = HERE.parent.parent.parent / ".env"
    if env.exists():
        for line in open(env):
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def request_body(record: Dict[str, Any]) -> Dict[str, Any]:
    m = build_classifier_messages(record["field_label"], record["reasoning_text"])
    return {"systemInstruction": {"parts": [{"text": m["system"]}]},
            "contents": [{"role": "user", "parts": [{"text": m["user"]}]}],
            "generationConfig": {"temperature": TEMPERATURE, "maxOutputTokens": MAX_OUTPUT_TOKENS,
                                 "thinkingConfig": {"thinkingLevel": THINKING_LEVEL}}}


def call(model: str, body: Dict[str, Any], key: str, opener=urllib.request.urlopen, sleep=time.sleep,
         max_attempts: int = 6) -> Dict[str, Any]:
    """POST generateContent; retries with backoff on 429/500/503 (Google busy). Returns the parsed JSON response."""
    url = f"{API_HOST}/v1beta/models/{model}:generateContent"
    data = json.dumps(body).encode()
    for attempt in range(max_attempts):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        try:
            with opener(req, timeout=120) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in RETRY_STATUSES and attempt < max_attempts - 1:
                sleep(min(120, 15 * 2 ** attempt))
                continue
            try:
                msg = json.loads(e.read().decode()).get("error", {}).get("message", "")
            except Exception:
                msg = ""
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except (TimeoutError, socket.timeout, ConnectionError, urllib.error.URLError) as e:
            if attempt < max_attempts - 1:                         # Google slow or unreachable: wait and try again
                sleep(min(120, 15 * 2 ** attempt))
                continue
            raise RuntimeError(f"no response ({type(e).__name__}) after {max_attempts} attempts") from None
    raise RuntimeError("no response after retries")


def response_text(resp: Dict[str, Any]) -> Optional[str]:
    try:
        parts = resp["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought")) or None
    except (KeyError, IndexError, TypeError):
        return None


def row_for(record, resp, model_requested) -> Dict[str, Any]:
    text = response_text(resp)
    u = resp.get("usageMetadata", {}) or {}
    if text is None:
        row = {"id": record["id"], "category": None, "confidence": None, "rationale": None, "error": "no_text",
               "finish_reason": ((resp.get("candidates") or [{}])[0]).get("finishReason")}
    else:
        parsed, err = J.parse_response(text, record["id"], record["reasoning_text"])
        row = ({"id": record["id"], "category": None, "confidence": None, "rationale": None, "error": err, "raw_response": text}
               if err else {"id": record["id"], **parsed, "error": None})
    row.update({"prompt_id": PROMPT_ID, "judge": "second", "model_requested": model_requested,
                "model_version": resp.get("modelVersion"), "thinking_level": THINKING_LEVEL, "temperature": TEMPERATURE,
                "prompt_tokens": u.get("promptTokenCount"), "output_tokens": u.get("candidatesTokenCount"),
                "thinking_tokens": u.get("thoughtsTokenCount")})
    return row


def pilot_records(pilot_dir: Path, n: int) -> List[Dict[str, Any]]:
    files = sorted(pilot_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no pilot input files in {pilot_dir}")
    per = -(-n // len(files))
    out = []
    for f in files:
        rows = [json.loads(l) for l in open(f) if l.strip()]
        out += rows[:per]
    return out[:n]


def projection(rows: List[Dict[str, Any]], n_texts: int = CONFIRMATORY_TEXTS) -> Dict[str, Any]:
    ok = [r for r in rows if r.get("prompt_tokens") is not None]
    if not ok:
        return {"measured": 0}
    pin = sum(r["prompt_tokens"] for r in ok) / len(ok)
    pout = sum((r.get("output_tokens") or 0) + (r.get("thinking_tokens") or 0) for r in ok) / len(ok)
    cost = lambda p: n_texts * (pin * p["input"] + pout * p["output"]) / 1e6
    return {"measured": len(ok), "mean_prompt_tokens": round(pin), "mean_output_tokens_incl_thinking": round(pout),
            "mean_thinking_tokens": round(sum(r.get("thinking_tokens") or 0 for r in ok) / len(ok)),
            "projected_texts": n_texts, "projected_cost_batch_2027": round(cost(PRICE_BATCH), 2),
            "projected_cost_standard_2027": round(cost(PRICE_STANDARD), 2)}


# ---------------------------------------------------------------------------------------------------------------------
# Batch mode (the confirmatory run)
# ---------------------------------------------------------------------------------------------------------------------
def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def http(method: str, url: str, key: Optional[str] = None, data: Optional[bytes] = None,
         headers: Optional[Dict[str, str]] = None, opener=urllib.request.urlopen, sleep=time.sleep,
         retry: bool = True, max_attempts: int = 6):
    """One HTTPS call to Google; returns (body bytes, response headers). Only Google's API host is ever contacted, and the
    key goes in a header. With retry=False (job creation, which is not idempotent) a failure is raised at once."""
    if not url.startswith(API_HOST + "/"):
        raise RuntimeError(f"refusing to contact a host other than {API_HOST}")
    h = dict(headers or {})
    if key:
        h["x-goog-api-key"] = key
    attempts = max_attempts if retry else 1
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=data, method=method, headers=h)
        try:
            with opener(req, timeout=300) as resp:
                return resp.read(), getattr(resp, "headers", {}) or {}
        except urllib.error.HTTPError as e:
            if retry and e.code in RETRY_STATUSES and attempt < attempts - 1:
                sleep(min(120, 15 * 2 ** attempt))
                continue
            try:
                msg = json.loads(e.read().decode()).get("error", {}).get("message", "")
            except Exception:
                msg = ""
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except (TimeoutError, socket.timeout, ConnectionError, urllib.error.URLError) as e:
            if retry and attempt < attempts - 1:
                sleep(min(120, 15 * 2 ** attempt))
                continue
            raise RuntimeError(f"no response ({type(e).__name__})") from None
    raise RuntimeError("no response after retries")


def _header(headers, name: str) -> Optional[str]:
    try:
        v = headers.get(name)
        if v is None and isinstance(headers, dict):
            v = next((x for k, x in headers.items() if k.lower() == name.lower()), None)
        return v
    except AttributeError:
        return None


def find_key(obj, name: str):
    """The first value stored under `name` anywhere in a nested JSON object (Google's operation shape varies by version)."""
    if isinstance(obj, dict):
        if name in obj:
            return obj[name]
        for v in obj.values():
            r = find_key(v, name)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, name)
            if r is not None:
                return r
    return None


def job_state(op: Dict[str, Any]) -> str:
    """'BATCH_STATE_SUCCEEDED' or 'JOB_STATE_SUCCEEDED' -> 'SUCCEEDED'."""
    s = find_key(op.get("metadata", {}), "state") or op.get("state") or ""
    s = str(s).rsplit("_STATE_", 1)[-1] if "_STATE_" in str(s) else str(s)
    if not s and op.get("done"):
        s = "FAILED" if op.get("error") else "SUCCEEDED"
    return s.upper()


def load_confirmatory(input_dir: Path):
    """Every judged text, in file order then line order; key '<condition>|<record id>' (unique across the run)."""
    files = sorted(input_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no judge input files in {input_dir}")
    items = []
    for f in files:
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                items.append((f"{f.stem}|{r['id']}", f.stem, r))
    keys = [k for k, _, _ in items]
    if len(set(keys)) != len(keys):
        raise SystemExit("two judge inputs share a condition and record id; nothing was sent")
    return files, items


def est_tokens(record: Dict[str, Any]) -> int:
    m = build_classifier_messages(record["field_label"], record["reasoning_text"])
    return math.ceil((len(m["system"]) + len(m["user"])) / CHARS_PER_TOKEN)


def plan_jobs(keys: List[str], est: Dict[str, int], budget: int) -> List[List[str]]:
    """Consecutive groups of keys, each with an estimated input of at most `budget` tokens."""
    jobs, cur, tot = [], [], 0
    for k in keys:
        if cur and tot + est[k] > budget:
            jobs.append(cur); cur, tot = [], 0
        cur.append(k); tot += est[k]
    if cur:
        jobs.append(cur)
    return jobs


def upload_jsonl(path: Path, display_name: str, key: str, opener, sleep) -> str:
    """Google's resumable File API upload (start, then upload-and-finalize). Returns the file's name ('files/...')."""
    data = path.read_bytes()
    _, hdrs = http("POST", f"{API_HOST}/upload/v1beta/files", key=key,
                   data=json.dumps({"file": {"display_name": display_name}}).encode(),
                   headers={"X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                            "X-Goog-Upload-Header-Content-Length": str(len(data)),
                            "X-Goog-Upload-Header-Content-Type": "application/jsonl", "Content-Type": "application/json"},
                   opener=opener, sleep=sleep)
    url = _header(hdrs, "x-goog-upload-url")
    if not url:
        raise RuntimeError("Google did not return an upload URL")
    body, _ = http("POST", url, data=data, headers={"Content-Length": str(len(data)), "X-Goog-Upload-Offset": "0",
                                                     "X-Goog-Upload-Command": "upload, finalize"}, opener=opener, sleep=sleep)
    name = find_key(json.loads(body.decode()), "name")
    if not (isinstance(name, str) and name.startswith("files/")):
        raise RuntimeError("the upload did not return a file name")
    return name


def find_batch_by_display_name(display_name: str, key: str, opener, sleep) -> Optional[str]:
    token, pages = "", 0
    while pages < 20:
        q = "?pageSize=100" + (f"&pageToken={urllib.parse.quote(token)}" if token else "")
        body, _ = http("GET", f"{API_HOST}/v1beta/batches{q}", key=key, opener=opener, sleep=sleep)
        listing = json.loads(body.decode())
        for op in listing.get("operations", listing.get("batches", [])) or []:
            if find_key(op, "displayName") == display_name or find_key(op, "display_name") == display_name:
                return op.get("name")
        token = listing.get("nextPageToken") or ""
        pages += 1
        if not token:
            return None
    return None


def parse_raw(raw_lines: List[str], job_keys: List[str], records: Dict[str, Dict[str, Any]], model: str,
              batch_name: str, job_idx: int) -> Dict[str, Dict[str, Any]]:
    """One row per answered key. Lines carry their request's key; if Google ever omits the keys, the documented order
    (responses in input order) is used, and only when the line count matches exactly."""
    objs = [json.loads(l) for l in raw_lines if l.strip()]
    keyed = all(isinstance(o, dict) and "key" in o for o in objs)
    if not keyed and len(objs) != len(job_keys):
        raise RuntimeError(f"job {job_idx}: {len(objs)} response lines for {len(job_keys)} requests and no keys to match them")
    out = {}
    for i, o in enumerate(objs):
        k = o["key"] if keyed else job_keys[i]
        if k not in records:
            continue
        resp = o.get("response") if "response" in o else (o if "candidates" in o else None)
        err = o.get("error") or o.get("status")
        if resp is not None and not err:
            row = row_for(records[k], resp, model)
        else:
            msg = (err or {}).get("message", "no response") if isinstance(err, dict) else str(err or "no response")
            row = {"id": records[k]["id"], "category": None, "confidence": None, "rationale": None,
                   "error": f"api_failure: {msg}", "prompt_id": PROMPT_ID, "judge": "second", "model_requested": model}
        row.update({"api_mode": "batch", "batch_name": batch_name, "job": job_idx, "matched_by": "key" if keyed else "order"})
        out[k] = row
    return out


def keep_awake(disabled: bool):
    """macOS: keep the machine from idle-sleeping while this process lives (as run_collection.py does)."""
    if disabled or platform.system() != "Darwin" or not shutil.which("caffeinate"):
        return None
    try:
        return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    except Exception:
        print("  (could not start caffeinate; keep the machine awake yourself)")
        return None


def run_confirmatory(a, opener, sleep) -> int:
    in_dir, out_dir = a.input_dir.resolve(), a.output_dir.resolve()
    if "pilot" in in_dir.name:
        raise SystemExit("the confirmatory run reads the confirmatory judge inputs, not pilot data")
    if out_dir.name == "classifier_output":
        raise SystemExit("the second judge never writes into classifier_output/ (the Haiku judge's labels)")
    files, items = load_confirmatory(in_dir)
    records = {k: r for k, _, r in items}
    stems = [f.stem for f in files]
    todo_files = [s for s in stems if not (out_dir / f"{s}.jsonl").exists()]
    est = {k: est_tokens(r) for k, _, r in items}
    budget = int(a.enqueued_limit * LIMIT_HEADROOM)
    plan = plan_jobs([k for k, _, _ in items], est, budget)
    tot_est = sum(est.values())
    print(f"second judge, confirmatory: {len(items):,} texts in {len(files)} files on {a.model}, thinking {THINKING_LEVEL}, "
          f"temperature {TEMPERATURE}, prompt {PROMPT_ID}")
    if len(items) != CONFIRMATORY_TEXTS:
        print(f"  ⚠️  the Haiku judge judged {CONFIRMATORY_TEXTS:,} texts; this input has {len(items):,}")
    print(f"  estimated input about {tot_est / 1e6:.1f} million tokens; queue limit {a.enqueued_limit:,} -> "
          f"{len(plan)} job(s) run one after another ({', '.join(f'{len(j):,}' for j in plan)} texts)")
    pin, pout = 740, 140                                                        # the pilot's measured means
    cost = lambda p: len(items) * (pin * p["input"] + pout * p["output"]) / 1e6
    print(f"  expected cost at batch price: about ${cost(PRICE_BATCH_2026):.2f} if processed by 31 December 2026, "
          f"${cost(PRICE_BATCH):.2f} from 1 January 2027")
    if not todo_files:
        print("nothing to do: every output file already exists.")
        return 0
    if a.dry_run:
        print("dry run: nothing was sent.")
        return 0
    if not a.yes:
        print("❌ this would call Google's Batch API (paid). Re-run with --yes (or --dry_run to just look).")
        return 2
    key = load_key()
    if not key:
        print("❌ GEMINI_API_KEY is not set (environment or the project's .env). Nothing was sent.")
        return 2

    state_dir, raw_dir = out_dir / "_state", out_dir / "_raw"
    state_dir.mkdir(parents=True, exist_ok=True); raw_dir.mkdir(exist_ok=True)
    state_p = state_dir / "gemini_batches.json"
    if state_p.exists():
        state = json.load(open(state_p))
        if state.get("model") != a.model or state.get("prompt_id") != PROMPT_ID:
            raise SystemExit(f"{state_p.name} belongs to a run on {state.get('model')} / {state.get('prompt_id')}; nothing was sent")
        print(f"  resuming: {sum(1 for j in state['jobs'] if j.get('collected'))} of {len(state['jobs'])} job(s) already collected")
    else:
        state = {"model": a.model, "prompt_id": PROMPT_ID, "thinking_level": THINKING_LEVEL, "temperature": TEMPERATURE,
                 "max_output_tokens": MAX_OUTPUT_TOKENS, "enqueued_limit": a.enqueued_limit, "started": utcnow(),
                 "nonce": f"{int(time.time())}", "jobs": [{"job": i, "round": 0, "keys": ks} for i, ks in enumerate(plan)]}
    save = lambda: (state_p.with_suffix(".tmp").write_text(json.dumps(state)), state_p.with_suffix(".tmp").replace(state_p))
    save()
    keep_awake(a.no_caffeinate)

    def results_so_far() -> Dict[str, Dict[str, Any]]:
        res: Dict[str, Dict[str, Any]] = {}
        for j in state["jobs"]:
            if j.get("raw_file"):
                lines = open(raw_dir / j["raw_file"]).read().splitlines()
                for k, row in parse_raw(lines, j["keys"], records, a.model, j["batch_name"], j["job"]).items():
                    if k not in res or str(res[k].get("error", "")).startswith("api_failure"):
                        res[k] = row
        return res

    while True:
        job = next((j for j in state["jobs"] if not j.get("collected")), None)
        if job is None:
            res = results_so_far()
            need = [k for k, _, _ in items if k not in res or str(res[k].get("error", "")).startswith("api_failure")]
            rnd = max(j["round"] for j in state["jobs"])
            if not need or rnd >= BATCH_RETRY_ROUNDS:
                break
            base = len(state["jobs"])
            for i, ks in enumerate(plan_jobs(need, est, budget)):
                state["jobs"].append({"job": base + i, "round": rnd + 1, "keys": ks})
            save()
            print(f"  resending {len(need):,} unanswered text(s), round {rnd + 1} of {BATCH_RETRY_ROUNDS}")
            continue
        idx = job["job"]
        label = f"job {idx + 1} of {len(state['jobs'])}"
        if not job.get("batch_name"):
            job.setdefault("display_name", f"adc-1b-gemini-{state['nonce']}-job{idx}")
            if job.get("submitting"):
                found = find_batch_by_display_name(job["display_name"], key, opener, sleep)
                if not found:
                    raise SystemExit(f"{label}: a job creation started at {job['submitting']} without a saved name, and no "
                                     f"job called {job['display_name']} is listed yet. Wait a few minutes and re-run; if it "
                                     f"still isn't listed, remove the 'submitting' key for job {idx} in {state_p}. Nothing was resent.")
                job["batch_name"] = found; job.pop("submitting"); save()
                print(f"  {label}: found the job created before the interruption ({found})")
            else:
                if not job.get("file_name"):
                    inp = state_dir / f"job{idx}_requests.jsonl"
                    inp.write_text("".join(json.dumps({"key": k, "request": request_body(records[k])}) + "\n" for k in job["keys"]))
                    job["file_name"] = upload_jsonl(inp, job["display_name"], key, opener, sleep); save()
                job["submitting"] = utcnow(); save()
                body = {"batch": {"displayName": job["display_name"], "inputConfig": {"fileName": job["file_name"]}}}
                try:
                    rb, _ = http("POST", f"{API_HOST}/v1beta/models/{a.model}:batchGenerateContent", key=key,
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
                                 opener=opener, sleep=sleep, retry=False)
                except RuntimeError as e:
                    if str(e).startswith("HTTP 4"):                       # refused outright: no job exists
                        job.pop("submitting"); save()
                        raise SystemExit(f"{label}: Google refused the job ({e}). Nothing was created; fix and re-run.")
                    raise SystemExit(f"{label}: job creation got no clear reply ({e}). Re-run: the job is looked up by "
                                     "its name before anything is resent.")
                op = json.loads(rb.decode())
                name = op.get("name") or find_key(op, "name")
                if not (isinstance(name, str) and name.startswith("batches/")):
                    raise SystemExit(f"{label}: Google's reply did not include a job name; check AI Studio's batch list")
                job["batch_name"] = name; job.pop("submitting"); job["submitted"] = utcnow(); save()
                print(f"  {label}: submitted {name} ({len(job['keys']):,} texts) at {job['submitted']}")
        last = None
        while True:
            try:
                rb, _ = http("GET", f"{API_HOST}/v1beta/{job['batch_name']}", key=key, opener=opener, sleep=sleep)
                op = json.loads(rb.decode())
                st = job_state(op)
            except RuntimeError as e:
                st, op = f"(status check failed: {e}; trying again)", {}
            if st != last:
                print(f"    {label}: {st} at {utcnow()}"); last = st
            if st in TERMINAL:
                break
            sleep(a.poll_seconds)
        job["state"], job["ended"] = st, utcnow()
        if st == "SUCCEEDED":
            rf = find_key(op, "responsesFile")
            if not rf:
                raise SystemExit(f"{label}: the job succeeded but no responses file is listed; nothing was lost, re-run later")
            data, _ = http("GET", f"{API_HOST}/download/v1beta/{rf}:download?alt=media", key=key, opener=opener, sleep=sleep)
            job["raw_file"] = f"job{idx}_responses.jsonl"
            (raw_dir / job["raw_file"]).write_bytes(data)               # archived unchanged (D71)
            job["responses_file"] = rf
            job["batch_stats"] = find_key(op, "batchStats")
        job["collected"] = True
        save()

    res = results_so_far()
    for s in todo_files:
        rows = []
        for k, stem, r in items:
            if stem == s:
                rows.append(res.get(k) or {"id": r["id"], "category": None, "confidence": None, "rationale": None,
                                           "error": "api_failure: never answered", "prompt_id": PROMPT_ID,
                                           "judge": "second", "model_requested": a.model})
        tmp = out_dir / f"{s}.jsonl.tmp"
        tmp.write_text("".join(json.dumps(x) + "\n" for x in rows))
        tmp.replace(out_dir / f"{s}.jsonl")                              # each output file appears whole, or not at all
    allrows = [res.get(k) for k, _, _ in items]
    got = [x for x in allrows if x]
    versions: Dict[str, int] = {}
    for x in got:
        if x.get("model_version"):
            versions[x["model_version"]] = versions.get(x["model_version"], 0) + 1
    tin = sum(x.get("prompt_tokens") or 0 for x in got)
    tout = sum((x.get("output_tokens") or 0) + (x.get("thinking_tokens") or 0) for x in got)
    summary = {"model_requested": a.model, "model_versions_reported": versions, "prompt_id": PROMPT_ID,
               "thinking_level": THINKING_LEVEL, "temperature": TEMPERATURE, "max_output_tokens": MAX_OUTPUT_TOKENS,
               "texts": len(items), "api_failures": sum(1 for x in allrows if not x or str(x.get("error", "")).startswith("api_failure")),
               "parse_failures": sum(1 for x in got if x.get("error") and not str(x["error"]).startswith("api_failure")),
               "input_tokens": tin, "output_tokens_incl_thinking": tout,
               "cost_estimate_batch_2026_prices": round((tin * PRICE_BATCH_2026["input"] + tout * PRICE_BATCH_2026["output"]) / 1e6, 2),
               "cost_estimate_batch_2027_prices": round((tin * PRICE_BATCH["input"] + tout * PRICE_BATCH["output"]) / 1e6, 2),
               "started": state["started"], "finished": utcnow(),
               "jobs": [{k: j.get(k) for k in ("job", "round", "batch_name", "state", "submitted", "ended", "batch_stats")}
                        | {"texts": len(j["keys"])} for j in state["jobs"]]}
    (out_dir / "gemini_run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\ndone: {len(items):,} texts, {summary['api_failures']} API failures, {summary['parse_failures']} parse failures")
    print(f"model version(s) Google reported: {', '.join(f'{v} ({c:,})' for v, c in sorted(versions.items())) or 'none'}")
    if any(v != a.model for v in versions):
        print(f"  ⚠️  a reported version differs from {a.model}: under D71 the run is labelled with the model actually "
              "served, and the difference is disclosed, not corrected")
    print(f"tokens: {tin:,} in, {tout:,} out (incl. thinking); estimated ${summary['cost_estimate_batch_2026_prices']:.2f} at "
          f"2026 batch prices, ${summary['cost_estimate_batch_2027_prices']:.2f} at 2027 (Google's bill is authoritative)")
    print(f"saved: {out_dir.name}/ (labels sealed until the analysis freeze; none is printed)")
    return 0


def main(argv=None, opener=urllib.request.urlopen, sleep=time.sleep) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="the pilot cost check (30 pilot texts, one at a time)")
    ap.add_argument("--confirmatory", action="store_true", help="the real run: every judged text, through the Batch API")
    ap.add_argument("--pilot_dir", type=Path, default=HERE / "classifier_input_pilot")
    ap.add_argument("--out", type=Path, default=HERE / "experiments_output" / "gemini_pilot")
    ap.add_argument("--input_dir", type=Path, default=HERE / "classifier_input")
    ap.add_argument("--output_dir", type=Path, default=HERE / OUT_DIR)
    ap.add_argument("--enqueued_limit", type=int, default=TIER1_ENQUEUED_LIMIT,
                    help="the project's Batch enqueued-token limit for the model (Tier 1: 3,000,000; Tier 2: 400,000,000)")
    ap.add_argument("--poll_seconds", type=float, default=60.0)
    ap.add_argument("--no_caffeinate", action="store_true")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n", type=int, default=PILOT_N)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)
    if a.pilot == a.confirmatory:
        print("choose one mode: --pilot (the cost check) or --confirmatory (the real run).")
        return 2
    if a.model not in (MODEL, FALLBACK_MODEL):
        raise SystemExit(f"the second judge is {MODEL} (fallback {FALLBACK_MODEL}) under D71")
    if a.confirmatory:
        return run_confirmatory(a, opener, sleep)
    recs = pilot_records(a.pilot_dir, a.n)
    print(f"pilot cost check: {len(recs)} pilot texts (seed 777, never confirmatory) on {a.model}, thinking {THINKING_LEVEL}, "
          f"temperature {TEMPERATURE}, prompt {PROMPT_ID}; one every {PILOT_PACE_SECONDS:.0f} s (about {len(recs) * PILOT_PACE_SECONDS / 60:.0f} min)")
    if a.dry_run:
        print("dry run: nothing was sent.")
        return 0
    if not a.yes:
        print("❌ this would call Google's API. Re-run with --yes (or --dry_run to just look).")
        return 2
    key = load_key()
    if not key:
        print("❌ GEMINI_API_KEY is not set (environment or the project's .env). Nothing was sent.")
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    res_path = a.out / "pilot_results.jsonl"
    rows = [json.loads(l) for l in open(res_path) if l.strip()] if res_path.exists() else []
    done = {x["id"] for x in rows if x.get("error") is None or not str(x.get("error", "")).startswith("api_failure")}
    rows = [x for x in rows if x["id"] in done]
    if done:
        print(f"  resuming: {len(done)} pilot text(s) already done")
    sent = 0
    for i, r in enumerate(recs, 1):
        if r["id"] in done:
            continue
        if sent:
            sleep(PILOT_PACE_SECONDS)
        sent += 1
        try:
            resp = call(a.model, request_body(r), key, opener=opener, sleep=sleep)
            row = row_for(r, resp, a.model)
        except RuntimeError as e:
            row = {"id": r["id"], "category": None, "error": f"api_failure: {e}", "prompt_id": PROMPT_ID, "model_requested": a.model}
        rows.append(row)
        res_path.write_text("".join(json.dumps(x) + "\n" for x in rows))      # saved after every text, so a stop loses nothing
        print(f"  {i:>2}/{len(recs)}: {'ok' if row.get('error') is None else row['error'][:60]}"
              f"{'' if row.get('prompt_tokens') is None else ' | tokens in ' + str(row['prompt_tokens']) + ', out ' + str((row.get('output_tokens') or 0) + (row.get('thinking_tokens') or 0))}")
    p = projection(rows)
    versions = sorted({str(x.get("model_version")) for x in rows if x.get("model_version")})
    summary = {"model_requested": a.model, "model_versions_reported": versions, "rows": len(rows),
               "errors": sum(1 for x in rows if x.get("error")), **p}
    (a.out / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nmodel version(s) Google reported: {', '.join(versions) or 'none'}")
    print(f"errors: {summary['errors']} of {len(rows)}")
    if p.get("measured"):
        print(f"per text: about {p['mean_prompt_tokens']} input tokens and {p['mean_output_tokens_incl_thinking']} output tokens "
              f"(of which {p['mean_thinking_tokens']} thinking)")
        print(f"projected for {p['projected_texts']:,} texts at 2027 prices: about ${p['projected_cost_batch_2027']:.2f} in batch "
              f"(if batch is half price), ${p['projected_cost_standard_2027']:.2f} standard")
    print(f"saved: {a.out / 'pilot_summary.json'} (no label is printed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
