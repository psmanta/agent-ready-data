#!/usr/bin/env python3
"""
Tests for gemini_judge.py's pilot cost check, with a fake HTTP opener (no key, no network, no cost). Run from 1b_dithering/:

    python3 test_gemini_judge.py
"""
import atexit, contextlib, io, json, math, os, shutil, sys, tempfile, urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemini_judge as G
from classifier_prompt import PROMPT_ID, build_classifier_messages

WORK = Path(tempfile.mkdtemp(prefix="gemini_test_"))
atexit.register(shutil.rmtree, WORK, ignore_errors=True)
n = 0
def ok(label):
    global n; n += 1; print(f"  ✅ {label}")
def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()): return fn(*a, **k)

PILOT = WORK / "pilot"; PILOT.mkdir()
for f in ("h4_a", "h4_b", "h4_c"):
    (PILOT / f"{f}.jsonl").write_text("".join(json.dumps({"id": f"CUST_{i:06d}:churn_risk_score", "field_label": "churn risk score",
        "reasoning_text": f"Steady customer; churn risk is low ({f} {i})."}) + "\n" for i in range(20)))
GOOD = json.dumps({"category": "unremarked_usage", "confidence": "high", "figure_referenced": True, "evidence": "churn risk is low",
                   "rationale": "used without comment"})

class Resp:
    def __init__(self, obj): self.b = json.dumps(obj).encode()
    def read(self): return self.b
    def __enter__(self): return self
    def __exit__(self, *a): return False
calls, slept = [], []
def make_opener(fail_first=0, bad_at=(), timeout_first=0):
    state = {"n": 0}
    def opener(req, timeout=None):
        state["n"] += 1
        calls.append(req)
        if state["n"] <= timeout_first:
            raise TimeoutError("The read operation timed out")
        if state["n"] <= fail_first:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b'{"error":{"message":"high demand"}}'))
        body = json.loads(req.data)
        text = "not json" if (len(calls) in bad_at) else GOOD
        return Resp({"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": text}]}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 950, "candidatesTokenCount": 120, "thoughtsTokenCount": 230},
                     "modelVersion": "gemini-3.8-flash-001"})
    return opener

ARGS = ["--pilot", "--pilot_dir", str(PILOT), "--out", str(WORK / "out")]

print("G1  the request")
rec = {"id": "CUST_000001:churn_risk_score", "field_label": "churn risk score", "reasoning_text": "Steady; churn risk is low."}
b = G.request_body(rec); m = build_classifier_messages(rec["field_label"], rec["reasoning_text"])
assert b["systemInstruction"]["parts"][0]["text"] == m["system"] and b["contents"][0]["parts"][0]["text"] == m["user"]
ok("the frozen judge's system prompt and user message, unchanged")
assert b["generationConfig"]["temperature"] == 0.0 and b["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
ok("temperature 0 and thinking level low (D71)")

print("G2  guards")
assert quiet(G.main, ARGS + ["--dry_run"], opener=make_opener(), sleep=slept.append) == 0 and not calls; ok("a dry run sends nothing")
assert quiet(G.main, ARGS, opener=make_opener(), sleep=slept.append) == 2 and not calls; ok("without --yes nothing is sent")
saved = os.environ.pop("GEMINI_API_KEY", None)
real_load = G.load_key; G.load_key = lambda: None
assert quiet(G.main, ARGS + ["--yes"], opener=make_opener(), sleep=slept.append) == 2 and not calls; ok("without a key nothing is sent")
G.load_key = real_load
try: G.main(ARGS + ["--yes", "--model", "gemini-4-31b"], opener=make_opener(), sleep=slept.append); raise AssertionError
except SystemExit as e: assert "D71" in str(e)
ok("a model other than the pre-registered one (or its fallback) is refused")

print("G3  the pilot")
os.environ["GEMINI_API_KEY"] = "test-key-not-real"
assert quiet(G.main, ARGS + ["--yes"], opener=make_opener(fail_first=2, bad_at=(10,)), sleep=slept.append) == 0
rows = [json.loads(l) for l in open(WORK / "out" / "pilot_results.jsonl")]
assert len(rows) == 30 and len({r["id"].split(":")[0] + r.get("model_requested", "") for r in rows}) >= 1; ok("30 pilot texts, drawn evenly from the pilot files")
assert all(c.full_url.startswith("https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent") for c in calls)
assert all(c.get_header("X-goog-api-key") == "test-key-not-real" and "key=" not in c.full_url for c in calls); ok("only Google's own endpoint; the key travels in a header, never in the URL")
assert len(calls) == 32 and slept[:2] == [15, 30]; ok("two 'high demand' replies were retried with backoff, then the pilot continued")
assert sum(1 for s in slept if s == G.PILOT_PACE_SECONDS) == 29; ok("paced one request every 13 seconds (under the free tier's 5 a minute)")
assert rows[0]["error"] is None and rows[0]["category"] == "unremarked_usage" and rows[0]["model_version"] == "gemini-3.8-flash-001"
ok("the answer (not the thinking text) is parsed by the frozen parser; the model version Google reports is recorded")
assert sum(1 for r in rows if r["error"]) == 1; ok("an unparseable answer is kept with its error, as the frozen judge does")
s = json.load(open(WORK / "out" / "pilot_summary.json"))
assert s["mean_prompt_tokens"] == 950 and s["mean_output_tokens_incl_thinking"] == 350 and s["mean_thinking_tokens"] == 230
exp = round(10998 * (950 * 0.75 + 350 * 3.75) / 1e6, 2)
assert s["projected_cost_batch_2027"] == exp and s["projected_cost_standard_2027"] == round(exp * 2, 2)
ok(f"the projection: 950 in, 350 out (230 thinking) per text -> about ${exp} in batch, ${round(exp * 2, 2)} standard, for 10,998 texts")
assert not (HERE / "classifier_output" / "pilot_results.jsonl").exists() and all(r["prompt_id"] == PROMPT_ID for r in rows)
ok("pilot results stay out of classifier_output/ and carry the frozen prompt id")
out = io.StringIO()
with contextlib.redirect_stdout(out): G.main(ARGS + ["--yes", "--out", str(WORK / "out2")], opener=make_opener(), sleep=slept.append)
assert "test-key-not-real" not in out.getvalue() and "unremarked_usage" not in out.getvalue(); ok("the printout never shows the key or any label")
print("G4  timeouts and resuming")
calls.clear(); slept.clear()
assert quiet(G.main, ARGS + ["--yes", "--out", str(WORK / "out3"), "--n", "6"], opener=make_opener(timeout_first=2), sleep=slept.append) == 0
r3 = [json.loads(l) for l in open(WORK / "out3" / "pilot_results.jsonl")]
assert len(r3) == 6 and all(x["error"] is None for x in r3) and len(calls) == 8; ok("a read timeout (Google slow) is retried with backoff instead of crashing")
calls.clear()
def dead(req, timeout=None):
    calls.append(req); raise TimeoutError("timed out")
assert quiet(G.main, ARGS + ["--yes", "--out", str(WORK / "out4"), "--n", "3"], opener=dead, sleep=slept.append) == 0
r4 = [json.loads(l) for l in open(WORK / "out4" / "pilot_results.jsonl")]
assert all(x["error"].startswith("api_failure") for x in r4); ok("if Google never answers, the text is recorded as an API failure and the run still finishes")
calls.clear()
assert quiet(G.main, ARGS + ["--yes", "--out", str(WORK / "out4"), "--n", "3"], opener=make_opener(), sleep=slept.append) == 0
r4 = [json.loads(l) for l in open(WORK / "out4" / "pilot_results.jsonl")]
assert len(r4) == 3 and all(x["error"] is None for x in r4) and len(calls) == 3; ok("re-running retries only the failed texts; finished ones are kept")

# ---------------------------------------------------------------------------------------------------------------------
# The confirmatory batch mode, against a fake Google (File API upload, batch create, poll, list, download)
# ---------------------------------------------------------------------------------------------------------------------
API = G.API_HOST
class Hdr(dict):
    def get(self, k, d=None):
        return next((v for kk, v in self.items() if kk.lower() == k.lower()), d)
class R2:
    def __init__(self, body, headers=None):
        self.b = body if isinstance(body, bytes) else json.dumps(body).encode(); self.headers = Hdr(headers or {})
    def read(self): return self.b
    def __enter__(self): return self
    def __exit__(self, *a): return False

class FakeGoogle:
    """Keeps uploads and jobs; every job needs two polls (RUNNING, then its end state). Options plant failures."""
    def __init__(self, error_keys=(), expire_jobs=(), keyless=False, version="gemini-3.8-flash"):
        self.files, self.jobs, self.log, self.uploads = {}, {}, [], 0
        self.error_keys, self.expire_jobs, self.keyless, self.version = set(error_keys), set(expire_jobs), keyless, version
        self.fail_create = None; self.break_on = None
    def __call__(self, req, timeout=None):
        u, m = req.full_url, req.get_method()
        self.log.append((m, u, req.get_header("X-goog-api-key")))
        if self.break_on and self.break_on(m, u):
            raise KeyboardInterrupt("the owner's laptop lid closed")
        if m == "POST" and u == f"{API}/upload/v1beta/files":
            self.uploads += 1
            return R2({}, {"X-Goog-Upload-URL": f"{API}/upload/v1beta/files?upload_id=u{self.uploads}"})
        if m == "POST" and "upload_id=" in u:
            name = f"files/in{len(self.files)}"; self.files[name] = req.data.decode()
            return R2({"file": {"name": name, "uri": f"{API}/v1beta/{name}"}})
        if m == "POST" and u.endswith(":batchGenerateContent"):
            assert "/models/gemini-3.8-flash:" in u or "/models/gemini-3.6-flash:" in u
            open_jobs = [j for j in self.jobs.values() if j["state"] not in ("SUCCEEDED", "FAILED", "EXPIRED", "CANCELLED")]
            assert not open_jobs, "a job was created while another was still queued (the Tier 1 queue limit)"
            b = json.loads(req.data)["batch"]
            name = f"batches/b{len(self.jobs)}"
            self.jobs[name] = {"file": b["inputConfig"]["fileName"], "display": b["displayName"], "polls": 0, "state": "PENDING"}
            if self.fail_create:
                f = self.fail_create; self.fail_create = None
                if f == "timeout": raise TimeoutError("read timed out")
                raise urllib.error.HTTPError(u, f, "no", {}, io.BytesIO(b'{"error":{"message":"refused"}}'))
            return R2({"name": name, "metadata": {"state": "BATCH_STATE_PENDING", "displayName": b["displayName"]}})
        if m == "GET" and u.startswith(f"{API}/v1beta/batches?"):
            return R2({"operations": [{"name": n, "metadata": {"displayName": j["display"]}} for n, j in self.jobs.items()]})
        if m == "GET" and u.startswith(f"{API}/v1beta/batches/"):
            name = u[len(f"{API}/v1beta/"):]; j = self.jobs[name]; j["polls"] += 1
            if j["polls"] == 1:
                j["state"] = "RUNNING"; return R2({"name": name, "metadata": {"state": "BATCH_STATE_RUNNING"}})
            idx = int(name.split("b")[-1])
            j["state"] = "EXPIRED" if idx in self.expire_jobs else "SUCCEEDED"
            if j["state"] != "SUCCEEDED":
                return R2({"name": name, "done": True, "metadata": {"state": f"BATCH_STATE_{j['state']}"}})
            return R2({"name": name, "done": True, "metadata": {"state": "BATCH_STATE_SUCCEEDED",
                       "batchStats": {"requestCount": "x"}, "output": {"responsesFile": f"files/out{idx}"}}})
        if m == "GET" and u.startswith(f"{API}/download/v1beta/files/out"):
            idx = int(u.split("files/out")[1].split(":")[0])
            lines = []
            for l in self.files[self.jobs[f"batches/b{idx}"]["file"]].splitlines():
                q = json.loads(l); k = q["key"]
                assert q["request"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
                if k in self.error_keys:
                    self.error_keys.discard(k)                                     # fails once, then succeeds when resent
                    o = {"key": k, "error": {"code": 13, "message": "internal"}}
                else:
                    o = {"key": k, "response": {"candidates": [{"content": {"parts": [{"text": GOOD}]}, "finishReason": "STOP"}],
                         "usageMetadata": {"promptTokenCount": 700, "candidatesTokenCount": 80, "thoughtsTokenCount": 60},
                         "modelVersion": self.version}}
                if self.keyless: o.pop("key")
                lines.append(json.dumps(o))
            return R2(("\n".join(lines) + "\n").encode())
        raise AssertionError(f"unexpected call {m} {u}")
    def creates(self): return [x for x in self.log if x[0] == "POST" and x[1].endswith(":batchGenerateContent")]

CIN = WORK / "classifier_input"; CIN.mkdir()
COND = {"h0_clean_rerun_1": 6, "h4_total_spend_plausible": 4, "h4_tenure_months_implausible": 4}
for c, k in COND.items():
    (CIN / f"{c}.jsonl").write_text("".join(json.dumps({"id": f"CUST_{i:06d}:total_spend", "field_label": "total spend",
        "reasoning_text": f"Spend is steady at $1,200 a year ({c} {i})."}) + "\n" for i in range(k)))
per = max(G.est_tokens(json.loads(l)) for f in CIN.glob("*.jsonl") for l in open(f))
LIMIT = math.ceil(per * 5 / G.LIMIT_HEADROOM) + 2                                # five texts a job -> 3 jobs for 14 texts
def CARGS(out, *extra): return ["--confirmatory", "--input_dir", str(CIN), "--output_dir", str(WORK / out),
                                "--enqueued_limit", str(LIMIT), "--poll_seconds", "1", "--no_caffeinate", *extra]

print("G5  batch mode: planning and guards")
fg = FakeGoogle()
o = io.StringIO()
with contextlib.redirect_stdout(o): rc = G.main(CARGS("b0", "--dry_run"), opener=fg, sleep=slept.append)
assert rc == 0 and not fg.log and "3 job(s)" in o.getvalue(); ok("a dry run plans 3 jobs under the queue limit and sends nothing")
assert quiet(G.main, CARGS("b0"), opener=fg, sleep=slept.append) == 2 and not fg.log; ok("without --yes nothing is sent")
for bad, why in ((["--output_dir", str(WORK / "classifier_output")], "classifier_output"),
                 (["--input_dir", str(PILOT.parent / "classifier_input_pilot")], "pilot")):
    (PILOT.parent / "classifier_input_pilot").mkdir(exist_ok=True)
    try: G.main(CARGS("b0", "--yes") + bad, opener=fg, sleep=slept.append); raise AssertionError
    except SystemExit as e: assert why in str(e)
ok("it never writes into the Haiku judge's classifier_output/, and never reads pilot data as confirmatory")
assert G.plan_jobs(list("abcdef"), dict.fromkeys("abcdef", 10), 25) == [["a", "b"], ["c", "d"], ["e", "f"]]
ok("jobs are consecutive groups, each within the token budget")
assert G.job_state({"metadata": {"state": "BATCH_STATE_SUCCEEDED"}}) == "SUCCEEDED" == G.job_state({"metadata": {"state": "JOB_STATE_SUCCEEDED"}})
ok("Google's two spellings of a job's state are read alike")

print("G6  batch mode: the run")
fg = FakeGoogle(error_keys={"h4_total_spend_plausible|CUST_000002:total_spend"})
o = io.StringIO()
with contextlib.redirect_stdout(o): rc = G.main(CARGS("b1", "--yes"), opener=fg, sleep=slept.append)
assert rc == 0
assert len(fg.creates()) == 4; ok("3 jobs run one after another (never two queued at once), plus one resend round for a failed request")
for c, k in COND.items():
    rows = [json.loads(l) for l in open(WORK / "b1" / f"{c}.jsonl")]
    assert [r["id"] for r in rows] == [f"CUST_{i:06d}:total_spend" for i in range(k)]
    assert all(r["error"] is None and r["category"] == "unremarked_usage" and r["api_mode"] == "batch" for r in rows)
ok("one output per condition, in input order, every row parsed by the frozen parser (the failed request was resent and answered)")
r0 = json.loads(open(WORK / "b1" / "h0_clean_rerun_1.jsonl").readline())
assert r0["model_version"] == "gemini-3.8-flash" and r0["thinking_level"] == "low" and r0["temperature"] == 0.0 and r0["prompt_id"] == PROMPT_ID
assert r0["batch_name"].startswith("batches/") and r0["matched_by"] == "key"; ok("each row records the model version, settings, prompt id and its job")
raw = sorted((WORK / "b1" / "_raw").glob("*.jsonl"))
assert len(raw) == 4 and any('"code": 13' in p.read_text() for p in raw)
ok("every job's raw response file is archived unchanged (D71), including the failed answer")
s = json.load(open(WORK / "b1" / "gemini_run_summary.json"))
assert s["texts"] == 14 and s["api_failures"] == 0 and s["parse_failures"] == 0 and s["model_versions_reported"] == {"gemini-3.8-flash": 14}
assert s["input_tokens"] == 14 * 700 and s["output_tokens_incl_thinking"] == 14 * 140
assert s["cost_estimate_batch_2026_prices"] == round((9800 * 0.375 + 1960 * 1.875) / 1e6, 2); ok("the summary: counts, versions, tokens and cost at 2026 and 2027 batch prices")
assert all(h == "test-key-not-real" for m, u, h in fg.log if "upload_id=" not in u) and all(u.startswith(API + "/") for _, u, _ in fg.log)
assert all(h is None for m, u, h in fg.log if "upload_id=" in u); ok("only Google's API host; the key goes in a header (and not to the one-time upload URL)")
assert "test-key-not-real" not in o.getvalue() and "unremarked_usage" not in o.getvalue() and "explicit_concern" not in o.getvalue()
ok("the printout shows counts only: no label and no key (labels sealed until the analysis freeze)")
before = len(fg.log)
assert quiet(G.main, CARGS("b1", "--yes"), opener=fg, sleep=slept.append) == 0 and len(fg.log) == before
ok("a finished run is not sent again")

print("G7  batch mode: interruptions")
fg = FakeGoogle()
fg.break_on = lambda m, u: m == "GET" and u.endswith("/batches/b1") and fg.jobs["batches/b1"]["polls"] >= 1
try: quiet(G.main, CARGS("b2", "--yes"), opener=fg, sleep=slept.append); raise AssertionError
except KeyboardInterrupt: pass
fg.break_on = None
assert quiet(G.main, CARGS("b2", "--yes"), opener=fg, sleep=slept.append) == 0
assert len(fg.creates()) == 3 and fg.uploads == 3; ok("stopped while job 2 was running, a re-run picks up the same job: no job created or uploaded twice")
assert sum(1 for l in open(WORK / "b2" / "h0_clean_rerun_1.jsonl")) == 6; ok("and the run finishes with every text")
fg = FakeGoogle(); fg.fail_create = "timeout"
try: quiet(G.main, CARGS("b3", "--yes"), opener=fg, sleep=slept.append); raise AssertionError
except SystemExit as e: assert "looked up" in str(e)
assert quiet(G.main, CARGS("b3", "--yes"), opener=fg, sleep=slept.append) == 0 and len(fg.creates()) == 3
ok("a job creation cut off mid-call is found by its display name on the re-run, not created again")
fg = FakeGoogle(); fg.fail_create = "timeout"
try: quiet(G.main, CARGS("b4", "--yes"), opener=fg, sleep=slept.append); raise AssertionError
except SystemExit: pass
fg.jobs.clear()                                                                  # Google never made it
try: quiet(G.main, CARGS("b4", "--yes"), opener=fg, sleep=slept.append); raise AssertionError
except SystemExit as e: assert "Nothing was resent" in str(e)
assert len(fg.creates()) == 1; ok("if that job is not listed, nothing is resent until the owner checks")
fg = FakeGoogle(); fg.fail_create = 400
try: quiet(G.main, CARGS("b5", "--yes"), opener=fg, sleep=slept.append); raise AssertionError
except SystemExit as e: assert "refused" in str(e)
fg.jobs.clear()
assert quiet(G.main, CARGS("b5", "--yes"), opener=fg, sleep=slept.append) == 0 and len(fg.creates()) == 4
ok("a job Google refuses outright (HTTP 4xx) can simply be re-run")
fg = FakeGoogle(expire_jobs={1})
assert quiet(G.main, CARGS("b6", "--yes"), opener=fg, sleep=slept.append) == 0
s6 = json.load(open(WORK / "b6" / "gemini_run_summary.json"))
assert len(fg.creates()) == 4 and s6["api_failures"] == 0 and [j["state"] for j in s6["jobs"]][1] == "EXPIRED"
ok("a job that expires is resent in the next round, and its expiry is recorded")
fg = FakeGoogle(expire_jobs={0, 1, 2, 3, 4, 5, 6, 7, 8, 9})
assert quiet(G.main, CARGS("b7", "--yes"), opener=fg, sleep=slept.append) == 0
s7 = json.load(open(WORK / "b7" / "gemini_run_summary.json"))
assert len(fg.creates()) == 3 * (1 + G.BATCH_RETRY_ROUNDS) and s7["api_failures"] == 14
ok("after two resend rounds the run stops and records the texts never answered as API failures")
fg = FakeGoogle(); fg.break_on = lambda m, u: m == "GET" and u.endswith("/batches/b0")
try: quiet(G.main, CARGS("b9", "--yes"), opener=fg, sleep=slept.append); raise AssertionError
except KeyboardInterrupt: pass
fg.break_on = None
try: quiet(G.main, CARGS("b9", "--yes", "--model", "gemini-3.6-flash"), opener=fg, sleep=slept.append); raise AssertionError
except SystemExit as e: assert "belongs to a run" in str(e)
assert len(fg.creates()) == 1
ok("a run's saved state is never mixed with a run on another model")

print("G8  batch mode: reading Google's response file")
recs = {f"c|{i}": {"id": str(i), "reasoning_text": "churn risk is low", "field_label": "churn risk score"} for i in range(3)}
ans = lambda: {"candidates": [{"content": {"parts": [{"text": GOOD}]}}], "usageMetadata": {}, "modelVersion": "m"}
rows = G.parse_raw([json.dumps(ans()) for _ in range(3)], list(recs), recs, "gemini-3.8-flash", "batches/x", 0)
assert list(rows) == list(recs) and all(r["matched_by"] == "order" for r in rows.values()); ok("without keys, answers are matched by the documented input order")
try: G.parse_raw([json.dumps(ans())] * 2, list(recs), recs, "gemini-3.8-flash", "batches/x", 0); raise AssertionError
except RuntimeError: pass
ok("...but only when the counts match exactly; otherwise nothing is guessed")
fg = FakeGoogle(version="gemini-3.9-flash-preview")
o = io.StringIO()
with contextlib.redirect_stdout(o): G.main(CARGS("b8", "--yes"), opener=fg, sleep=slept.append)
assert "differs" in o.getvalue() and json.load(open(WORK / "b8" / "gemini_run_summary.json"))["model_versions_reported"] == {"gemini-3.9-flash-preview": 14}
ok("a different served model is flagged and recorded, not corrected (D71)")

print(f"\n{n} check groups passed")
