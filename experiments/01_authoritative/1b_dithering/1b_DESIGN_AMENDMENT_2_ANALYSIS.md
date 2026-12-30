# 1b Design Amendment 2: the Analysis Stage

**Status.** Started 26 December 2026, after the confirmatory collection finished and before any dithered result has been
examined. `1b_DESIGN_AMENDMENT_1.md` is frozen with the collection stage (`freeze_manifest_collection.json`, commit
6acbf69, Revision 3.1) and is never edited again: editing it would break the freeze it belongs to. Everything decided or
built after the collection freeze is recorded here instead, dated, in order. This document is itself frozen with the
analysis stage, before any dithered result is examined.

**What belongs here.** (1) The record of the collection as it actually ran. (2) Each analysis-stage tool built after the
collection freeze: what it is, which sentence of Amendment 1 it implements, and how it is tested. (3) Any decision made
after the collection freeze, with its reason. Nothing here changes a pre-registered test, threshold or decision rule; a
change of that kind would be a new revision, labelled as such, with the original result always reported beside it.

---

## 1. The collection as it ran

| Item | Record |
|---|---|
| Generation | 24 December 2026, one invocation: `generate_dithered_data.py --n 1000 --seed 20261016`; 55 conditions and the clean re-run control, all passing the validity check; `generation_manifest.json` records the run (seed explicit) and hashes 118 files |
| Pilot disjointness | `check_pilot_disjoint.py`, the same day: 12 of 12 checks passed (seed, integrity, provenance, no customer shared with the seed-777 or seed-42 pilots) |
| Pilot data | moved aside before generation, not deleted (`experiments_output_pilot/`, `classifier_output_pilot/`; the three pilot judge input files to `classifier_input_pilot/` on 26 December, before the confirmatory judge inputs were written), so the confirmatory run started in an empty folder |
| Plan | `plan_collection.py`, seed 20261015: 61,000 tasks in 48 blocks of 1,270 to 1,272; each customer's five baseline runs nine blocks apart |
| Block 1 | 24 December, 20:16 UTC, run alone as a live check: 1,272 of 1,272 valid |
| Blocks 2 to 6 | 24 December, 20:38 to 20:53 UTC |
| Interruption | before block 7, the API refused the batch: the account's API credit balance was too low (credits had been bought for a Claude plan, not the API). The runner had recorded a submission marker and stopped, as designed. The owner listed the account's batches and confirmed that none was created after block 6, then removed the marker. Nothing was sent twice and nothing was lost |
| Blocks 7 to 48 | 25 December, 08:49 to 10:55 UTC, one sitting |
| Result | 61,000 of 61,000 tasks valid (0 missing, 0 invalid, 0 on the wrong input); no request errored or expired in any batch; failed calls 0.00% (ceiling 2%); 61 strata complete |
| Eras | **two**: blocks 1 to 6 and blocks 7 to 48 (a gap of 11.9 hours between block 6 and block 7). Analysed as pre-registered (entry 16 of Amendment 1): the control's drift per era, and the primary results with era as a factor beside the unadjusted (primary) results. Era 1 is small (about 125 control decisions), so its own drift estimate is wide |
| Cost | $78.59 recorded (batch price), against a planned $78 |
| Endpoint | every call on the owner's own API key, straight to Anthropic's API (the D115 guard passed on every run) |

---

## 2. Analysis-stage tools built after the collection freeze

| # | Artifact | Implements (Amendment 1) | Test | Status |
|---|---|---|---|---|
| A1 | `extract_control_for_classifier.py` | H5, judged scope (D114): the clean control's texts are judged once for each of the three H4 fields | `test_extract_control_for_classifier.py` (7 check groups) | built 25 December |
| A2 | `run_boundary_expansion_batch.py` | H6, boundary expansion, sent through batch mode as Collection Design requires (D117): the frozen loop's subset, rounds, 60-run cap and convergence rule, one batch per run | `test_run_boundary_expansion_batch.py` (11 check groups) | built 26 December |
| A4 | `judge_batch.py` | H5, the blind judge, run with the frozen prompt, parser, model and settings (D119), one batch per condition | `test_judge_batch.py` (14 check groups, including request equality with the frozen `classify_record()`) | built 26 December |
| A5 | `gemini_judge.py` | H5, the second judge (D71): the frozen judge prompt on `gemini-3.8-flash`, temperature 0, thinking `low`, the reported model version recorded per response. `--pilot` is the cost check on 30 seed-777 pilot texts (never confirmatory), one request at a time. `--confirmatory` is the real run (D120): every judged text through the paid Batch API, uploaded as JSONL files and run as jobs one after another, each job's raw response file archived unchanged, every answer parsed by the frozen parser, failed requests or jobs resent up to two more rounds, resumable without paying twice; output `classifier_output_gemini/` (kept out of the public repo until the debrief, like the other label files), labels sealed. Settings not fixed by D71 and chosen here: `maxOutputTokens` 2048 (Gemini counts its thinking as output, so the Haiku judge's 400 could cut answers short) | `test_gemini_judge.py` (42 checks, against a fake Google: queue limit, resume, interrupted creation, expiry, served-model change) | pilot mode built 28 December, run 29 December (below); batch mode built 29 December |
| A3 | `evaluate_confidence_exposure.py` (to build) | D118: the exploratory confidence-exposure look (section 5) | planted-data tests | to build and freeze with the analysis stage |

*Still to build, each promised by Amendment 1:* the block-cluster bootstrap (entry 16); the operating-characteristics
script and the study-wide false-headline rate (the appendix, D59); the data-hash manifest (Data Availability); the cross-model probe's model setting (Cross-Model Probe); and
`freeze_analysis.py`, which writes the analysis-stage freeze from the frozen tool's code plus the artifacts listed here.

---

## 3. Steps after collection, in order (no dithered result is examined until the analysis freeze)

1. **The H1 replication rule** (`h1_baseline_replication.py`), on the clean baseline's citations only, applied first as
   Revision 3.1 (D116) requires. **Applied 26 December 2026:** 5,000 baseline decisions, 0 excluded, 0.0% unmatched
   citations (0 of 40,414 items). Top-5 overlap with 1a: **4 of 5** (1b's top 5: churn risk, days since last purchase,
   NPS, days since last login, lifetime value; 1a's `support_tickets_open` is 1b's #7); bootstrap over customers: median 4,
   95% interval [3, 4], P(overlap <= 2) = 0.0%. **The trigger did not fire:** Question A stands as designed, worded as a
   replication under a changed instrument, and no replication condition is generated. `decision_sha256`
   `14a21856d306925179b8e3fe06cd287528a93e994ecfdc4870549254807a549f` (`h1_replication_manifest.json`). Its sequencing note
   ("dithered-condition decisions already exist") is expected under the randomized blocks (D116) and is disclosed here.
2. **The baseline's stability tiers** (`aggregate_baseline.py`, 26 December 2026): **994 stable (99.4%), 5 lightly
   boundary, 1 deeply boundary, 0 tied**. Two consequences, both handled by rules fixed before the run: H6's boundary
   tier has 6 customers (fewer than 30, so it is pooled, and the customer-level interval will be wide; G3 sets no minimum,
   and the result is worded by the D57 interval rule); and the operating characteristics are recomputed at these sizes
   (the planning figure was 850 stable). With no tied customer, every reference decision is the primary five-run vote.
3. **The boundary expansion** for the 6 boundary customers (A2, D117), at most 330 calls. **Run 26 December 2026:** all 6
   converged within the precision bar (the last two at n = 45, below the 60-run cap); every batch succeeded. No reference
   decision changes (there are no tied customers); the refined data feeds only H6's descriptive extras.
4. **The reference decisions** (`finalize_ground_truth`, 26 December 2026): 1,000 customers, all from the primary five-run
   vote (no tied customer, so no refined exception).
   **H8b's trigger** (`check_and_generate_h8b.py`, 26 December 2026): **H8a's pair 2 did not fire, so H8b is not
   generated** (`h8b_decision.json`). This is the one pre-registered exception to "no dithered result before the analysis
   freeze": it discloses one bit of H8a's outcome (pair 2 was not super-additive under the rule), and nothing else was
   printed or read. The H8b follow-up block is not needed.
5. **The judge** (A4, `judge_batch.py`, 27 December 2026): the eight H4 conditions (7,998 texts; two churn-risk conditions
   have 999 rather than 1,000 because one customer's value could not be altered) and the clean control under the three H4
   fields (3,000 texts, A1): **10,998 judgments, 0 API failures, 1 parse failure** (kept with its error, as the frozen
   script does), prompt v3-be665399de, $6.84 at batch price. Only counts were printed; no label has been read.
   **The second judge's pilot cost check** (A5, `gemini_judge.py --pilot`): two attempts on 28 December on Google's free
   tier failed (timeouts and "model overloaded" refusals), so the pilot ran on the paid tier on **29 December 2026**:
   **30 of 30 pilot texts (seed 777, never confirmatory) answered, 0 errors**, every response reporting model version
   `gemini-3.8-flash` (the fallback was not needed). About 740 input and 140 output tokens per text (56 of them thinking;
   the largest output was 620 tokens, well under the 2048 cap). Projected for the 10,998 confirmatory texts: about **$11.89**
   at batch price, $23.77 standard. No label was printed (`experiments_output/gemini_pilot/pilot_summary.json`).
   **The second judge's run** (A5, `gemini_judge.py --confirmatory`, D71 and D120): **29 December 2026, 18:39 to 19:04
   Pacific (30 December, 02:39 to 03:04 UTC), one sitting, four batch jobs one after another** (2,836, 2,831, 2,835 and
   2,496 texts; each job queued only after the one before it ended; all four succeeded). **10,998 texts, 0 API failures,
   0 parse failures; every response reported model version `gemini-3.8-flash`** (the fallback was not needed and no
   re-pointing was seen), thinking `low`, temperature 0, prompt v3-be665399de, on Google's AI Studio API (the Gemini
   Developer API), the owner's own paid key. 8,126,289 input and 1,534,410 output tokens (including thinking): about
   $5.92 at Google's 2026 batch price (Google's bill is authoritative). Job names, times and states are in
   `gemini_run_summary.json`; the raw response files are archived unchanged. Only counts were printed; no label has been
   read.
   **The label files committed by hash** (D121), 30 December 2026: the SHA-256 of every file in `classifier_output/` (the
   frozen judge's labels and batch state) and `classifier_output_gemini/` (the second judge's labels, raw responses, requests
   and state), 37 files, is in `label_hash_commitments.json`; their aggregate hash is
   `54bb6fc676794c16426152085c7242dbb7561ca9805d547ba6a5f9ed72b896ce`.
6. **The human audit's session 2**, built from the judged texts; raters respond through January.
7. **The analysis freeze**, then the analysis, in two stages (D121): stage 1 opens everything that does not depend on the
   audit; stage 2 opens the audit, H4's detection results and both judges' labels once the audit has closed.

---

## 4. Decisions after the collection freeze

**D117 (owner, 26 December 2026): the boundary expansion goes through batch mode.** The frozen `run_boundary_expansion.py`
calls the agent one request at a time, which would break Amendment 1's rule that every confirmatory call goes through batch
mode and that modes never mix. A2 runs the same loop with one batch per run. With no tied customer, the refined runs change
no reference decision; they feed only H6's descriptive extras, so no fresh control is added to their window (it would have
protected tied customers' reference decisions, of which there are none). The runs are minutes apart, not nine blocks apart
as the baseline's were, so the refined spread may understate a customer's wobble; that is disclosed with H6's extras.

**D118 (owner, 26 December 2026; defined before any dithered result has been examined): an exploratory look at
confidence and exposure.** The baseline left only 6 customers outside the stable stratum, so H6 cannot say much about
customers near a decision line. Instability (does the agent flip on identical input?) and closeness to a line (is a
customer one small nudge from the other side?) are different things for an agent this consistent. The agent's own
confidence on the clean record is the closest measure of the second we have without looking at any dithered result. The
look is specified in section 5. It is **Tier 3 (exploratory)**: it enters no family, changes no pre-registered test, and is
never worded as a finding.

---

## 5. Exploratory analyses defined before the analysis freeze

### E1. Does the agent's confidence on the clean record predict how exposed a customer is to wrong data? (D118, Tier 3)

*Motivation.* In 1a, high-confidence low-priority decisions were almost absent (one decision in that corner of the
confidence-by-priority chart): the "promised land" where an agent's decisions might go unreviewed was nearly empty once
duplicate data was present. E1 asks the 1b version: among customers the agent decides identically every time, are the ones
it is least sure about more exposed when the data is wrong; how does exposure vary across the confidence-by-priority grid;
and could the agent's confidence serve as a warning that its decision has moved?

*Population.* The stable stratum only (customers whose five baseline decisions agreed), so that instability cannot
masquerade as exposure. Customers collected outside the randomized blocks (any follow-up window) are excluded.

*Confidence groups, fixed from the baseline alone.* Each customer's confidence is `avg_confidence` in
`baseline_reference.json` (the mean of the agent's self-reported confidence over the five clean runs). Customers are ranked
by it and split into thirds of equal size (low, middle, high); ties are broken by the first eight bytes of SHA-256 of
`adc-1b-e1-v1|<customer_id>`, so the split is deterministic and does not depend on file order. The actual confidence range
of each third is reported. Because the groups use only clean-baseline data, they are fixed before any dithered result is
examined.

*Exposure.* For each customer, the average drift over every dithered condition in the randomized blocks (did the decision
differ from the customer's reference decision), minus that customer's own drift in the clean re-run control: net drift, as
in H6. Also reported per hypothesis family of conditions (H1 to H4, H7, H8a), descriptively.

*Comparisons.* (1) The low third against the high third: the difference in mean net drift, with a customer-level bootstrap
95% interval (2,000 resamples within each group, fixed seed), and the middle third alongside. (2) **The grid:** the three
confidence thirds by the reference decision (high, medium, low priority), nine cells reported alike: the number of
customers in each on the clean record, and each cell's mean net drift with its interval. Any cell with fewer than 30
customers is reported with that caveat. No cell is singled out in advance; the high-confidence, low-priority cell is
where 1a's observation sat, and the high-priority, low-confidence cell (among others) is just as open. (3) **Confidence
and decisions moving together, in both directions.** For every stable customer in every dithered condition, two yes/no
outcomes: the decision moved (it differs from the reference decision), and the confidence moved (the dithered confidence
lies outside the customer's own clean baseline confidence range, the definition H5 already uses). From the resulting two-by-two,
per confidence third and overall: *when the decision moved, how often the confidence moved too* (the share of decision
changes a confidence monitor would have noticed), and *when the confidence moved, how often the decision moved too* (how
often a confidence alert pointed at a changed decision). The two cells off the diagonal are reported by name: **silent
moves** (the decision moved, the confidence did not: the "confidently wrong" pattern from 1a) and **warnings without a
move** (the confidence moved, the decision did not). Both are measured on the same call, so this is co-occurrence, not
cause in either direction; it is worded as such.

*Wording.* "In an exploratory look, customers the agent was least sure about on the clean record [did / did not] move more
when the data was wrong ([x] versus [y] points of net drift)." No p-values; intervals only; never "proves", "shows that
confidence predicts", or anything about whether decisions are right. A difference here is a hypothesis for the next
experiment, not a result of this one.

*Implementation.* `evaluate_confidence_exposure.py` (A3), with planted-data tests, built and frozen with the analysis stage
before any dithered result is examined.

**D119 (owner, 26 December 2026): the judge runs through batch mode.** The frozen judge script sends one request at a
time and rewrites its output from scratch if interrupted; about 11,000 judgments would cost about $23 and take many
hours. A4 sends the same requests (checked equal to the frozen script's) one batch per condition, at half price, resumably,
and parses every response with the frozen parser. Amendment 1's batch rule covers the agent's calls, not the judge's, so
this is a cost and reliability choice, not a protocol requirement. **Disclosed (the owner's point):** strictly, nothing
shows that the judge labels a text identically in batch and in standard mode; this study does not test that. The judge was
developed on the pilot in standard mode; every confirmatory judgment is sent in batch mode, so the confirmatory labels are
internally consistent, and any mode difference is a stated limit beside the agent's own batch-versus-standard limit.

**D120 (29 December 2026; before the second judge's run): the second judge's single window is a run of consecutive batch
jobs.** D71 fixes one run, in a single window, on the paid Batch API. Google limits how many tokens a project may have
queued for one model at a time: on Tier 1, 3 million for `gemini-3.8-flash` (Google's rate-limits page, checked 29 December
2026). The run is about 8 to 9 million input tokens, so on Tier 1 it goes as about four jobs, each planned to at most 80% of
the limit, sent one after another in one sitting, with nothing else changed between them; a Tier 2 project (400 million)
can send it as one job, with the same requests. The job boundaries, times and states are recorded in
`gemini_run_summary.json`. Every request is identical whichever way it is split, so the split is an operational detail,
not a design change; it is disclosed with the run. Google lists batch prices for this model at half of standard, doubling on
1 January 2027; the run's cost is reported from Google's bill.

**D121 (owner, drafted 29 December, confirmed 30 December 2026; before any dithered result has been examined): the analysis is
opened in two stages.** The human audit's session 2 runs until about 22 January 2027. Amendment 1 ties only one part of
the study to the audit: H4's detection results (the garbage filter). The judge family (F6) keeps Tier 1 only if the audit's
consequence rule allows it, and Claim 3's fallback corrects the keyword family (F5) by the audit's miss rate. Nothing else
reads the audit. So that the rest of the analysis need not wait, it is
opened in two stages, each after a recorded freeze.

*Stage 1, at the analysis freeze.* Every analysis-stage tool is built, tested and frozen (`freeze_analysis.py`), with the
decisions Amendment 1 leaves until then (the operating characteristics at the realized sizes, whether any primary test is
re-anchored to the clean control, the cross-model probe's details) recorded first. Then these are run and read: H1, H2,
H3, H4's drift tests, H6, H7 and H8a (families F1 to F4, F7 and F8), the clean control's drift by era, E1, and every
exploratory table that does not use a judge's label or the keyword scan.

*Stays sealed until stage 2:* H4's detection results (the keyword family F5, the judge family F6 and the Claim 3 wording,
since its fallback combines the two); H5 (the audit's scoring); every judge-derived table (the echo-by-judge matrix and the others
Amendment 1 lists as judge-derived); and the second judge's labels (A5). Stage 1's outputs are generated by a run that
excludes these, and the freeze records the list, so the seal can be checked from the repository.

*Stage 2, after the audit closes.* In this order: (1) the audit closes (both waves and any top-up done, or the coverage
rule's fallback triggered), and the raters' response files are hashed and committed before anything below is read; (2) the
audit is scored (H5: the gate, the judge's kappa and the consequence rule's tier); (3) H4's detection results are run under the tier the audit
assigned; (4) the second judge's labels are compared with the consensus and with the frozen judge. A short stage-2 freeze
record (the response-file hashes and the time) is written between steps 1 and 2.

*Why the split is safe.* Every rule H4 and H5 use is already fixed (the 0.60 gate, the consequence rule, the coverage
minimum, the fallback), and stage 1 opens nothing either rule reads. Keeping detection sealed while the audit is open also means
that the owner's choices as the audit's organiser (reminders, the top-up wave, the fallback) cannot be shaped by knowing
what the judge found, and the running rules below remove the remaining discretion.

*The label files are committed by hash (the owner's point).* Some files hold labels the owner must not read before stage 2:
the frozen judge's output (`classifier_output/*.jsonl`), the second judge's output and raw responses
(`classifier_output_gemini/`), and the session-2 builder's private key and manifest (`session2_key_PRIVATE.json`,
`build_manifest.json`), which record the judge label each audit text was drawn under. They are private until the debrief,
so their SHA-256 hashes are published instead, in this document: the judges' files as soon as each run ends, the builder's
files as soon as session 2 is built. The hashes are checked again at the stage 1 freeze and at stage 2, and any mismatch is
reported. A published hash of a private file is a dated commitment: it shows the labels and the audit sample were not
changed or redrawn after that date. It cannot show that a file was never opened; that part remains the owner's
undertaking, and is stated as such.

*The audit's running rules, fixed now (the owner's point).* Stage 1 tells the owner how large the drift effects are, which
could pull, even unconsciously, on how hard the audit is chased. So everything the organiser does while the audit is open
is fixed in advance, by date and by count, and nothing is left to judgment:
- **Invitations.** Session 2 is built once, for every rater confirmed by 8 January 2027, and sent the same day the build
  runs. No rater is added after the build.
- **Reminders.** One fixed reminder text, written before the files go out, sent on 15 January and 20 January 2027 to every
  rater who has not returned a file, and to no one else. No other nudges about the audit, in any channel. A rater's
  question about how to use the form is answered; nothing about the study's purpose or results is said.
- **Wave 1 closes** at the end of 22 January 2027 (Pacific). No extensions.
- **Top-up.** On 23 January the complete count is taken. If fewer than 250 texts have three labels, one top-up wave (D112,
  at most 30 items each) is offered with a fixed text to every rater who returned a wave-1 file; it closes at the end of
  30 January 2027, with one reminder on 27 January. If 250 or more are complete, there is no top-up.
- **Close.** After 30 January (or 22 January without a top-up), nothing more is collected. If fewer than 200 texts have three
  labels, or the gate fails, the pre-registered fallback applies as written; it is not a choice.
Any departure from these rules (a rater falls ill, a form breaks) is logged with its date and reason in the audit's
private deviations log, and reported at the debrief.

*Disclosed.* The results of stage 1 are known to the owner while the audit is still running. The raters never see any
result (they stay blind, as before); stage 1 tells the owner nothing about which texts the judge labelled or how.

