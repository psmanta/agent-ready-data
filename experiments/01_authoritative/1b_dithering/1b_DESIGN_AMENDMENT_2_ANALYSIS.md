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
| Pilot data | moved aside before generation, not deleted (`experiments_output_pilot/`, `classifier_output_pilot/`), so the confirmatory run started in an empty folder |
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

*Still to build, each promised by Amendment 1:* the block-cluster bootstrap (entry 16); the operating-characteristics
script and the study-wide false-headline rate (the appendix, D59); the data-hash manifest (Data Availability); the
second-judge client (H5, `gemini-3.8-flash`); the cross-model probe's model setting (Cross-Model Probe); and
`freeze_analysis.py`, which writes the analysis-stage freeze from the frozen tool's code plus the artifacts listed here.

---

## 3. Steps after collection, in order (no dithered result is examined until the analysis freeze)

1. **The H1 replication rule** (`h1_baseline_replication.py`), on the clean baseline's citations only, applied first as
   Revision 3.1 (D116) requires. Its sequencing note will say that dithered decisions already exist; that is expected
   under the randomized blocks and is disclosed here.
2. **H8b's trigger** (`check_and_generate_h8b.py`), which applies H8a's rule mechanically and records one decision.
3. **The judge**: the eight H4 conditions and the clean control (A1), with the frozen prompt.
4. **The human audit's session 2**, built from the judged texts.
5. **The analysis freeze**, then the analysis.

---

## 4. Decisions after the collection freeze

*(none yet)*
