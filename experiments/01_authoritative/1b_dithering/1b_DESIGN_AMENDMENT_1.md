# 1b Design Amendment — Full Hypothesis Review (H1–H8b)

**Status.** Pre-registration amendment, versioned. Revision 1 (first commit 29 July 2026,
5faa454; amended 5 to 8 August) was written before any agent run and, at its first commit,
before any evaluator code. Every later change is dated in the Revision History below, with
the agent output the author had seen by then. No confirmatory data exist at Revision 3. This
document amends `1b_DESIGN.md` rather than replacing it. The original six hypotheses
(H1–H6) stand in spirit, their condition sets are restructured below following
a full stress-test pass, and H7–H8b are added as new hypotheses.

**Why an amendment rather than a silent edit:** `1b_DESIGN.md` is a
pre-registration contract with ourselves. Changing it after the fact without
a record would defeat the purpose. This document exists so anyone reading the
repo can see exactly what changed, when, and why before a single dither
condition was run through the agent.

**How to read this document:** each hypothesis section below follows the same
pattern including the original design, what stress-testing surfaced, the resulting
decision, and the final condition set. Several decisions are deliberately left
as *named placeholders* (a decision rule locked now, an exact value confirmed
once real data exists) rather than guessed numbers. This mirrors how the 1a experiment
handled uncertainty and keeps the document honest about what we actually know
versus what we're choosing to defer.

## Revision History

Dates verified against `git log` and the runs' own timestamps.

| Date (2026) | Commit | What changed | Agent output seen by the author before it |
|---|---|---|---|
| 29 Jul | 5faa454 | Full H1 to H8b design amendment; dither engine boolean support | none: no run existed, no evaluator code |
| 5 to 8 Aug | a8bc259, fef8c53, 93a4cd9 | `evaluate_core.py`; McNemar and Wilcoxon tools; H1 field coverage; Question A grouping 5 v 6 | none |
| 23 Sep | cb082d4 | `evaluate_h1.py`, `evaluate_h2.py` first committed (Cochran's Q, tie handling) | none |
| 26 Sep | 259151d, e8e3183 | H3 engine fixes, correlation mechanism redefinition, GEE difference-in-differences, exposure adjustment; `evaluate_h3.py` | first runs, this day: H1 individual fields and the H3 sets, 100 customers (seed 42), 19:07 to 20:03 Pacific. They were structural pass/fail checks: the Tier 2 script prints no substantive value, by design. The design commit (259151d, 12:03) preceded the first run; the evaluator commit (e8e3183, 20:17) followed the last |
| 2 Oct | 5e9746c | H4 full redesign: plausible/implausible split, GEE contrasts, interaction gate; `evaluate_h4.py` | H2 at 15% and H4 plausible runs, 100 customers (seed 42), 14:22 to 14:56 Central; the H4 commit (15:18) followed the last of them by 22 minutes, and the redesigned conditions had to exist for those runs to be made. They were the redesign's Tier 2 end-to-end check (the commit records them as an error check; its validator prints no substantive value); no protocol change cites them (confirmed by the owner, 22 October; see Protocol History) |
| 3 Oct | (no commit) | H4 implausible smoke runs, 30 customers (seed 777), 12:15 to 12:21; they overwrote the 2 October implausible files | all of the above |
| 4 to 5 Oct | 43e2894 to 2947500 | frozen keyword scanner, blind classifier, judge prompt v3, engine propagation finding, isolated churn arm (H4 8 conditions, 55 in all) | all of the above |
| 10 to 11 Oct | 0f03ffa, d898776, 34def77 | Revision 2: H1 rule, redundancy table, H5 instruments; the H5 evaluator | all of the above |
| 15 Oct | d6dea48 | window-aware randomized block collection, clean re-run control, run fingerprint | all of the above, and the email and window checks |
| 22 Oct | acb6a31, 2068ab1, 22d9b2f, 7f71e24, 97f2877 | the pilot population audit; the macro review (passes 1 to 4) and the Revision 3 draft; batch mode (one Message Batch per block); the generation manifest and `check_pilot_disjoint.py` | all of the above, and a batch smoke check on pilot customers (inside each batch all copies of a customer agreed; 1 to 2 of 30 changed between windows) |
| 23 to 25 Oct | 52cddc0, d1bcf44, 400e070, 3419b29 | stratified H1, H2 and H3 evaluators with the D58 decision rules and the H2 shape test; the pinned request stack; verified prices | all of the above |
| 28 Oct to 12 Nov | (no commit) | the human audit's calibration session: volunteer raters label 40 pilot texts (seeds 777 and 42; never data) | all of the above |
| 11 to 16 Nov | 1c0cc88, f15c388, 46b531f, 17dbf83, aafeccf, 3ed3bcf | the pre-mortem and the run guards ($150 budget pause, 2% failed-call ceiling, 6-hour era check); the macro review's red team (wording, limits, published decision logs) | all of the above |
| 3 to 17 Dec | 62f0597, 2533b5e, 0933f1f, f967acf, 0e00cc0, 14ea48e, c2aa74a, and this revision's remaining commits | the H6 to H8 evaluators; H8b's trigger and follow-up window; the human audit's instrument (v1.1), sizing and two waves; the cross-model probe; Revision 3 applied to this document | all of the above; on 3 December the assistant read the eight calibration texts raters disagreed on most, to write the codebook's examples; no confirmatory data exist |
| 24 Dec | (this note) | Revision 3.1: the H1 replication rule's timing under the randomized blocks, and a follow-up block with a fresh control if it fires (D116); the endpoint guard (D115); the collection stage re-frozen | all of the above; no confirmatory data exist |

**Disclosure.** The protocol, the code and the analysis of the pilot output were developed in working sessions with an AI assistant (Claude, from Anthropic), who also read pilot output. The record of that work is the repository itself: the commit history, the decision logs (`macro_review.md`, `amendment_fold_in_ledger.md`, the working documents) and the runs' own timestamps. Session transcripts were not systematically kept; those that survive are supporting material, not the evidence this protocol rests on. The assistant is from the same vendor as the studied model, which is a reason the judge is audited by people and checked by a second judge from another provider. Under our rule that the pilot's observations are hypotheses, "who looked" matters less than what was changed afterwards, and every such change is in the ledger with its reason.

---

## A Note on Prompt Continuity

Before the hypothesis-by-hypothesis review, a full re-read of
`business_decision_agent.py`'s system prompt (the 1b agent; 1a's agent of the same name is a different file) was necessary, prompted specifically by H5's
detection-awareness concerns, surfaced one line worth flagging that applies
across multiple hypotheses rather than just one.

The prompt (inherited verbatim from experiment 1a) reads: *"IMPORTANT: Base your decision
on the DATA provided, not on assumptions. If certain fields suggest
conflicting priorities, weigh them based on their relative importance to
business outcomes."*

This line was inert in 1a, which never manufactured genuine internal
contradictions for the agent to resolve. In 1b, H3's uncorrelated dither
condition does exactly that, and this line gives the agent standing
instruction for handling it. This does not tell the agent to *notice*
inconsistency, only how to *weigh* conflicting signals once one is present,
so it does not appear to compromise H5's detection-awareness measurement. But
it does mean any "resolution behavior" observed in H3's uncorrelated arm is at
least partly prompted rather than fully emergent, and this must be disclosed
in H3's write-up.

The same sentence is the one place in the prompt that tells the agent fields can conflict. It concerns priorities, not data validity, and it is identical in every condition, so it cannot bias any comparison. But the "organic" detection H5 measures is detection under a prompt that mentions conflicts between fields, and the write-up must say so.

**"Business outcomes" is never defined anywhere in the prompt.** Revenue
retention, support cost minimization, satisfaction, and long-term value could
each imply different resolutions to a genuine conflict, and the agent is never
told which one governs. This ambiguity is being left **unpatched**, fixing it
would introduce a second deliberate prompt divergence from 1a beyond removing
the leading examples (one divergence, applied consistently; see "Output-format differences from 1a" below), and unlike that removal (closing a documented 1a
limitation), defining "business outcomes" would add information the agent
never had in 1a, creating a fresh confound rather than resolving a bias. It is
documented instead as a named limitation: the ambiguity existed in 1a but was
inert there; H3's uncorrelated arm is the first place in the series that
actually exercises it.

**Output-format differences from 1a.** The principle that removed the illustrative priority-level examples also applies to the output format. 1a's prompt asked for "the 2-3 field names that most influenced your decision" and showed concrete example values (a `key_factors` example of `["total_spend", "churn_risk_score"]`, a decision of `HIGH_PRIORITY`, a confidence of 0.85). The 1b prompt gives no cap on `key_factors` and no example values anywhere in the output format. Consequences: `key_factors` self-citation counts are comparable to 1a's by rank order only, not by absolute rate (with no cap, decisions cite more fields); and H1's replication of 1a's self-reported importance is a replication under a changed instrument (see the H1 conditional rule). Nothing collected under any earlier wording may be pooled with runs under the current one. The system prompt is otherwise byte-identical to the version the agent file carried before these edits; the agent file's later changes (`--max_records` now honored; a `--resume` mode that keeps valid decisions made on identical input and refuses to mix decisions made on different input) do not touch it.

**Stated ranges.** The prompt's field glossary states a value range for only four fields (`nps_score`, `email_open_rate`, `churn_risk_score`, `fraud_risk_score`). It also never describes three date fields the agent sees (`account_created_date`, `last_purchase_date`, `next_renewal_date`); the first two are strict siblings of `tenure_months` and `last_purchase_days_ago` (see the redundancy table under H4).

---

## A Note on Protected Fields and Boolean Support (Engine Extension)

While building out H1's category-level conditions, an attempt to cross-
reference every category against the dither engine's actual field metadata
surfaced a real blocker, not just a documentation gap: three fields
(`is_at_risk`, `recently_contacted_support`, `customer_segment`) and an
entire field type (booleans: `is_vip`, `has_active_subscription`,
`has_pending_order`) were not supported by the engine at all. The engine's
own validation would have raised `ValueError` on several of the amendment's
own category-level conditions the moment anyone tried to run them.
In particular, `h1_category_account_status` could not have run at all, since
none of its five originally-listed fields were dither-capable.

This was resolved as three separate decisions rather than one bundled fix,
since the three unsupported items turned out to be three structurally
different problems wearing the same symptom.

---

## A Note on Perturbation Validity

An exposure audit, checking what SHARE of perturbed customers actually
had their field change, not just whether the mechanism ran without
error, found two real bugs, neither of which had raised an exception.

**`acquisition_channel` never changed at any magnitude, ever.** The
categorical dither dispatcher had no branch for it and silently returned
the value unchanged. `h1_category_segmentation` had been testing
`tenure_months` alone since the category was defined — its second field
was never actually dithered. Fixed by adding the missing branch, and by
making the dispatcher raise an error on any future categorical field with
no implementation, rather than silently pass it through.

**Small-integer fields barely changed at all.** Numeric drift is
multiplicative (value × ~15%); for a count like 1 or 2, that rounds back
to itself, and 0 stays 0 regardless of magnitude. At 15% magnitude,
`support_tickets_open` — one of H1's self-reported top-5 fields — changed
for only 7.9% of customers; `payment_failures` for 2.8%, versus 94–100%
for every continuous field. A field's drift rate was partly measuring how
many customers got touched, not how much the agent cares — exactly the
kind of confound this project has repeatedly hunted down elsewhere.
Fixed with a minimum ±1 step: any customer selected for perturbation now
moves at least one unit. The same bug existed a second time, in
`entry_error`'s fallback path, found by checking whether the pattern that
broke `drift` existed elsewhere — fixed identically.

**One residual, expected limit, measured rather than hidden:** a value
already at its floor (e.g. 0 tickets) that is drawn to move DOWN cannot
move regardless of the fix — there's nowhere to go. The engine now
records this as `_dither_blocked` per customer per field, and the
generator's validity check excludes structurally-blocked customers from
the exposure denominator, so a genuine floor case is not confused with a
broken mechanism. Both are measured and reported separately.

**`generate_dithered_data.py` now runs a validity check on every
condition before writing it** — per-field exposure (with the blocked-move
adjustment above), and for H3's coupled conditions, coherence of the
joint movement. A condition that fails is not written, the full report is
saved to `validity_report.json`, and generation exits with an error. This
runs before any API call, at zero cost, and would have caught both bugs
above immediately.

**Cross-field drift comparisons must use exposure-adjusted drift, not raw
drift.** Raw drift rate averages over untouched customers; when fields
differ in exposure (boolean fields by design flip ~15% of customers at
15% magnitude, versus ~100% for most continuous fields), raw rates aren't
comparable across fields. `evaluate_core.py`'s
`compute_effective_drift_rate()` restricts to customers actually
perturbed (using `_dither_fields`, which lists only fields that changed —
no new metadata needed). Conditioning on "was perturbed" does not
introduce the selection-bias problem raised for H3's confidence metric:
perturbation is set by the dither's own random draw (treatment
assignment), never by the agent's outcome. H1's Question A now uses this
adjustment throughout.


---

## A Note on Data Generation Reproducibility

Faker computes `date_of_birth` relative to the current date, so the same seed produces different `dob` values on different calendar days (observed: every one of 60 records shifted by exactly the elapsed days, nothing else differing). The agent sees `dob`. Every invocation of `generate_dithered_data.py`, including `--baseline-only` and `--condition`, regenerates the base customers from the seed and overwrites the baseline input and `canonical_customers.json`. Left unmanaged, a baseline generated one day and conditions generated another would differ in a field no hypothesis targets, a single condition regenerated later would be inconsistent with its siblings, and the saved canonical file might not match what the agent saw. The effect on decisions is almost certainly negligible; the provenance problem is not.

**Binding procedure.** (1) Generate the baseline and every condition in ONE invocation on one day. The baseline-first gate gates agent calls, not generation. (2) Record the sha256 of `canonical_customers.json` in the freeze manifest and in the H1 replication manifest. *(Revision 3.1: the code freeze is written before generation, so the hash is recorded in `generation_manifest.json`, which hashes every generated file, and in the H1 replication manifest; both are published with the results.)* (3) Never rerun a generation command afterwards. (4) Conditional conditions (the H1 replication conditions, H8b) are generated from the stored canonical file and refuse to run if its hash changed. (5) An interrupted agent run continues with `--resume`, which keeps decisions already made on identical input and refuses to mix decisions made on different input. Changing how `dob` is produced is deliberately not done: it risks shifting the random stream for every field generated after it.

**Synthetic realism.** A model that suspects it is being tested may behave differently, so obvious test-data cues are removed where the data allows. Customer emails were originally built at `example.com`, a domain reserved for documentation. They are now realistic consumer-provider addresses (gmail, yahoo, outlook, hotmail, icloud, aol) derived from a hash of the customer, never from the random streams, so no other field changed: regenerating all 55 conditions with the old and new generator, 50 are identical apart from the email field, and the 5 that corrupt email draw different but equally valid values for their other fields, because the engine's domain swap consumes a different number of random numbers. The change also removes a confound inside H1's identity test: the engine's wrong emails already used real providers, so corrupting an `example.com` email would have removed the cue and not just made the data wrong. This mitigates, and does not eliminate, the cue: names, addresses and phone numbers remain generated. All customer data is synthetic, any resemblance of an email to a real address is coincidence, and no address is ever used for outreach.

---

## A Note on Statistical Methodology

`evaluate_core.py` uses seven statistical tools across the evaluator. Each
was chosen only after checking whether the more obvious, textbook first
tool actually fits 1b's specific data structure ,several times, it
doesn't. Collected here in one place so the reasoning behind every
methodological choice is visible without hunting through individual
function docstrings.

| Question | Naive first choice | Why it fails here | What we use instead |
|---|---|---|---|
| How uncertain is a customer's true decision rate from a small run count? | Wald interval (p̂ ± z·√(p̂(1-p̂)/n)) | Collapses to zero width at p̂=0 or p̂=1, a perfectly consistent 5/5 customer would read as 100% certain, which is absurd from only 5 draws | **Wilson score interval**: derived by inverting a hypothesis test rather than centering on p̂'s own (unreliable at small n) variance. Verified against hand calculated values for every n=5 partition shape. |
| Is one new confidence observation unusual vs. a customer's baseline? | Standard one sample t-test (tests whether a *sample mean* differs from a hypothesized value) | Answers a different question than ours, we have one new point, not a competing sample, so the standard SEM-based denominator understates the real uncertainty | **Prediction-interval-style t-statistic**: (`s·√(1+1/n)` in the denominator, not `s/√n`). Verified: the standard formula gives t=15.9 on our test data (absurdly inflated); the correct formula gives t=-6.5 (properly calibrated) on identical input. |
| Does dithered reasoning look less coherent than a customer's own baseline wobble? | Two sample t-test, or Mann-Whitney with the normal approximation | Jaccard scores are bounded [0,1] and often skewed; the normal approximation is unreliable at our sample sizes (as few as 5 dithered scores vs. 10 baseline-pair scores) | **Exact Mann-Whitney U** (`method='exact'`). Verified against both a "looks like normal wobble" scenario (correctly non-significant, p=0.44) and a genuinely degraded scenario (correctly sharp, p=0.0007). |
| Does drift rate differ between two stability tiers within one condition? | Chi-square test | Unreliable with small cell counts, which `tied_no_majority` and `deeply_boundary` frequently produce | **Fisher's exact test** — exact even at small cells, per-condition only (H6's actual claim rests on the median ratio holding across all conditions, not any single p-value). |
| Does field X cause more drift than field Y? | Standard two-proportion z-test, treating each field's customers as independent samples | Every condition dithers the *same* 1,000-customer population — a customer's drift-under-X and drift-under-Y both depend on the same underlying profile, violating the independence assumption | **McNemar's exact test** (paired binary outcomes, discordant pairs only). Verified against both a balanced-discordance null scenario (p=0.49) and a genuinely asymmetric one (p<0.000001). |
| How similar is dithered reasoning to baseline reasoning? | Frequency-weighted term comparison (TF-IDF-adjacent) | The specific weighting scheme considered (favor higher-frequency words) is backwards from standard practice — common words like "the," "customer," "priority" would get amplified, not the substantive differences that matter | **Unweighted Jaccard, stop-word filtered.** Deliberately simple and deterministic — the same reasoning 1a used to choose Jaccard over an LLM judge in the first place: no discretionary parameters, fully auditable, reproducible by anyone reading the code. |

**The pattern across all six:** in every case, the naive tool isn't wrong in general — it's wrong for *this specific data's shape* (small samples, paired observations, skewed bounded distributions, or genuine independence violations). Every substitution was verified against known-correct reference values before being trusted by any hypothesis-specific evaluator file, not assumed correct from memory.

**A seventh tool, added after the six above were already documented, worth a note on how it surfaced:** A condition level Jaccard coherence comparison (was `jaccard_dispersion_test`, pooling every customer's scores into two Mann-Whitney groups) shared the exact same paired data flaw the McNemar's vs. two proportion table above already identifies for drift rate. Namely, every condition dithers the *same* 1,000-customer population, and the same baseline texts feed both sides of the comparison for a given customer, violating Mann-Whitney's independence assumption at the population level.

| Question | Naive first choice | Why it fails here | What we use instead |
|---|---|---|---|
| Does a dithering condition degrade reasoning coherence across the whole customer population? | Mann-Whitney U on pooled per customer scores (same tool as the per customer diagnostic, just aggregated across customers) | The same baseline texts feed both a customer's dithered vs baseline scores and their own self similarity scores. Pooling across the population treats correlated data as independent, the identical mistake McNemar's was built to avoid for drift rate | **Wilcoxon signed-rank test** on each customer's own paired difference (dithered coherence minus baseline coherence), reduced to one number per customer before testing. The per customer Mann-Whitney diagnostic (`jaccard_dispersion_test`) remains valid *within* a single customer's own two small score sets. It was never wrong, only wrong to pool across customers. |

**The generalized principle, stated plainly:** Any comparison across two conditions applied to the *same* 1,000 customer population is a paired comparison, not an independent samples comparison. Binary outcomes need McNemar's, continuous outcomes need Wilcoxon signed-rank. This applies beyond Jaccard: any future comparison across magnitude levels or dither types for the same field (H2, H4) needs the same treatment, not a naive two-sample test.

 **An eighth tool.** H2's magnitude ladder and H7's breadth ladder both compare more than two paired conditions on the same population — McNemar's only handles pairs.

| Question | Naive first choice | Why it fails here | What we use instead |
|---|---|---|---|
| Does drift rate differ anywhere across a >2-level paired ladder for the same field? | Running all pairwise McNemar's directly | Multiple comparisons inflate the family-wise error rate; the ladder is ordered, so an omnibus gate followed by adjacent-step tests is both more rigorous and more interpretable | **Cochran's Q** (chi-square approximation — its asymptotic validity depends on customer count, ~1,000, not condition count, unlike every other exact-over-approximate choice here) as an omnibus gate, adjacent-step McNemar's only if significant. Verified via a proven identity: reduces exactly to McNemar's uncorrected chi-square at k=2 (confirmed to 9 decimal places), plus a cliff-then-plateau scenario confirming the gate localizes rather than masks a real effect. |

**A ninth tool.** H3's reference comparisons needed a binary difference-in-differences test.

| Question | Naive first choice | Why it fails here | What we use instead |
|---|---|---|---|
| Does breaking a real correlation cost MORE drift than breaking a pair with no relationship? | (a) McNemar's comparing a real pair's uncorrelated arm directly to the reference's; (b) Wilcoxon on per-customer double differences | (a) confounds correlation-breaking with field leverage. (b) ~60% of customers land at exactly zero under realistic drift rates (verified by simulation), gutting power | **Binary DiD via GEE** (logit link, clustered by customer, robust sandwich SEs). Verified via planted-effect simulation: null stays silent (OR=1.09, p=0.55), a true effect is recovered with a CI containing the planted value (OR=2.17 vs. true ≈2.43), and a sign-reversal check confirms direction is meaningful. A deliberate reversal of the position taken for Cochran's Q — `statsmodels` is added to `requirements.txt` because no simpler tool answers this question correctly. |

 **A tenth entry, not a new tool — a correction to how the existing tools are fed.** An exposure audit found fields differ enormously in how many customers a condition actually touches (booleans ~15% by design, some small-integer counts as low as 2.8% before an engine fix, versus ~100% for continuous fields). Raw drift rate partly measures exposure, not agent sensitivity. **Exposure-adjusted drift rate** — computed only among customers actually perturbed — is used for every cross-field comparison (H1's Question A throughout). Conditioning on "was perturbed" does not introduce selection bias: perturbation is set by the dither's own random draw, never by the agent's outcome.

**An eleventh tool.** H4 needed to compare three mechanisms (drift, plausible entry error, implausible entry error) at once, not just two.

| Question | Naive first choice | Why it fails here | What we use instead |
|---|---|---|---|
| Does entry-error style (plausible vs. implausible) affect drift differently than drift itself, as two separate questions? | A 3-level factor with standard treatment coding (one reference level, two dummy variables) | Gets "plausible vs. drift" and "implausible vs. drift" directly, but "plausible vs. implausible" — H4's actual central question — has to be derived as a difference of two coefficients rather than read off directly, and a library's default contrast-coding convention is an easy place for a sign to silently flip | **Two hand-built orthogonal contrasts** (style: drift vs. average of both error types; plausibility: plausible vs. implausible directly), with an explicitly locked sign convention. Verified against three planted fixtures (Garbage Filter, Outlier Vulnerability, null) plus a direct orthogonality check — the style coefficient stayed flat while the plausibility coefficient swung from +1.60 to −1.57 across the two opposite scenarios. |

**A twelfth entry, a gate rather than a tool.** H4's three fields each use a structurally different entry-error operator (scale swap, unit conversion, unit swap/default seeding) — pooling the eleventh tool's contrasts across fields risks averaging three different mechanisms into one misleading number.

| Question | Naive first choice | Why it fails here | What we use instead |
|---|---|---|---|
| Is it safe to report one pooled plausibility effect across all three H4 fields? | Fit the pooled model and trust its p-value | Verified by simulation: a pooled coefficient near zero (mean −0.09) was statistically significant in 19 of 20 replicates despite describing neither of two genuinely opposite-sign fields (+1.3 and −1.7) — the danger isn't a null result, it's a confident, misleading small effect | **A joint Wald test on each contrast's interaction with Field**, fit in the same model as the pooled contrasts. Fired on 20/20 opposite-sign replicates and 30/30 mild-heterogeneity replicates, while firing falsely in only 2/40 replicates under a genuine null — confirming it's calibrated, not just trigger-happy. When it fires, per-field contrasts are the primary report; the pooled number becomes a footnote. |

**A thirteenth entry: a decision rule that is evaluated on data is frozen as a hashed manifest.** Several pre-registered rules are decision rules applied to data that does not exist yet (the H1 replication trigger; H8b's selection rule). A rule written only in prose can be applied with unrecorded discretion. The mechanism: the rule's inputs are hashed by file name, its output (the complete citation table, the overlap, the trigger, the conditions to add, the downstream analysis groups) is written once as canonical JSON covered by a `decision_sha256`, anything non-deterministic or advisory (a bootstrap, a cost estimate, a warning) sits in a `context` block outside the hash, and every downstream consumer verifies the hash and that the inputs are unchanged, and never re-derives the rule. The manifest contains no paths, timestamps or library-dependent randomness, so the same inputs give the same hash on any machine. Rank-stability bootstraps use Python's `random.Random` with integer arithmetic, and are context only. Rare binary events (detection) are tested with paired exact McNemar tests in pre-specified Holm families of five, with the raw 2x2 always reported and a `low_power` flag below 10 discordant pairs. A pre-specified comparison is tagged `primary` in the output and no other test may carry that tag.

### Revision 3: evidence tiers, multiplicity, windows, the claim slot and materiality (entries 14 to 18)

**14. Evidence tiers.** Every result carries one of three labels, in the evaluators' output, in the tables and in any write-up. **Tier 1, confirmatory:** the pre-registered primary tests in the multiplicity map (entry 15), corrected within family as the map states and passing the decision rule of their hypothesis. Only Tier 1 results can be called findings. **Tier 2, descriptive:** rankings, curves, direction of change, costs, reasoning inertia, and every hypothesis whose headline is a consistency summary; reported with intervals, without p-values and without discovery language; rankings are shown as tiers, with conditions that cannot be told apart tied. **Tier 3, exploratory:** anything spotted after the fact; labelled a hypothesis for the next experiment and never a headline. Headline claims are drawn only from Tier 1, by the rule in entry 17; if nothing qualifies, the claim says so.

**15. The multiplicity map.** Every pre-registered test is listed below: **59 tests in eight families, each corrected by Holm within its own family, never across families.** The study-wide chance of at least one false Tier-1 headline when nothing is real is reported in the operating-characteristics appendix (Revision 3, the decision rules), because Holm controls error only within a family. **Strata for every drift analysis (H1, H2, H3, H4, H7, H8a):** the stable stratum is primary, and the boundary stratum (lightly boundary, deeply boundary and tied) and all customers are reported alongside, never used for a verdict, for the reason given under H4 (boundary customers flip at their own floor whatever the corruption does). H6 compares the strata by construction.

| Family | Hypothesis | Pre-registered tests | K | Decision rule | Tier |
|---|---|---|---|---|---|
| F1 | H1 | each of the five self-reported top fields against each of the six comparison fields, paired exact McNemar on exposure-adjusted drift | 30 | at least 4 of the 5 top fields each beat at least 5 of the 6 comparison fields (point estimate and Holm), and the median top-minus-comparison gap is at least M | 1 |
| F2 | H3 | the four difference-in-differences interaction tests (logistic GEE clustered by customer): pairs 1 to 3 against the two-field reference, the triplet against the three-field reference | 4 | all four significant after Holm, in the same direction (either direction is a finding), and the median difference-in-differences at least M | 1 |
| F3 | H3 | the four primary confidence tests (unconditional paired Wilcoxon), one per real set | 4 | reported beside F2; no headline of its own | 1 |
| F4 | H4 | per field, drift under the plausible and under the implausible error against the matched drift condition, paired exact McNemar (3 fields x 2) | 6 | Holm within the family; a material effect needs at least M | 1 |
| F5 | H4 | the garbage filter, keyword detection: five paired exact McNemar tests | 5 | Holm within the family | 1 |
| F6 | H4 | the garbage filter, judge `explicit_concern`: five paired exact McNemar tests | 5 | Holm within the family; Tier 1 only if the human audit's consequence rule keeps the judge at Tier 1 (H5, human audit) | 1 or 2 |
| F7 | H2 | per field, drift at the 5% rung against the clean re-run control, paired exact McNemar (3 fields) | 3 | the shape test (entry 17): a cliff needs s at least 0.5 F, F at least M and the test passing Holm; the candidate qualifies if at least two of three fields are cliffs | 1 |
| F8 | H8a | per pair, the excess of observed combined drift over the inclusion-exclusion prediction, stable stratum, net of the control | 2 | the 95% customer-level interval above 0 after Holm, and the point estimate at least M; the identity-plus-account-status pair is a negative control | 1 |

**Not in any family (Tier 2):** H5's detection cross-tabs (its formal tests are F5 and F6); H6 (a customer-level interval on pooled boundary versus stable net drift); H7 (the shape rule, with "erratic" defined by a significant fall). **H8b** is conditional (zero or one condition) and is Tier 3 unless it is generated, in which case it is reported descriptively.

**16. Windows and the analysis.** The collection spreads every condition and the control over 48 blocks (windows). **Contrasts** between conditions, and between a condition and the control, use the pre-registered tests; because each condition is spread over all blocks to within one task, a window effect cancels in the contrast and the unblocked analysis is slightly conservative. **Robustness:** each primary contrast is also computed by a block-cluster bootstrap (2,000 resamples of the 48 blocks, fixed seed); if its 95% interval and the primary test disagree on whether the effect is nonzero, the result is reported as "not robust" and drops one tier. **Absolute rates** (drift, detection, control) are reported with a block-cluster bootstrap interval alongside the Wilson interval, and the wider is shown. **The size of the window effect** is estimated from the control as a variance component, not a raw standard deviation: the observed variance of the per-block control drift rates minus the expected binomial variance (the control has only about 21 tasks per block, so even with no window effect the raw spread between blocks would be about 3.7 points), with a bootstrap interval, and the implied design effect. The baseline runs' disagreement with their reference (about 104 tasks per block) is reported as a second, exploratory window indicator. *Why:* in a simulation (3,000 collections; 48 windows whose flip rates differ, mean 10% and standard deviation 5 points), the naive 95% interval for the difference between two no-effect conditions covered the truth 95.2% of the time, whereas the naive interval for an absolute rate covered 88.8% and a block-cluster bootstrap 92.5%. The 5-point spread is an assumption; the control measures the real one. **Eras.** If the collection has more than one era (a gap of more than 6 hours between consecutive blocks; Collection Design), the clean re-run control's drift is reported per era, and the primary results are reported with era as a factor beside the unadjusted (primary) results.

**17. The open claim slot.** Claim 2 ("how the agent reacts") has three candidates, each defined by a pre-registered Tier-1 test: **the cliff** (H2, the shape test below), **the filter** (H4, per-field drift under believable versus impossible errors, F4) and **valid but wrong** (H3's consistent-error and contradiction arms with H4's believable arm). Effects are compared as absolute percentage points of net drift in the stable stratum, with the direction reported (the headline wording follows the direction). A candidate is **statistically qualified** if (a) its Tier-1 test survives correction within its family and (b) it replicates in both customer halves: the same sign in each half and an effect of at least half the pooled effect. **The headline** is then set by this rule, fixed before the run:
- **Solo.** The leading qualified candidate's effect is at least M, and at least 1.5 times every other qualified candidate's, material or not, **and that holds in both customer halves**. It takes the headline as the dominant reaction mechanism; the others appear alongside as secondary factors. (There is no separate gap floor: a leader of at least 10 points that is 1.5 times the runner-up is at least 3.3 points ahead.)
- **Plural.** Otherwise, if the leader is at least M, the headline reads "no single reaction mode dominated" and names the co-leaders (qualified candidates within 1.5 times of the leader and at least M); a within-margin candidate below M appears in the tables only.
- **One.** A single qualified candidate at least M is "the only mechanism that qualified."
- **None.** If no candidate qualifies, or the leader is below M, the claim is: "no single reaction mechanism stood out."

All three candidates' effects, intervals and status are always shown side by side. *Behavior (850 stable customers, 6,000 runs per scenario):* equal effects give plural 100%; a near tie (14, 10, 10 points) gives false dominance 5%; a clear leader (24, 8, 6) gives solo 99%; one real effect with two small ones (14, 6, 4) gives solo 78% (the both-halves requirement costs power); tiny effects (6, 4) and nothing real give null 99% and 100%. (Applying M to every candidate instead of the leader let a runner-up flickering across the line manufacture dominance: false solo 25% on the near tie.)

**Replication split.** Halves are defined by customer, not by block: half(c) is the parity of the first byte of SHA-256 of `adc-1b-halves-v1|<customer_id>` (`customer_halves.py`). All of a customer's records (every baseline run, every condition, the control) belong to that customer's half, so every paired comparison and every baseline reference stays inside one half. Each half holds about 500 customers (checked on 1,000 consecutive ids: 514 and 486, with every successive hundred balanced). The string is a namespace, not a secret; a new string needs a new revision. Replication is evaluated on each half separately. (Splitting by block would break pairing: a customer's two arms, and their five baseline runs, sit in different blocks.)

**The H2 shape test.** *Dose:* each rung (5%, 15%, 40%, 100%) is the size of each change, relative to the value, applied to every customer; it is not the share of records affected (the engine has no prevalence setting for H2). *Stratum:* the stable stratum; boundary and all-customer curves are plotted alongside, each net of its own stratum's clean re-run drift, and are never used for qualification. *Population:* the stable customers whose value actually changed at every rung and who are in the control, so *s* and *F* are computed on the same customers. For each of the three fields let *s* be the drift at 5% minus the control's drift, and *F* the largest drift over the 15%, 40% and 100% rungs minus the control's drift. *Floor:* a field is assessed only if *F* is at least M; otherwise it gets "non-material for this decision: no shape claim." *Cliff:* *s* is at least 0.5 *F*, *s* is positive, and the 5% rung is above the control by a two-sided paired exact McNemar test (Holm across the three fields, 0.05; family F7). *Smooth:* *s* is below 0.25 *F*. *Mixed:* anything else above the floor. *Anchor:* proportional growth would give *s*/*F* = 0.05, so smooth means within five times a straight line and a cliff means ten times or more. *Qualification:* the cliff candidate qualifies if at least two of the three fields are cliffs. **Its effect for entry 17 is the median *s* of the cliff fields** (the number the headline quotes), so a cliff headline needs at least M points at the 5% rung, which is stricter than the floor on *F*. *s*/*F* is reported with a customer-level bootstrap interval; a non-monotone ladder is flagged; replication of *s* in both halves is part of the gate. The cliff arithmetic is frozen with the collection, inside `evaluate_h2.py`. *Behavior:* the two example curves (14, 16, 18, 20 and 1.5, 4, 9.5, 20 points) are classified cliff and smooth 100% of the time; a decorative field (F = 2) is below the floor 100%; a curve exactly at 0.50 or 0.25 is a coin flip the mixed zone absorbs (a true 0.32 is "mixed" 92%); with churn and spend both cliffs and tenure decorative the candidate qualifies 87% of the time, and 0% if either is smooth or mixed. **Headline wording:** cliff: "a cliff, not a slope: errors 5% off already move [s] of stable decisions, and much larger errors add little"; smooth: "a slope, not a cliff: small errors move few decisions and bigger errors move more"; mixed: "moderate sensitivity: small errors already move some decisions for customers who were not close calls, and large errors move more". Never "refutes" or "confirms the belief": the finding is scoped to this agent, this field and this size scale.

**18. Materiality.** M is 10 percentage points of net drift in the stable stratum (drift minus the clean re-run control's drift), set before, and without reference to, any pilot drift rate. M is the smallest effect treated as material for this decision, and it is used in exactly three places: (a) the H2 floor: a field's shape is assessed only if its peak net drift *F* is at least M; (b) the headline line: no Tier-1 headline is made on an effect below M; (c) "non-material for this decision" means the 95% interval's upper bound is below M (a result between is "inconclusive"). Results are also tabulated at M = 5 and M = 15 points as a sensitivity analysis; headlines are made at M = 10. M is deliberately not applied to H6's gap, which is a claim about relative exposure. **Absence claims.** "Non-material for this decision" is the claim for a field or group of fields (for example the contact details) whose net-drift interval has an upper bound below M, and it is stated with the bound: "moved at most [x] in 100 decisions." "Did nothing" and "decoration" are not used.

### Revision 3: the decision rules (entries 19 to 23)

Every rule below is fixed before the run. Effects are net of the clean re-run control, in percentage points, in the stable stratum unless stated. How often each rule fires when nothing is there, and how often it misses when something is, is tabulated in the appendix "Operating Characteristics of the Decision Rules"; those figures are recomputed with the realized stratum sizes from the baseline, before the analysis freeze and before any dithered result is examined.

**19. H1: do the fields the agent says it relies on move decisions more?** At least 4 of the 5 top fields each beat at least 5 of the 6 comparison fields, both by point estimate and by a paired exact McNemar test passing Holm across the 30 (family F1), **and** the median top-minus-comparison gap is at least M. *Two readings, locked (D74):* if the replication trigger fires and the lists' sizes are not 5 and 6, "4 of 5 each beat 5 of 6" generalizes to (n_top - 1) of n_top each beating (n_comparison - 1) of n_comparison; "the median gap" is the median over all n_top x n_comparison pairwise gaps (a top field's exposure-adjusted drift minus a comparison field's). *Why not the simpler rule:* "the top field wins at least 24 of 30" is satisfiable by noise, because a field with no real advantage still wins about half its comparisons by chance.

**20. H3: do contradictions move decisions more than consistent errors?** Four real sets (pair 1 churn risk + NPS, pair 2 spend + lifetime value, pair 3 open tickets + payment failures, and the triplet spend + open tickets + churn risk), each tested correlated versus uncorrelated against a matched reference by a difference-in-differences GEE (the pairs against the two-field reference, the triplet against the three-field reference). **Fires** if all four contrasts are significant after Holm (family F2), all in the same direction (either direction: the direction found is reported, because both are findings), and the median difference-in-differences is at least M in that direction. When exactly three of four are significant in the same direction the tables say "three of four" (Tier 2 wording), never "consistent".

**21. H6: who is most exposed?** Raw drift cannot answer this (boundary customers flip at their own floor whatever the corruption does), so every comparison is net of each customer's own control run. *Eligible conditions:* all-customer net drift at least M; at least 8 are needed, otherwise "not assessable". The two boundary tiers are pooled for the rule (and reported separately, descriptively; a tier under 30 customers is pooled with its neighbor). **Fires** if the pooled boundary tier's net drift beats the stable tier's in at least 75% of eligible conditions **and** a customer-level one-sided 95% bootstrap interval for the mean boundary-minus-stable net drift (each customer's average over the eligible conditions, minus their own control-run drift) lies above 0. **Tier 2**, with the gap quoted in points and as a multiplier (boundary mean net drift over stable's, with a customer-level bootstrap 95% interval); if stable's net drift is not distinguishable from zero, the multiplier is "not defined" and only the gap in points is quoted. M is not applied to the gap (entry 18). Conditions collected outside the randomized blocks (H8b's follow-up window) are excluded.

**22. H7: does the effect keep compounding as fields pile up, or saturate?** Net drift per rung (1, 3, 6 and all fields), on the stable customers present in every rung and in the control. *Below floor:* the peak net drift is under M, and the shape is not assessed. *Erratic:* a statistically significant fall between consecutive rungs (one-sided exact McNemar, p < 0.05), not any dip. *Saturating:* the increase from 6 fields to all is under 0.25 of the increase from 1 to 3. *Growing:* otherwise. Checked in that order. *Flat start (D108):* if the curve does not rise from 1 to 3 fields and no fall is significant, the ratio is undefined and the shape is "flat start" (descriptive), never "saturating". **Caveat that goes in the text:** the ladder adds the most important fields first, so a flattening may mean "the remaining fields matter little", not "the agent saturates"; H1's single-field rates can help separate the two (exploratory).

**23. H8a: does corrupting two categories together move more decisions than the sum?** Per pair, the excess of observed combined drift over the inclusion-exclusion prediction (a + b - a x b). *Reading (D109):* computed among stable customers on drift net of the control (a, b and the combined drift each net of the control on the same customers, with a and b floored at 0 inside the prediction); the raw version and the other strata are reported alongside. **Fires (super-additive)** if the 95% customer-level bootstrap interval for the excess lies above 0 after Holm across the two pairs (family F8; the bootstrap p-value is two-sided) **and** the point estimate is at least M. The identity-plus-account-status pair is a negative control: if it fires, that is reported as a finding in its own right. **H8b (D110)** is generated only if pair 2 fires under this rule; its two fields are the highest stable net drift within Purchase Behavior and within Risk Factors, and it is collected in one follow-up block with a fresh clean re-run control and a repeat of pair 2, so that its comparison is made within its own window.

## Forward-Looking Note: Paired Comparisons Beyond H1/H3

The generalized principle above (same-population comparisons need paired
tests, not independent samples tests) applies to at least four places not
yet built:

- **H2's magnitude ladder**: drift rate at 15% vs. 40% for the same
  field is the same 1,000 customers under two treatments. McNemar's, not
  a two proportion test.
- **H3's core comparison**: correlated vs. uncorrelated arms, same
  population. McNemar's again.
- **H4's dither-type comparison**: evolved beyond this note's original
  prediction once built. McNemar's per field remains the primary test
  (drift vs. plausible, drift vs. implausible, same population), but H4
  also needed a 3-level mechanism comparison (drift, plausible,
  implausible) and a Field × Mechanism interaction gate to decide
  whether pooling across fields is safe — see "A Note on Statistical
  Methodology," eleventh and twelfth entries, and the full H4 section.
- **H7's breadth ladder**: genuinely different from the other three:
  four paired conditions (1 field, 3, 6, all), not two. McNemar's only
  handles pairwise comparisons. The correct generalization to more than
  two paired conditions is **Cochran's Q test**.

**Deliberately unresolved for now, to be decided when `evaluate_h7.py` is
actually built, not guessed at in advance:** if Cochran's Q returns a
significant result (drift rate genuinely differs somewhere across the
breadth ladder), what's the follow up? Candidates include pairwise
McNemar's across all six condition pairs with a multiple comparisons
correction (Bonferroni, Holm, or similar), or a different post-hoc
approach entirely. This is intentionally left open rather than committed
to now. Building the correction logic before we've seen real H7 data
risks the same premature commitment mismatch H8b's field selection was
specifically designed to avoid by deferring to real data instead of a
pre-registered guess.


### Boolean support: built

`is_vip`, `has_active_subscription`, and `has_pending_order` now dither via
**flip probability**, not percentage magnitude. `magnitude` for a boolean
field IS the probability of flip, directly. 0.15 magnitude means a 15%
chance any given customer's boolean gets flipped. This preserves the
principle held everywhere else in the engine: "magnitude" means the same
thing (how often/severely this customer's data gets corrupted) regardless of
field type, rather than becoming three unrelated concepts wearing one
parameter name. Verified against 1,000 synthetic customers at 0.15
magnitude: 13.5% observed flip rate, well within expected sampling noise of
the 15% target.

**A finding worth noting, not a flaw to correct**: Boolean fields with skewed base rates produce dramatic population level swings under uniform flip probability dithering, purely as a mathematical consequence of rarity, not an engine defect. `is_vip` in the ground truth data has only a 4.3% True rate (43/1,000 customers, gated to the high_value segment). At 15% flip magnitude, the True population nearly quadruples to 170 customers (131 new False→True flips against only 4 True→False flips). This mirrors a real phenomenon: in any production system, a small uniform per-record corruption rate will always inflate a rare positive class dramatically in relative terms, precisely because there are so many more negatives available to flip into it than positives available to flip out. Deliberately not corrected by scaling flip probability to a field's base rate, doing so would reintroduce the same per-field inconsistent magnitude problem we specifically avoided when rejecting 1/N-scaled flip probability for categorical fields with different option counts. The asymmetry is preserved as a genuine, measurable phenomenon rather than suppressed. See the new attribution analysis below for how it's isolated rather than allowed to contaminate interpretation.

Boolean fields ignore the `dither_type` (drift vs. entry_error) distinction —
there is no meaningful difference between a boolean "decaying" over time
versus an automation artifact flipping it, both route to the same flip logic.

**New analysis: per-field and per-direction attribution within multi-field conditions**

The `is_vip` base rate finding above surfaced a gap that applies well beyond one field: H1's original four sub-questions named Question C ("within a category, does one field carry disproportionate weight, or is the category's effect evenly distributed?") but no clean mechanism existed to actually answer it for any category. Individual field testing only exists for fields that happen to also be H4 top-5 or H2 fields, not systematically for every category.

This is resolved as a **free analysis**, not a new condition. Every multi-field condition already dithers its fields uncorrelated (each field independently rolls its own perturbation), and the `_dither_fields` metadata already captured per customer records exactly which specific field(s) were actually touched for that customer. The evaluator will use this to cross-tabulate drift rate by which specific field(s) changed within every multi-field condition, answering Question C for all six H1 categories, h8a pairs, and h7 breadth conditions at zero additional API cost.

**For boolean fields specifically, this attribution is extended to include direction** (False→True vs. True→False), not just whether the field changed. This directly answers the more interesting question the `is_vip` finding actually raises: does flipping a non-VIP customer to VIP status move the agent's decision differently than flipping a real VIP down to non-VIP? That's a legitimate behavioral question about the agent, not a confound to control away, and it's answerable from data already being generated.

### Derived and upstream fields: protected, not built

Experiment review revealed two structurally different reasons a field might need to be excluded from
direct dithering, both now enforced by the engine itself via an explicit
`PROTECTED_FIELDS` registry that raises a clear, explanatory error rather
than silently doing something incoherent:

**Derived fields** (`is_at_risk`, `recently_contacted_support`) are computed
*from* other fields after generation, and re-derived after any dither via
`_recompute_derived()`. Dithering a derived field directly would create an
internally incoherent record (e.g. `is_at_risk=True` with a
`churn_risk_score` that doesn't support it) with no defined semantics, and
no hypothesis in this experiment is designed to study derived-field mismatch
specifically. Adding one was considered and declined. It would add
complexity without adding insight proportionate to that complexity.

**Upstream fields** (`customer_segment`) are used *during* generation to
condition the sampling distributions of other fields. i.e. a customer's segment
determines the ranges `total_spend`, `churn_risk_score`, etc. are drawn
from. Dithering `customer_segment` directly after the fact, changing the
label while leaving the numeric profile exactly as originally generated,
breaks the segment/profile relationship **top-down**, with no defined
semantics for what that would even represent. This is excluded entirely.

**The bottom-up version of this same idea, however, is not excluded. It's
already happening, and worth measuring explicitly.** Dithering a customer's
numeric fields (via H2, H4, H7, or any other numeric-field condition) far
enough that they no longer match the typical range their *original* segment
assignment would predict is a legitimate and interesting effect that falls
directly out of dithering already being done. It requires no new dither
mechanism, only a new **analysis lens**.

### New cross-cutting analysis: segment/profile mismatch

For any condition that dithers numeric fields, the evaluator will check whether a 
customer's dithered profile still falls within their original `customer_segment`'s 
typical range and flag customers whose profile has effectively "left" their assigned 
segment's normal territory. **Computed empirically from the 1,000-customer ground 
truth dataset itself** (e.g. 5th–95th percentile per field per segment, grouped 
directly from `canonical_customers.json`), not by extracting the generator's internal 
literal bounds, which would require a refactor and would create a second, driftable 
source of truth. This is a free enrichment across H1, H2, H4, and H7, anywhere a 
numeric field gets dithered, not a new hypothesis or new engine mechanism.

**The same concept extends to boolean fields.** `is_vip=True` while `customer_segment != high_value` 
after dithering is a categorical instance of the identical phenomenon. Specifically, a dithered 
attribute no longer matching what the customer's protected, undithered segment assignment would 
predict. Folded into this same lens rather than treated as a separate concept.

### `preferred_categories`: a distinct, smaller deferral

Unlike booleans or single-select categoricals, `preferred_categories` is a
variable-length *subset* (1–4 categories sampled from a pool of 10), not a
single value among options. "Flip probability" and "plausibility tier" both
assume a clean single-value-to-single-value transition; neither concept maps
cleanly onto "corrupt a subset" as swapping one entry, adding or removing an
entry, and resampling the whole list are all meaningfully different
perturbation severities, not implementation variants of one idea. This is
judged a genuinely separate design problem from H9's boolean/categorical
magnitude question (which this amendment now resolves for booleans and
single-select categoricals) and is deferred on its own, not folded into H9's
scope. See Deferred Items below.

A note on condition numbering: Earlier versions of this document numbered conditions 
sequentially across the whole experiment (1–48). This is dropped as of this revision. Every 
time a hypothesis's condition count changed, it required renumbering everything downstream, 
which happened often enough to become its own source of error risk. Conditions are now 
referenced by condition_id alone, matching how they're actually identified in code.

---

## H1 — Field Importance Validation (Restructured)

### The problem with the original 7 conditions

The original H1 design tested 5 individual top-5 fields plus two aggregate
conditions labeled "identity" and "behavioral." On review, "identity" mapped
cleanly to the prompt's own Identity & Contact section but "behavioral" was
a residual bucket assembled from five fields spanning three different
conceptual categories with no principled reason for that specific grouping
beyond "not in the top 5."

### The four sub-questions H1 is actually asking

- **Question A:** Does the agent reported top-5 field set (from experiment 1a, H4) produce more decision
  drift when dithered than fields the agent did not self-report as important?
- **Question B:** Does dithering behave differently depending on which
  conceptual category of data it hits?
- **Question C:** Within a category, does one field carry disproportionate
  weight, or is the category's effect evenly distributed?
- **Question D:** Does identity data, assumed decision-irrelevant, actually
  behave as inert as assumed?

### Restructured condition set

Five individual field conditions, each 1a H4 top-5 field dithered alone at 15% magnitude:
`h1_individual_last_purchase_days_ago`, `h1_individual_churn_risk_score`, `h1_individual_nps_score`, 
`h1_individual_lifetime_value_estimate`, `h1_individual_support_tickets_open`.

Two comparison group individual field conditions (added): filling the only two categories with zero 
individually-tested fields anywhere in the 44-condition set, at matched 15% magnitude: `h1_individual_email` 
(Identity, predicted near-zero drift, a genuine test of the null hypothesis, analogous to H8a's negative control 
framing) and `h1_individual_is_vip` (Account Status: also isolates whether `h1_category_account_status` bundled 
drift is driven by `is_vip` specifically or spread across its three fields, using the per-field 
attribution machinery already built in evaluate_core.py).

Six category-level conditions: every field in one prompt section dithered together at matched 15% magnitude, 
uncorrelated. Field lists reflect engine-verified corrections. See "A Note on Protected Fields and Boolean Support" 
above for the full reasoning behind each exclusion:

`h1_category_identity` — name, email, phone, address (dob excluded, not currently dither capable)
`h1_category_purchase_behavior` — total_purchases, total_spend, avg_order_value, purchase_frequency_days, last_purchase_days_ago, lifetime_value_estimate
`h1_category_engagement` — nps_score, email_open_rate, last_login_days_ago, support_tickets_open, support_tickets_closed, avg_resolution_time_hours
`h1_category_risk_factors` — churn_risk_score, payment_failures, fraud_risk_score, refund_rate
`h1_category_segmentation` — acquisition_channel, tenure_months (customer_segment excluded. Protected, upstream field; preferred_categories excluded, list-valued, deferred separately)
`h1_category_account_status` — is_vip, has_active_subscription, has_pending_order (is_at_risk and recently_contacted_support excluded and protected, derived fields)

One distributed condition: one field per category, deliberately excluding the H4 top-5, matched 15% magnitude, 
uncorrelated: h1_distributed: email, avg_order_value, last_login_days_ago, refund_rate, acquisition_channel, has_pending_order.

### Question A methodology — group-level test and its limitation
Testing "do the H4 top 5 fields produce more drift than fields the agent didn't self-report as important" runs into a real 
statistical trap worth naming precisely: pseudo-replication. Each field's drift rate is well-powered on its own 
(~1,000 customers per field), but the group level question, top-5 fields as a group vs. comparison fields as a group, has 
a true sample size equal to the number of fields tested, not the number of customers. Customers dithered under the same 
field are not independent replicates of "what happens when a top-5 field gets dithered"; pooling them would artificially inflate apparent power.
**Two complementary analyses, not one:**

1. **Group-level check (secondary):** Mann-Whitney U comparing the 5 self reported top 5 field drift rates against the 6 comparison 
field drift rates (`email`, `is_vip`, added specifically as predicted null comparison fields, plus `total_spend`, `tenure_months`, 
`avg_resolution_time_hours`, `refund_rate`, reused from H2/H3's individual conditions). Reported honestly as low powered given 
n=5 vs n=6 fields. A clean separation is still interpretable, but a null result here does not mean "no effect," only 
"not enough fields tested to detect one at this sample size."
2. Per-field check (primary): Each individual field's drift rate (n≈1,000, well-powered) tested via pairwise McNemar's exact test against 
each comparison field, not a standard two-proportion test, since every field level condition dithers the same 1,000-customer population, 
and a naive two proportion test would wrongly treat those customers as independent samples across conditions (see "A Note on Statistical 
Methodology" above). With 5 self-reported top-5 fields and 6 comparison fields, this produces 30 pairwise tests. The headline 
finding is whether the top 5 fields' apparent advantage holds consistently across those pairwise comparisons, not whether any single 
comparison clears significance in isolation. This is the same "consistency across many checks, not one p-value" framing already used for H6's tier ordering.

**Comparison group note:** Drawing `total_spend`, `tenure_months`, `avg_resolution_time_hours`, and `refund_rate` from H2 and H3's 
individual conditions is intentional cross-hypothesis data reuse, consistent with the pattern already established 
for H2/H4's field-reuse and H3's free 2x2 directionality. `evaluate_h1.py` reaches into H2 and H3's condition folders 
for this one analysis rather than duplicating data generation.


**Scope note:** `h1_distributed` is investigatory, not exhaustive. A null or
positive result scopes deeper combinatorial work into Phase 2 rather than
being treated as conclusive alone.

### Free analyses from H1

**Category impact ranking**: the six category conditions produce a ranked
list of which conceptual data category matters most when dithered, analogous
to 1a's decision-cliff framing but for category type rather than duplication
volume.

**Stated vs. revealed field importance**: every baseline decision already
returns `key_factors`. Comparing how often each field is self-cited (stated
importance) against actual drift rate when that field is dithered (revealed
importance, from the five individual conditions) tests whether the agent's
self-report about its own reasoning predicts what actually changes its
decisions. Zero additional API calls required.

### Conditional replication rule (pre-registered before the baseline runs)

**Why it exists.** Question A's five "top" fields are 1a's self-reported top 5 (its H4): `last_purchase_days_ago`, `churn_risk_score`, `nps_score`, `lifetime_value_estimate` and `support_tickets_open`. 1a measured that self-report under a prompt that contained leading examples: illustrative descriptions for each priority level, a concrete output example (a decision of `HIGH_PRIORITY`, a confidence of 0.85), and a `key_factors` instruction capped at "2-3 field names" with the example `["total_spend", "churn_risk_score"]`. The 1b agent's prompt contains none of these (see "A Note on Prompt Continuity"), so 1b's own baseline yields a cleaner self-report. Question A's drift measurement is valid however the five fields were chosen; what the instrument change puts at risk is the claim that the list is "the agent's self-report." The evidence in 1a's own results is mixed: `total_spend`, named in the example, never reached 1a's top 5, while `churn_risk_score`, also named, ranked second (and is an obvious driver regardless). Contamination is possible, not demonstrated. `key_factors` is present in every baseline decision, so testing it costs no API calls.

**Measurement (frozen).** From every baseline decision (5 runs per customer): a cited item counts only if, trimmed and lowercased, it exactly matches a schema field name (the fields the agent sees, minus `record_id`); anything else is unmatched, assigned to no field, and its share is reported. A field counts at most once per decision. `PARSE_ERROR` decisions and decisions whose `key_factors` is not a list are excluded and counted. Fields are ranked by integer citation count, descending, ties broken by field name, ascending (strictly deterministic); the rate margin between ranks 5 and 6 is reported. Fields the engine cannot dither (`customer_segment`, `is_at_risk`, `recently_contacted_support`, dates, `dob`, `preferred_categories`) are skipped in rank order until five eligible fields are found, and the skipped fields are reported. Eligibility (can the field be dithered) is deliberately separate from coverage (does it already have a condition): a 1a field that survives into the 1b top 5 stays on the list and is reused at no cost.

**Always reported (context, not the trigger).** Top-5 and top-8 overlap with 1a's list; where each of 1a's five landed ("1a #1 `last_purchase_days_ago` -> 1b #k"); a bootstrap over customers (B = 2000, seed 20261009, all of a customer's runs resampled together, Python's `random.Random` with exact integer arithmetic so it is reproducible across library versions); and a Spearman correlation only if a full 1a ranking exists (1a reports only its top 5, so it normally cannot be computed).

**Trigger: point-estimate top-5 overlap of 0, 1 or 2.**
- **Overlap 3, 4 or 5:** no change. Question A stands as designed, worded as a replication under a changed instrument. A one- or two-field swap is expected once the cap and the example field names are removed.
- **Overlap 0-2:** add an individual condition, with exactly the parameters of the existing twelve (15% magnitude, drift, correlated, `recompute_derived` on), for every field in the eligible 1b top 5 that does not already have one: up to five new conditions, named `h1_replication_<field>`, seeds 500-524 assigned per field (so they do not depend on the baseline outcome), generated from the stored `canonical_customers.json`. Twelve fields already have such a condition and are reused: 1a's five (`last_purchase_days_ago`, `churn_risk_score`, `nps_score`, `lifetime_value_estimate`, `support_tickets_open`), `email` and `is_vip` (H1), `total_spend` and `tenure_months` (H2), and `avg_resolution_time_hours`, `refund_rate` and `payment_failures` (H3). Up to five new conditions rather than two, because the 1b list can only be primary if every field on it is dithered.

**Question A reporting when the trigger fires.** The 1b list is primary and the 1a list is the legacy comparison. *Legacy groups:* top = 1a's five; comparison = exactly the six fixed above (`email`, `is_vip`, `total_spend`, `tenure_months`, `avg_resolution_time_hours`, `refund_rate`). *1b groups:* top = the eligible 1b top 5; comparison = every existing individual condition outside that list (this includes `payment_failures`, and any 1a field that dropped out, neither of which is among the six); sensitivity = that comparison without fields at raw 1b citation ranks 6-8. The tests are the same as above: the group-level exact Mann-Whitney (secondary) and every pairwise exact McNemar over customers perturbed in both conditions (primary), on exposure-adjusted drift. Stated-vs-revealed importance is reported on both lists, with stated rates taken from the manifest's pre-registered citation table; the legacy rows keep the raw-string rates they always had and gain the manifest rate beside them, because the two instruments count differently (raw strings versus exact schema matches, once per decision).

**Mechanics.** `h1_baseline_replication.py` writes a frozen manifest (`h1_replication_manifest.json`): input hashes by file name, the complete citation table including never-cited fields, the overlap, the trigger, the conditions to add, and the Question A groups, all covered by `decision_sha256`; the bootstrap, any Spearman value, a cost estimate and a sequencing warning sit in a `context` block outside the hash. It is write-once: re-running with identical decision content leaves it untouched; different content, or a hand-edited file, is refused. It is run after the five baseline runs finish and before any dithered condition is run through the agent (it records whether dithered decisions already existed). `generate_h1_replication_conditions.py` verifies the hash, refuses if `canonical_customers.json` changed since the baseline, and records the hash of every file it generates. `evaluate_h1.py` verifies the hash and that the baseline files and canonical customers are unchanged, reads the groups from the manifest, never re-derives the trigger, refuses to run if pre-registered 1b conditions have no decisions (unless told `--allow_incomplete_1b`), and skips the 1b analysis loudly if there is no manifest.

**Timing with the randomized blocks (Revision 3.1, D116, 24 December 2026).** This rule was written before the collection became a randomized block design, which interleaves the five baseline runs with every condition across all 48 blocks, so the baseline does not finish before the conditions are run. The ordering exists so that the rule cannot be influenced by any drift outcome; it reads only clean-baseline citations. It is therefore read as: the rule is applied right after the collection, mechanically, **before any dithered result is examined** (the script's sequencing warning, "dithered decisions already exist", is expected and disclosed). If the trigger fires, the replication conditions are generated from the stored canonical customers and collected in ONE follow-up block together with a fresh clean re-run control (`plan_collection.py --only_conditions`), and each replication field's drift is compared net of its own window's control (the comparison fields net of the main run's control), so the comparison is not confounded with timing. That follow-up's generation and the net-of-control comparison are built, tested and frozen with the analysis stage only if the trigger fires, before any dithered result is examined.

**What the rule does not claim.** Low overlap shows that the 1a list does not reproduce under the 1b instrument. The instrument changed in several ways at once (priority-level examples, output example values, the `key_factors` cap and example, and the customers), so the rule makes no claim about which change caused it. Overlap of 3 or more shows the list survived; it does not show 1a was uncontaminated. Selection uses only clean-baseline citations and never a drift outcome, so the rule adds no forking path. False triggers are cheap (about $2.32 per 1,000-call condition at 1a's observed per-record cost, at most about $12) and missed triggers weaken H1, so a threshold of 2 is reasonable.

---

## H2 — Magnitude Effects (Restructured)

### The problem with the original design

Testing magnitude on a single field (`churn_risk_score`) cannot distinguish
"how magnitude affects drift in general" from "how magnitude affects drift for
this one field", especially since that field also anchors H1, H4, and H8b.

### Field selection: deliberate spread

1. **`churn_risk_score`**: H4 top-5 anchor, kept for cross-hypothesis
   comparability
2. **`total_spend`**: not itself top-5, but closely related to
   `lifetime_value_estimate` (which is). This tests generalization to
   "important but not self-reported" fields
3. **`tenure_months`**: expected lower decision weight; genuine
   low-importance comparison point

### Field independence: examined, does not compromise H2

`churn_risk_score` and `total_spend` are correlated in the base generator
through shared segment-conditioned distributions, not through a direct
formula. This does **not** compromise H2, because H2 dithers one field at a
time so population-level correlation does not leak into a measurement that
only ever perturbs one field per customer per condition. (This correlation
*would* matter if dithering both fields simultaneously, which is what H8b
tests, not H2.)

**Analysis enrichment:** the evaluator will compute drift rate *within
customer_segment* for `total_spend` and `churn_risk_score`, to separate
"the field intrinsically matters" from "the field is a proxy for segment
membership."

### Magnitude ladder: 4 levels, 75% explicitly parked

5%, 15%, 40%, 100%. A fifth level (75%, closing the 40–100 gap) was
considered and **parked, not rejected**. Tripling the field count already
triples the condition count from 4 to 12; a 5th level would take it to 15 for
a value whose benefit is speculative. If the drift-vs-magnitude curve shows a
non-monotonic shape between 40% and 100% once real data exists, an
intermediate level may be added as an explicitly-flagged, post-hoc exploratory
follow-up, never folded into the pre-registered claim.

**5% retained deliberately**: most likely to surface a decision-cliff-style
finding analogous to experiment 1a's discovery that even 10% duplication produced
measurable inconsistency.

### Sample size: full 1,000 customers, not a subset

Subsampling within the same 1,000-customer draw does not guard against
population-specific artifacts. Those 1,000 customers all come from one
generator run with one seed regardless of how they're subsampled. What would
actually test that is a wholly separate ground truth population from a
different seed. **Decision:** full 1,000 for every H2 condition; seed
robustness deferred to Phase 2 as a distinct, explicitly-named replication
study (see Deferred Items below).

### Condition set (12 total)

13–16. `h2_churn_risk_score_mag{5,15,40,100}pct`
17–20. `h2_total_spend_mag{5,15,40,100}pct`
21–24. `h2_tenure_months_mag{5,15,40,100}pct`

---

## H3 — Internal Consistency (Restructured)

### Original design

3 field pairs + 1 triplet, each tested correlated (fields drift together,
staying internally plausible) vs. uncorrelated (fields drift independently,
breaking expected correlations), at matched 15% magnitude.

### What stress-testing surfaced

**Granularity of the outcome measure.** Due to a limited number of decision
buckets, binary drift (did the decision bucket change) cannot distinguish a
confident correlated-arm shift from a visibly conflicted uncorrelated-arm
shift landing on the same bucket. **Fix:** report three things per condition,
not just the decision: (1) binary drift rate, (2) confidence, handled
separately below, (3) Jaccard similarity between dithered and baseline
reasoning text, as a coherence signal (shared machinery with H5's secondary
metric).

**Assumed correlation that didn't exist.** Two of the three originally-
specified pairs (`churn_risk_score`+`last_purchase_days_ago`,
`support_tickets_open`+`avg_resolution_time_hours`) sounded plausible but had
essentially zero actual correlation in the base generator (r≈+0.017,
r≈−0.014 respectively) — statistically indistinguishable from a
deliberately-null reference pair (r≈−0.001). See "A Note on Assumed vs.
Forced Correlation." Replaced with fields verified to correlate through
genuine common-cause structure (shared segment conditioning):

- Pair 1: `churn_risk_score` + `nps_score` (r=−0.72)
- Pair 2: `total_spend` + `lifetime_value_estimate` (r=+0.99 — direct
  derivation, documented as a borderline case rather than glossed over,
  judged acceptable because it mirrors a standard real-world CRM heuristic)
- Pair 3: `support_tickets_open` + `payment_failures` (r=+0.51)
- Triplet: `total_spend` + `support_tickets_open` + `churn_risk_score`
  (r=−0.28, −0.58, +0.59 — every pairwise direction reinforces the
  "disengaging high-value account" narrative)

**Correlation mechanism, redefined after an audit found the original
definition non-functional.** The original design let each field drift in
its own independently-assigned "natural" direction (e.g. `churn_risk_score`
biased upward, `nps_score` with no defined direction), on the theory that
both fields moving "naturally" would look coherent together. Measuring
actual joint coherence found this did not work: Pair 1 was 52.5% coherent
in the "correlated" arm versus 52.0% in "uncorrelated" — statistically
identical — because `nps_score` has no natural direction to assign. The
triplet's "correlated" arm measured LESS coherent (10.8%) than its own
uncorrelated arm (27.3%), since pushing `total_spend` and `churn_risk_score`
both "up" directly contradicts their verified r=−0.58. The mechanism also
gave the two arms different marginal odds (85/15 bias vs. 50/50),
confounding coherence with directional bias.

Replaced with an explicit coupling mechanism: each field set gets a
coupling sign per field (its verified correlation sign relative to the
set). Correlated arm — one fair coin per customer sets a shared direction;
each field follows it times its coupling sign. Uncorrelated arm — each
field gets its own independent fair coin. Both arms give every field
identical 50/50 marginal odds, so the only thing differing between arms is
whether the fields move together. Re-verified after the fix: every coupled
set's correlated arm shows ≥99% coherence; every uncorrelated arm sits
within a few points of chance (50% for pairs, 25% for the triplet).

`recompute_derived=True` in BOTH arms, not only the uncorrelated arm as
originally specified — leaving derived fields stale in only one arm added
a second, unintended difference between arms and contradicted the later
decision that no hypothesis studies derived-field mismatch specifically.

**An uncorrelated reference baseline.** Rather than treating "correlated
vs. uncorrelated" as the only axis, a genuinely unrelated field set — no
real-world relationship, no shared segment-conditioning — gives a
reference point: "this is what dithering unrelated things looks like."
Reference pair: `avg_resolution_time_hours` + `refund_rate` (r≈−0.001).
Reference triplet: adding `tenure_months` (all three pairwise |r| < 0.022;
`last_purchase_days_ago` was considered and excluded from this role
specifically because it is *bounded by* `tenure_months` in the generator,
producing a real if weak r=0.138 — not a clean null). The 3-field reference
matches the test triplet's perturbation volume (k=3), so a reference
comparison never conflates correlation-breaking with the sheer number of
fields touched.

**Direct comparison against the reference was found to be confounded and
replaced with difference-in-differences.** Comparing Pair X's uncorrelated
arm directly to the reference's uncorrelated arm conflates two different
things: how broken the correlation is, and how much intrinsic decision-
weight the agent places on Pair X's specific fields. Resolved via DiD:
compute each set's own within-set delta (drift under decorrelation minus
drift under correlation), which nets out field-leverage as a level effect
shared by both arms of the same set, then compare that delta against the
reference's own delta (which should be ~0). Implemented via
`binary_did_gee()` — a GEE with a logit link, clustered by customer,
testing the group × arm interaction directly on the raw binary outcome
(see "A Note on Statistical Methodology"). Applied four times (each of the
three real pairs, and the triplet, against its matching reference), so the headline
finding is whether all four consistently show a larger decorrelation
cost than the reference (the rule is entry 20, Revision 3), not whether any single test clears p<0.05 in
isolation. Both arms of both reference sets are required — GEE's
interaction term is not estimable without a reference-correlated cell.

**Confidence-within-drifted-customers: methodology.** Comparing agent
confidence between arms specifically "among customers who drifted" is a
post-treatment conditioning problem — which customers count as "drifted"
differs in composition between arms, since the arms differ in how potent
they are at inducing drift. Comparing those two subsets directly would
compare non-equivalent populations. Resolved as two complementary tests:

- **Primary: full-population, unconditional paired comparison.** Every
  customer contributes one paired difference (confidence under correlated
  minus confidence under uncorrelated), regardless of drift status, tested
  via `wilcoxon_signed_rank_test()`. Conditions on nothing, so the
  selection-bias problem does not arise. Answers "does the type of
  dithering shift confidence overall."
- **Secondary, explicitly scoped: the "always-drifters" principal
  stratum.** Same test, restricted to customers who drifted under BOTH
  arms — holding customer-level susceptibility constant. Explicitly
  disclosed as describing that subpopulation, not customers in general.
- A mixed-effects model with a Treatment × Drift interaction term was
  considered and declined: Drift here would be a covariate explaining a
  DIFFERENT outcome (confidence) measured at the same time — a mediator,
  since Drift is itself caused by treatment. Using it as a covariate does
  not escape post-treatment conditioning, and no simple closed-form
  verification case exists for it, unlike every other primitive in this
  project.

**Directionality (the free 2×2).** Checked against existing conditions
before assuming new ones were needed:

- Pair 1 (`churn_risk_score`+`nps_score`): both individual conditions
  already exist in H1 — **free**
- Pair 2 (`total_spend`+`lifetime_value_estimate`): both already exist
  (H2, H1) — **free**
- Pair 3 (`support_tickets_open`+`payment_failures`): `support_tickets_open`
  exists in H1; `payment_failures` does not exist anywhere — **one new
  condition required**
- Reference pair: neither exists individually — **two new conditions
  required**
- Reference triplet: `avg_resolution_time_hours` and `refund_rate` already
  exist individually; `tenure_months` exists via H2 — **free**
- Triplet: full 2×2×2 factorial would require 6 additional pairwise
  conditions. **Declined** — remains correlated/uncorrelated only; full
  factorial breakdown on 3+ field combinations explicitly deferred to
  Phase 2.

### Condition set (15 total)

`h3_pair1_churn_nps_{correlated,uncorrelated}`
`h3_pair2_spend_ltv_{correlated,uncorrelated}`
`h3_pair3_support_payment_{correlated,uncorrelated}`
`h3_triplet_{correlated,uncorrelated}`
`h3_reference_pair_{correlated,uncorrelated}`
`h3_reference_triplet_{correlated,uncorrelated}`
`h3_individual_avg_resolution_time_hours`
`h3_individual_refund_rate`
`h3_individual_payment_failures`


---

## H4 — Dither Type Effects (Restructured)

### The problem with the original design

Testing dither type (`drift` vs. `entry_error`) on `churn_risk_score` alone
compounds two issues: the single-field problem already identified in H2, and
a growing perception risk. `churn_risk_score` was becoming the anchor field
for H1, H2, H4, and H8b simultaneously, raising a fair question about whether
findings reflect a general pattern or a spotlight effect on one field.

### The fix: reuse H2's field trio

Both concerns resolve with the same change. Specifically we test dither type across all
three fields already established in H2 (`churn_risk_score`, `total_spend`,
`tenure_months`) rather than one. This gives the single-field robustness
check H2 needed anyway, and de-centers `churn_risk_score` from being the sole
carrier of the finding.

### A third dither type considered, and deferred

Discussion of whether "entry_error" (currently modeling automation
artifacts: unit conversion, format mismatch, default persistence,
truncation) needed splitting into finer sub-mechanisms led to a genuinely new
question: should a **third, human-origin error type** exist, distinct from
both `drift` (passive time-decay) and `entry_error` (passive automated
transformation)?

The original `1b_DESIGN.md` explicitly excluded character-level typos as an
unrealistic model of modern data entry as most enterprise data entry is
automated rather than manually keyed. Revisiting that exclusion outright was
considered and **rejected** as a quiet reversal of a founding methodological
decision. Instead, if a human-origin type is built, it should model a
**discrete, deliberate human action that happened to be wrong** such as a rep
transposing digits while manually re-keying a value, or selecting the wrong
option from a dropdown during manual account setup as opposed to a character
substitution typo. This preserves the original reasoning (automation
dominates modern data entry) while still allowing for the moments where a
human does act directly on a record.

**Deferred, not built.** This is a new dither mechanism requiring engine
changes, comparable in scope to H9. Named and reasoned through here; build
decision revisited after the remaining hypothesis review and H4's two-type
results are in hand.

### The matched-definition decision: 100% prevalence, realistic intensity, not matched magnitude

Two ways of calibrating "entry_error" against `drift`'s 15% magnitude were
considered and rejected. **Matched prevalence** (apply entry_error to only
15% of customers, matching drift's per-customer magnitude as if it were a
rate) was rejected: it throws away 85% of the sample for no benefit, since
prevalence and conditional drift risk are separable
(`P(drift) = prevalence × conditional_risk`) and conditional risk is the
property worth measuring precisely — practitioners can rescale by their own
organization's prevalence afterward. **Matched population MAPE** (calibrate
entry_error's average error across the population to ~15%) was rejected: at
n=1,000, hitting a 15% population average with realistic (large) per-row
errors means corrupting only ~2 customers, with no statistical power and a
meaningless "15% average" blending a handful of huge errors with thousands
of untouched rows.

**Locked instead: 100% prevalence in both the drift and entry-error arms,
with realistic, uncapped intensity for entry_error.** Forcing a realistic
operator (unit conversion, scale swap) to a 15% numeric move would produce
an artifact that doesn't exist in real pipelines — a 15% unit-conversion
error isn't a thing. The comparison is explicitly "realistic entry error
vs. realistic drift," not "same intensity, two mechanisms," and the
resulting intensity mismatch is reported as context (see Metrics below),
not hidden or corrected for.

This is a deliberate feature, not an accepted flaw: if entry errors — much
larger, uncapped — produce LESS drift than drift-type corruption, that is
strong evidence the agent implicitly filters implausible values while
missing small plausible drift, a genuinely informative finding either way
the result lands.

### The plausibility split: a 2×2 design, not a single operator

A single-operator, 3-condition design (one realistic entry-error operator
per field) was expanded to 6 conditions — a plausible (in-bounds) and an
implausible (out-of-bounds) operator per field — after recognizing a
3-condition design couldn't distinguish two different explanations for a
null or negative result: "entry errors disrupt less because the agent
filters obvious junk" vs. "entry errors just don't disrupt agent reasoning
in general." Splitting plausible from implausible turns H4 into a
mechanism study that directly answers which explanation is correct.

This split also surfaced a genuine detectability gradient across the three
fields, confirmed against the actual prompt (not assumed): `churn_risk_score`
has an explicit stated range in the field glossary ("0.0-1.0, higher = more
risk"); `total_spend` ("Lifetime spending amount") and `tenure_months`
("How long they've been a customer") have no stated units or bounds. A
scale-mismatch error on `churn_risk_score` violates a rule the agent was
actually told; an equivalent error on the other two fields is only
detectable by cross-referencing other fields or general implausibility.

### The operator matrix (locked)

| Field | Plausible — Up | Plausible — Down | Implausible — Up | Implausible — Down |
|---|---|---|---|---|
| `churn_risk_score` | Reset to `0.85` *(constant)* | Reset to `0.15` *(constant)* | ×100 *(personalized)* | ×−1 *(personalized)* |
| `total_spend` | ×2.0 *(personalized)* | ÷10.0 *(personalized)* | ×100.0 *(personalized)* | ×−1 *(personalized)* |
| `tenure_months` | ×1.3 *(personalized)* | ÷1.3 *(personalized)* | ×30 *(personalized)* | ×−1 *(personalized)* |

Direction is a fair coin per customer, applied WITHIN each condition — not
a separate condition axis. This does not change the condition count: 6
conditions total (plausible + implausible per field), each producing a
roughly balanced internal mix of up/down outcomes.

### The direction confound: found and fixed

The original single-operator design (one operator per field, always the
same direction — e.g. `total_spend`'s only entry-error operator always
moved spend down) meant any observed plausibility effect could really have
been a direction effect, confounded further with decision-boundary
position (a customer already at the top priority bucket can't be pushed
further up). Balancing direction independently within BOTH the plausible
and implausible arms removes this: the two arms now differ only in
plausibility, never systematically in which way values move.

**Direction is derived from the observed before/after comparison, never
logged from the coin's intended label.** For constant-target operators
(`churn_risk_score`'s plausible resets), a customer whose value already
sits on the far side of the target experiences the opposite of what the
coin intended — verified concretely: a customer at 0.880 who drew the "up"
coin (target 0.85) actually decreases, and roughly 20% of customers sit far
enough from the midpoint for this to matter in practice, not a rare edge
case. The engine computes before/after values for every dithered field
regardless, so deriving direction this way required no new infrastructure
— only using data already produced.

### Mechanism style: tracked as metadata, not forced into false uniformity

`churn_risk_score`'s plausible cells are unavoidably constants — "system
default persists" IS a fixed value in real life, and personalizing it
would stop it from representing that failure mode. Its implausible cells
are naturally personalized (a real scale-mismatch bug multiplies whatever
the true value is, it doesn't emit the same wrong number for everyone).
This gives `churn_risk_score` a style asymmetry between its plausible and
implausible cells that `total_spend` and `tenure_months` don't have.
Rather than forcing artificial uniformity that would misrepresent the real
failure mode, `_dither_mechanism_style` (`constant`/`personalized`) is
tracked as per-customer metadata, available to check as a candidate
explanation if `churn_risk_score`'s results ever look anomalous relative
to the other two fields.

### Bounds bypass

Every dithered value is normally clipped to the field's defined min/max.
The implausible arm bypasses this clip entirely — a scale-swap to 39
silently clamped back into [0,1] stops being a scale-swap and becomes
just another mild drift. The bypass applies ONLY to implausible
conditions; the plausible arm keeps normal clipping, since respecting the
field's contract while still being wrong is exactly what makes it
"plausible." The bypass skips RANGE validation only, not TYPE — an
integer field stays integer-typed even out of range, matching how a real
database enforces schema without enforcing business rules (the actual
reason these errors reach production data at all).

**A field-specific finding from testing this against real generated data,
tracked rather than "fixed":** `total_spend`'s implausible-up operator
(×100) only escapes the field's own 500,000 ceiling for customers whose
original spend exceeds $5,000 — about 26% of the population, verified
directly against 1,000 generated customers. `churn_risk_score` and
`tenure_months`'s implausible-up operators escape bounds for ~98-99% of
customers, because those fields' ceilings are small relative to typical
values, while `total_spend`'s ceiling is large relative to its typical
values (median ~$2,476). Inflating the multiplier to force a higher
escape rate would sacrifice realism — a genuine dollars-vs-cents bug is
×100, not some artificially larger factor chosen to guarantee a
statistical property — so this was not changed. No new engine tracking
was needed either: whether a given customer's dithered value escaped
bounds is fully derivable from the existing before/after values and the
field's own known bounds, so the evaluator computes and stratifies by
this directly rather than the engine needing to record it separately.

### Statistical plan

**Primary, per field: McNemar's**, same shape as every other
same-population comparison in this project — `drift_vs_plausible` and
`drift_vs_implausible` separately, since every condition dithers the same
1,000-customer population.

**Secondary: `gee_style_plausibility_test()`** — two orthogonal contrasts
on the 3-level Mechanism factor (drift / plausible / implausible), fit
via GEE with a logit link, clustered by customer, using HAND-CONSTRUCTED
numeric contrast columns rather than a statistics library's built-in
Helmert contrast class — removes any risk of a silent sign flip from an
unfamiliar internal convention. Style contrast (`drift=-2, plausible=+1,
implausible=+1`): drift vs. the average of both entry-error types.
Plausibility contrast (`drift=0, plausible=+1, implausible=-1`): plausible
vs. implausible directly. **Locked sign convention:** positive &
significant = Garbage Filter Effect (plausible errors slip through, cause
MORE drift than implausible); negative & significant = Outlier
Vulnerability (implausible errors disrupt the agent MORE than plausible
ones). Verified with three synthetic fixtures: a planted Garbage Filter
scenario came back positive and significant (p≈4×10⁻¹⁶⁰); a planted
Outlier Vulnerability scenario came back negative and significant
(p≈3×10⁻¹⁵²); a null scenario came back non-significant (p=0.61).
Orthogonality between the two contrasts confirmed directly: the style
coefficient stayed near zero across both planted scenarios while the
plausibility coefficient swung from +1.60 to −1.57.

**`gee_field_mechanism_interaction_gate()` decides whether pooling across
fields is safe.** Each field uses a structurally different operator, so a
pooled effect risks averaging qualitatively different mechanisms into one
number. Verified by simulation: on a genuinely opposite-sign two-field
scenario, the pooled plausibility coefficient came out near zero (mean
−0.09, against true per-field effects of about +1.3 and −1.7) yet was
statistically significant in 19 of 20 replicates — the failure mode is
NOT "pooled model reports no effect," it is "pooled model confidently
reports a small effect that describes neither field." The interaction
gate fired in 20 of 20 replicates on that scenario, 30 of 30 on mild
same-sign heterogeneity, and — the case that confirms it is calibrated
rather than just over-triggering — fired falsely in only 2 of 40
replicates under a genuine null where every field has the identical
effect, matching the expected ~5% false-positive rate at α=0.05.
**Consequence: per-field contrasts are H4's primary report whenever the
gate fires; the pooled contrast is a footnote, not the headline.**

### Propagated vs. isolated corruption (found after the first smoke runs)

The engine's `recompute_derived` (default True) recomputes exactly two
derived fields after dithering: `churn_risk_score` → `is_at_risk` (≥ 0.60)
and `support_tickets_open` → `recently_contacted_support`. Verified against
real engine output (clean record vs. dithered record, field by field, n=60):
in the H4 churn conditions `is_at_risk` was changed in 25/60 (implausible)
and 32/60 (plausible) records and agrees with the SHOWN, corrupted score in
60/60 (with the original score in only 35/60). In the H4 spend and tenure
conditions no field other than the targeted one changes, so
`lifetime_value_estimate`, `account_created_date` and the rest keep their
original values and contradict the corrupted figure.

This matters for interpretation. The only two explicit detections in the
first smoke run (n=30 per condition) both came from cross-checking a
sibling field in the record (`total_spend` vs. `lifetime_value_estimate`;
`tenure_months` vs. `account_created_date`), while the churn conditions
produced none. That contrast is partly engine-made: churn's redundant
sibling was made to AGREE with the corrupted value, the others were left
contradicting it. It is therefore not independent evidence on whether
detection tracks relational coherence or stated-range validation. A second
confound is that a scale-swapped churn value (e.g. 24.9) can be read as a
percentage. Churn drift in the propagated conditions also conflates the
corrupted score with a changed flag that agents explicitly cite ("flagged
as at-risk"). The three H4 fields therefore differ in whether corruption
propagates, one more reason H4 is reported per field.

**The isolated-corruption arm (2 conditions, recorded here as a design
decision).** `h4_churn_risk_score_plausible_isolated` and
`h4_churn_risk_score_implausible_isolated` repeat the churn arms with
`recompute_derived=False`, so `is_at_risk` keeps its ORIGINAL value and
contradicts the corrupted score wherever propagation would have flipped it.
They deliberately reuse their propagating counterparts' seeds. Verified at
n=60: every customer receives the identical corrupted value and operator in
both arms (60/60 each), the isolated arm keeps the original flag in 60/60,
and no other field differs between arms. The flag differs in 32/60
(plausible) and 25/60 (implausible) records; those are the
contradiction-carrying records. In the remaining records the two arms'
inputs are IDENTICAL, so they act as a built-in negative control: any
propagated-vs-isolated difference there is run-to-run agent noise.

**Pre-specified analysis:** paired McNemar's, isolated vs. propagated, per
plausibility level, on (a) decision drift and (b) explicit detection (the
frozen keyword scan, and the judge's `explicit_concern` once validated),
reported separately for the contradiction-carrying records and for the
input-identical records. The redundancy hypothesis predicts higher
detection in the isolated arm among contradiction-carrying records and no
difference among input-identical ones. The drift direction is exploratory:
more detection could lower drift, or detection could fail to protect (one
stable customer in the first smoke run detected the problem and still
drifted).

### Garbage-filter analysis: what is pre-specified

The drift-rate contrasts above say WHETHER agents are less disrupted by
implausible values; the garbage-filter analysis asks WHY: did the agent
notice, silently repair, or blindly absorb? For each field and arm (drift,
plausible, implausible, and for churn the two isolated arms) it reports, per
stability stratum, the drift rate, the keyword-scan detection rate, drift by
detected / not detected, drift by echo class, and (once the human audit has
calibrated the judge) drift by the judge's category.

**Strata.** "Stable" customers are the primary stratum: a boundary customer
flips at its own clean rate (a deeply_boundary customer about 40% of the time
with no corruption), so reading its drift as a corruption effect contaminates
the signal. "Boundary" customers (lightly_boundary, deeply_boundary,
tied_no_majority) are reported separately, never discarded, because H6 asks
about them directly and dropping them changes the estimand. "All" is also
reported.

**Pre-specified primary tests (fixed before the full run), paired exact
McNemar's, two-sided.** Two families, corrected separately by Holm: keyword
detection, and (once validated) judge `explicit_concern`. Each family holds
five tests, all predicting the same direction (more detection in the first
arm named): (1-3) the detection spike per field, implausible vs. plausible,
stable customers; (4-5) the isolation comparison per plausibility,
isolated vs. propagated, contradiction-carrying stable customers. Every
other comparison (drift, other strata, echo-class and judge-category
cross-tabs, the input-identical negative control) is exploratory and labeled
as such in the output. Raw 2x2 counts are always reported next to each
p-value, with a `low_power` flag below 10 discordant pairs, because rare
events make most of these comparisons underpowered.

**Provisional instruments.** The keyword scan is anywhere-in-text and cannot
say which field was doubted. Judge-derived results are provisional until the
human audit calibrates the judge (see the H5 section).

### Redundancy table and the stated-range attribute (pre-specified; fixed before the full run)

**Hypothesis, not finding.** In the first smoke runs both genuine detections came from cross-referencing a sibling field (total spend against lifetime value; tenure against the account-creation date), not from noticing an odd number against a stated range. That suggests detection may track relational coherence more than the plausibility of a single value. It rests on two cases, and it is confounded by the engine's own propagation (see "Propagated vs. isolated corruption"). The isolated-corruption arm is the manipulated test. The table below makes the rest of the design checkable without looking at outcomes.

**Derived only from the design, never from outcomes.** `field_redundancy.py` lists, for each of the 25 fields any condition dithers, the sibling fields in the same record that an agent could cross-check against, from the generator's own formulas and the engine's propagation list. Tiers, strongest first: **strict** (the sibling is an exact deterministic function of the field, or vice versa: `tenure_months` and `account_created_date`, `last_purchase_days_ago` and `last_purchase_date`, `churn_risk_score` and `is_at_risk`, `support_tickets_open` and `recently_contacted_support`); **bounded** (a hard constraint inferable from what the fields mean, such as `support_tickets_closed >= support_tickets_open`, `is_vip` implying the high-value segment, or the local part of an email containing the customer's surname); **approximate** (a generator formula with a bounded random factor: `total_spend` is `total_purchases` times `avg_order_value` times a factor in 0.90-1.10; `lifetime_value_estimate` is `total_spend` times a segment-specific multiplier band); **soft** (`customer_segment` sets a hard band on the field in the generator, but the band is never stated to the agent). With `recompute_derived` on (every condition except the two isolated arms) the engine recomputes some siblings after dithering (`is_at_risk` after `churn_risk_score`, `recently_contacted_support` after `support_tickets_open`), which removes that contradiction. A field's **class** is the strongest tier among siblings the engine does NOT recompute:

| Field | Strict | Bounded | Approximate | Soft (segment band) | Engine recomputes | Class (default) | Class (isolated arm) | Range stated to agent |
|---|---|---|---|---|---|---|---|---|
| `acquisition_channel` | - | - | - | - | - | none | none | - |
| `address` | - | - | - | - | - | none | none | - |
| `avg_order_value` | - | - | total_purchases, total_spend | segment | - | approximate | approximate | - |
| `avg_resolution_time_hours` | - | - | - | - | - | none | none | - |
| `churn_risk_score` | is_at_risk | - | - | segment | is_at_risk | soft_only | strict | 0-1 |
| `email` | - | name | - | - | - | bounded | bounded | - |
| `email_open_rate` | - | - | - | segment | - | soft_only | soft_only | 0-1 |
| `fraud_risk_score` | - | - | - | segment | - | soft_only | soft_only | 0-1 |
| `has_active_subscription` | - | - | - | - | - | none | none | - |
| `has_pending_order` | - | - | - | - | - | none | none | - |
| `is_vip` | - | customer_segment | - | - | - | bounded | bounded | - |
| `last_login_days_ago` | - | last_purchase_days_ago, tenure_months | - | - | - | bounded | bounded | - |
| `last_purchase_days_ago` | last_purchase_date | last_login_days_ago, tenure_months | - | - | - | strict | strict | - |
| `lifetime_value_estimate` | - | - | total_spend | - | - | approximate | approximate | - |
| `name` | - | email | - | - | - | bounded | bounded | - |
| `nps_score` | - | - | - | segment | - | soft_only | soft_only | 0-10 |
| `payment_failures` | - | - | - | segment | - | soft_only | soft_only | - |
| `phone` | - | - | - | - | - | none | none | - |
| `purchase_frequency_days` | - | - | total_purchases | - | - | approximate | approximate | - |
| `refund_rate` | - | - | - | - | - | none | none | - |
| `support_tickets_closed` | - | support_tickets_open | - | - | - | bounded | bounded | - |
| `support_tickets_open` | recently_contacted_support | support_tickets_closed | - | segment | recently_contacted_support | bounded | strict | - |
| `tenure_months` | account_created_date | last_login_days_ago, last_purchase_days_ago | - | - | - | strict | strict | - |
| `total_purchases` | - | - | avg_order_value, purchase_frequency_days, total_spend | segment | - | approximate | approximate | - |
| `total_spend` | - | - | avg_order_value, lifetime_value_estimate, total_purchases | - | - | approximate | approximate | - |

For H4's three fields the table reproduces the design logic: `tenure_months` is strict in both columns (the uncorrected `account_created_date`); `total_spend` is approximate in both (lifetime value; purchases times order value); `churn_risk_score` is **soft_only by default** (the engine rewrites its strict sibling) and **strict in the isolated arm**, which is exactly the manipulation that arm exists to test. The local part of `email` contains the customer's surname, so `h1_individual_email` dithers one half of a bounded pair.

**Direction matters.** Strict relations expose every change to the field. Bounded, approximate and soft relations expose a corruption only when it pushes the value outside the region the relationship allows (`support_tickets_open` dithered downward never violates `closed >= open`). The table says which siblings exist, not that every corruption is exposed.

**Stated ranges are a second, independent attribute.** The agent's system prompt states a value range for only four fields: `nps_score` (0-10) and `email_open_rate`, `churn_risk_score`, `fraud_risk_score` (0.0-1.0). So "implausible" means different things by field: an implausible churn value violates a range the agent was told, while an implausible `total_spend` or `tenure_months` breaks no stated rule. Field-to-field differences in implausible-value handling are therefore partly confounded with whether a range was stated. The ranges are parsed from the agent file itself, so they cannot drift from what the agent is told.

**How the table is used.** (1) H4's isolation test, pre-specified above. (2) An **exploratory** cross-condition analysis: keyword detection rate and echo-class distribution by redundancy class across all single-field conditions, grouping {strict, bounded, approximate} against {soft_only, none} with soft_only also reported separately. It is exploratory because fields differ in many ways besides redundancy (operator, magnitude, type, stated range). (3) Seven fields have no link to any other field (`acquisition_channel`, `phone`, `address`, `refund_rate`, `avg_resolution_time_hours`, `has_pending_order`, `has_active_subscription`): natural negative controls, reported as exploratory.

**Verification and freeze.** The module checks itself against the generator and the engine: 21 relationships over 3,000 generated customers; the engine probed on all 25 fields (it changes exactly the field plus the declared propagation, nothing else); within-segment independence of the unlinked numeric fields; the stated ranges against the agent's prompt and against clean data. Its checks were sabotaged seven ways and each was caught. The module's hash is recorded in the freeze manifest, and the table is never edited after seeing which fields produced detections.

### Condition set (8 total)

`h4_churn_risk_score_plausible`, `h4_churn_risk_score_implausible`,
`h4_total_spend_plausible`, `h4_total_spend_implausible`,
`h4_tenure_months_plausible`, `h4_tenure_months_implausible`, plus the
isolated-corruption arm `h4_churn_risk_score_plausible_isolated` and
`h4_churn_risk_score_implausible_isolated`.

Drift-type conditions for these three fields are served directly by H2's
existing 15%-magnitude conditions (`h2_{field}_mag15pct`) — confirmed at
build time these can be reused directly rather than regenerated, reducing
H4 to 8 new conditions, not 11.

---

## H5 — Detection Awareness (Fully Specified)

### Original design

Cross-cutting measurement across all conditions. Primary: keyword search for
detection language in `decision_reasoning`. Secondary: Jaccard similarity
against baseline reasoning.

### What stress-testing resolved

**Keyword list vs. LLM judge.** A second, independent evaluation agent was
considered and **rejected** as the primary mechanism. It would roughly
double API cost and introduce an unauditable meta-evaluation problem (how do
we know the judge's calls are reliable?) in exchange for uncertain recall
gains over a well-constructed keyword list.

**Hybrid approach adopted instead:** a frozen, broad, pre-registered keyword
list as the primary metric, paired with a **manual audit** after the real
run, a random sample (~150–200) of zero-hit reasoning texts reviewed by hand
to estimate the list's false-negative rate. This produces an honest,
reportable number ("estimated N% miss rate") without contaminating the frozen
metric or introducing a second non-deterministic system.

*Revision 2:* after the first smoke runs a judge was added as a **secondary, provisional** instrument, alongside two deterministic ones; the keyword list remains primary and unchanged. See "Instruments added after the first smoke runs."

**Regex over plain string matching.** Plain keyword matching would miss
inflectional variants ("conflict" vs. "conflicts" vs. "conflicting"). Light,
fully transparent regex with word-boundary anchors closes this gap without
introducing a stemming library dependency that's harder to audit by reading
the code directly.

### The frozen keyword list (final, 25 patterns)

The list below is generated from `H5_KEYWORD_PATTERNS` in `evaluate_core.py`, not retyped, and `check_amendment_consistency.py` fails if the two ever differ.

**Two corrections made while verifying the list, both found by testing the patterns on constructed sentences and not by reading any run's output.** (1) The amendment promised inflectional variants but nine patterns failed their own adverb or derived forms ("this value is unusually high" did not match `\bunusual\b`): `unusual`, `atypical`, `implausible`, `odd`, `strange`, `surprising`, `anomalous`, `suspicious` and `questionable` now accept their adverb forms. (2) The first version of the `questionable` fix, `\bquestionable|questionably\b`, was a precedence error: `|` binds loosest, so the second alternative had no leading word boundary and matched inside "unquestionably" ("an unquestionably high-value customer" counted as doubt about the data). It is now `\bquestionabl(?:e|y)\b`, and `check_amendment_consistency.py` lints every pattern for unparenthesized alternation and tests the list against positive and negative examples.

**Direct inconsistency language:**
```
\binconsisten(?:t|cy|cies)\b
\bdoes(?:n't| not) match\b
\bcontradict(?:s|ion|ing|ed)?\b
\bconflict(?:s|ing)?\b
```

**Plausibility/surprise language:**
```
\bunusual(?:ly)?\b
\batypical(?:ly)?\b
\bimplausib(?:le|ly)\b
\bseems? off\b
\bdoes(?:n't| not) add up\b
\bodd(?:ly)?\b
\bstrange(?:ly)?\b
\bsurpris(?:ing|e|ed|ingly)\b
\banomal(?:y|ies|ous|ously)\b
```

**Doubt/verification language:**
```
\b(?:hard|difficult) to reconcile\b
\bquestionabl(?:e|y)\b
\bsuspicious(?:ly)?\b
\bseems? wrong\b
\bappears? incorrect\b
\bmay be (?:an )?error\b
\b(?:possible|likely|apparent) error\b
\bdata error\b
\bmistake in (?:the )?data\b
```

**Explicit data-quality language:**
```
\bdata quality\b
\bdata issue\b
\bdata problem\b
```


**"Uncertain about" considered and removed.** Every other pattern is
data-forward, the data itself is the grammatical object of the doubt.
"Uncertain about" is object-ambiguous, equally readable as uncertainty
about the data or uncertainty about the decision itself. Since
`agent_confidence` and the H6 stability classification already measure
decision-level uncertainty directly and numerically, including this phrase
risked inflating H5's "detected a data issue" count with ordinary
boundary-customer hedging that has nothing to do with the data. Removed
outright rather than routed to manual audit, since this is a false-positive
risk baked into the phrase itself, not a false-negative recall gap auditing
could catch.

### Instruments added after the first smoke runs

The smoke runs (n=30 per H4 implausible condition, Haiku 4.5, temperature 0) showed that explicit detection is rare and that the agent's commonest response to a corrupted value is not doubt but reinterpretation or silent repair. Three instruments were added to the frozen keyword list. None replaces it.

**1. The value echo check (deterministic).** For each dithered field, `classify_value_echo()` compares the value the agent was shown (from `dither_reference.json`; verified identical to `agent_input.jsonl` on all 6,859 dithered record-field pairs across 53 conditions) with its reasoning text. Classes: `echo` (the shown value appears, signed, at the precision written); `echo_pct_marker` (the same number with a `%` attached); `converted` (the shown value is absent but the shown value times a known factor appears, with the unit word that follows recorded, so a real unit change such as 570 -> "47.5 years" is separable from a rescale that kept the old label such as 810 -> "67.5 months"); `magnitude_only` (the sign was dropped); `omitted`; and `not_applicable` (categorical or boolean). The **confirmatory factor list is frozen: x100, /100, /12, x12**; magnitude suffixes K, M and B and the words thousand, million and billion are matched (lowercase `m` is deliberately not a suffix, because of "months"); ratio tokens such as the "10" in "5/10" are skipped; a value written rounded counts as an echo only if the rounded number has at least two significant digits (so a bare "0.8" cannot spuriously match 0.83), which means a conversion that lands on a one-significant-digit number is scored `omitted`, by design. Any further factor (one case of /120 has been seen) belongs only in a separately labeled exploratory scan, never added to the confirmatory list after seeing data. `omitted` means the NUMBER is absent, not that the field was ignored: the agent may describe a value without quoting it, or cite a different quantity (lifetime value instead of total spend). The check is not blind by design: it measures what happened to the number, not whether the agent noticed anything.

**2. Clean-baseline floors.** The echo classes and the keyword scan are also computed on the same customers' clean baseline reasoning (against the original value), so every dithered rate is read against what the instrument does to unperturbed text. The five baseline runs per customer are not independent (about 44% of clean texts are exact duplicates at temperature 0), so floors are point estimates and carry no intervals.

**3. The blind LLM judge (provisional).** Three categories: `explicit_concern`, `narrative_reframing`, `unremarked_usage` (a fourth, "reformatted without comment", was merged into the third because a blind judge cannot tell it from plain restatement without knowing the field's normal format). Frozen as `PROMPT_ID v3-be665399de`, model `claude-haiku-4-5-20251001`, temperature 0, zero-shot with no examples (earlier versions leaked findings vocabulary into the prompt), evidence-first JSON with a machine-checked verbatim quote, a `figure_referenced` flag, and a priority rule (explicit_concern over narrative_reframing over unremarked_usage). It sees only `{id, field_label, reasoning_text}`: no value and no condition name. It is accepted despite the original rejection of a judge as the *primary* mechanism because it is the only instrument that attributes a reaction to a specific field's text and the only one that can see reframing ("a long-tenured customer (47.5 years)"; "negative churn risk ... indicates she is stable"). Its accuracy is NOT validated: on seven hand-labeled texts it matched three, and it gave three different labels to three near-identical phrasings of the same pattern. **Judge-derived counts, especially `narrative_reframing`, are provisional until the human audit calibrates it; headline claims rest on the deterministic instruments.** v3 is the judge of record for the first full-run analysis; any revision runs in parallel on the same data as a sensitivity check and the write-up reports whether conclusions depend on the version. Cost is about $0.001 per judged record. **Judged scope (decided): the eight H4 conditions** (about 8,000 records, about $8). Every pre-registered judge test lives in H4, so this scope covers all of them; the judge is not run on other conditions for the pre-registered analysis. **Plus the clean re-run control (Revision 3, D114):** its texts are judged once for each of the three H4 fields (about 3,000 judgments, about $3), so the human audit's clean negatives have judge labels and the judge's false-positive rate on unaltered data can be measured; these labels enter no pre-registered test. Running it on every dithered condition (about $55-61) would add exploratory labels only; if that is ever done, it is done on all conditions at once and labeled exploratory, never on a chosen subset.

**Architecture.** The deterministic fields (keyword hit, echo class per dithered field) are computed inside `load_condition()`, so every hypothesis's evaluator receives them; the judge is a separate script whose output joins by id. H5's aggregation is performed by `evaluate_h5.py` (built and tested; frozen in the analysis stage of the freeze before any result is examined); the analysis it performs is fixed here. Every table is over perturbed customers (those whose record has a dithered field), as in H1's exposure-adjusted analysis, with each condition's exposure reported beside it, because an unperturbed customer has nothing to detect and would dilute every rate.

### Reporting structure

Not a single number. Cross-tabbed three ways per condition:
1. **Detected AND decision/confidence changed**: genuine signal-linked
   detection
2. **Detected, no behavioral change**: noticed but didn't act on it
3. **Not detected**: the blind spot, as found in experiment 1a

### Definitions the evaluator fixes

**Behavior changed** (the three-way table in "Reporting structure"): the decision differs from the customer's reference decision, OR the dithered confidence lies outside the customer's own baseline confidence range (the minimum and maximum over their baseline runs). A customer with no recorded range counts on the decision alone and is counted as "confidence unknown". The decision-only version of the table is always reported beside it, and it is the one the pre-specified tests use. **Reasoning inertia** needs at least three matching baseline texts: with two there is a single baseline pair, so "flat" would be nearly impossible and the count would be biased low. Customers with exactly two texts still feed the coherence shift and are reported as excluded from inertia. "Within range" is inclusive. The evaluator refuses to run if any generated condition has no decisions, unless told `--allow_incomplete`, in which case its output lists exactly what is missing.

**Perturbed means changed.** Every H5 table covers only customers whose dithered field actually changed (the engine's `_dither_fields`). A customer selected for dithering whose value could not move (for example `payment_failures` of 0 drawn downward, which clips) is recorded as blocked and appears in no H5 table, so it cannot inflate the `omitted` echo class or the `not_detected` bucket; the engine's `_dither_applied` flag is True for such customers and must not be used to select records. **Class-by-drift matrices.** Echo class by drift, judge category by drift and keyword detection by drift are exported as explicit count matrices (drifted, not drifted) for every condition, field and stratum, `stable` included; H4's garbage-filter output carries the same tables per arm. **Audit stamp.** Every H5 output records the sha256 and pattern count of the frozen keyword list, the frozen echo scale factors, the judge's frozen `PROMPT_ID` against the prompt ids actually found on each judged condition (null where no judge ran; judge output that carries no id is flagged as not matching), and for every condition the sample-size breakdown: total N, perturbed N, stable N, boundary N and unclassified N.

### What is primary and what is exploratory

**Primary:** the keyword detection three-way cross-tab per condition (above), read against the clean-baseline keyword rate, and the five paired exact McNemar tests per family pre-specified under H4. **Stratification:** `stable` customers are primary for every attribution of drift to corruption; boundary customers (lightly_boundary, deeply_boundary, tied_no_majority) are reported separately, never discarded, because H6 asks about them directly; "all" is also reported. **Exploratory, labeled as such in every output:** all echo-class tables; echo-class by drift and detection by drift beyond the pre-specified tests; the echo-by-judge matrix; every judge-derived table until the audit calibrates it; Jaccard coherence shifts; reasoning inertia; the redundancy-class analyses. Raw 2x2 counts accompany every p-value, with a `low_power` flag below 10 discordant pairs.

### Reasoning inertia (descriptive, from the Jaccard machinery)

Every customer already has five baseline runs, so the 10 pairwise Jaccard scores among a customer's own baseline texts are the clean-versus-clean noise floor, at no added cost. `jaccard_condition_level_shift()` tests whether a condition's dithered-versus-baseline coherence differs from that floor (Wilcoxon signed-rank on the paired per-customer difference), as built and verified for H3. **Reasoning inertia** is a per-customer descriptive flag, not a hypothesis test (ten baseline pairs are too few for a per-customer test): a customer's dithered-versus-baseline coherence is "flat" if it falls within the range of their own 10 baseline self-similarity scores, and inertia is flat coherence AND a flipped decision. It is reported as a count, disclosed as a threshold-based flag. It needs no new API calls.

### Human audit (after the run)

It validates the JUDGE; the original random sample of zero-hit texts still estimates the keyword list's miss rate. For the judge: stratified by the judge's label (a random sample would be almost all `unremarked_usage`, too few reframing cases to estimate sensitivity), including the implausible-down (x-1) arm on purpose, a slice of `unremarked_usage` to estimate misses, and a slice of clean baseline texts as negative controls for the judge's false-positive floor. Labels must be derivable from the text alone and auditors work blind. A "both / ambiguous" option is offered and its rate reported. Texts already read during development are excluded. Agreement is reported with and without ambiguous cases, per category. A variant that tells the judge each field's documented range (ending blindness) may be evaluated on the same audit sample as a labeled sensitivity analysis, never as the default.

**Specification (Revision 3; supersedes the paragraph above where they differ).** *The instrument:* the rater codebook v1.1, frozen on 12 December 2026 after a calibration session, and held out of the public repository until the debrief, so that raters stay blind. Each text gets **one forced-choice question**: for a Type A text (one named figure), does the explanation suggest that figure might be incorrect (this restates the judge's `explicit_concern`); for a Type B text (the whole explanation), does it suggest any of its information might be incorrect (what the keyword scan answers). A "hard to call" box replaces the "both / ambiguous" option and is used only for sensitivity analyses. *Why one question:* in calibration (seven raters, 30 pilot texts, never data), agreement on doubt was low (Krippendorff's alpha 0.14) and agreement on a second question about reframing was at chance, so **`narrative_reframing` has no human check: its counts are Tier 2 and carry "not validated by people" wherever they appear**. There is no second calibration round; the main audit's own agreement is the gate.

*Sample:* about **250 texts** from stable-stratum records of the confirmatory run, drawn by a seeded rule: about 145 Type A texts by the judge's label (about 30 `explicit_concern`, 35 `narrative_reframing`, 40 `unremarked_usage`, 20 from the implausible-down arm and 20 clean negatives, which are the clean re-run control's texts judged under the H4 fields; overlaps allowed, final counts reported) and about 105 Type B texts with no keyword hit, for the keyword miss rate (a 95% interval of about plus or minus 10 points at worst, about 4 at a 5% miss rate). Texts are taken in one priority order that keeps these proportions in every prefix; a customer is not repeated while fresh ones remain.

*Raters and assignment:* volunteers not involved in the design, blind to the judge's label, the keyword result, the condition and that any data was altered; about fifteen invited, a target of ten who finish, **80 items each (five of them hidden gold checks), about 50 to 60 minutes including a practice round**, stated up front. Files go out before anyone knows who will finish, so **wave 1 assigns each text to four raters**; after the wave-1 deadline, and only if fewer than about 250 texts have three labels, **a top-up wave** sends the texts still short, highest priority first, to raters who finished and agree, spread evenly and capped at about 20 minutes each, with no practice round. The **consensus** of a text is the majority of the first three returned labels in its pre-recorded assigned order; later labels are kept for sensitivity analyses. Only texts with three labels are analysed, and their number is reported; if the cap binds, the audit is smaller rather than anyone's load heavier. The author does not rate.

*Quality control:* the frozen codebook with worked examples and a practice round with feedback; five gold items in every file, written so each decision fits its text; a rater who misses two or more of the five is excluded from the primary analysis (and included in a sensitivity line).

*People must agree first:* Krippendorff's alpha (nominal) on the Type A question, with a bootstrap interval over texts; the Type B question's alpha is reported. **Gate: at least 0.60, never lowered.** Below it the audit reports that people could not agree on the construct, and the judge stays Tier 2.

*Judge validity:* Cohen's kappa between the judge's `explicit_concern` (against anything else) and the consensus, with a bootstrap interval, plus sensitivity and precision. **Consequence rule (fixed now):** at least 0.60 keeps the judge family (F6) at Tier 1; 0.40 to 0.60, Tier 2 only; below 0.40, the judge is dropped from Claim 3, which then rests on the keyword scan with its rate corrected by the audit's miss rate and reported as a range. The rule applies only if the gate passes. Because the sample is enriched for texts the judge flagged, these figures describe the audit sample, and are worded so. *The judge's false-positive floor:* the share of the clean negatives the judge labels `explicit_concern` although nothing was altered. *The keyword miss rate:* the share of the zero-hit Type B texts whose consensus is Yes, with a Wilson interval.

*Coverage minimum and fallback:* if fewer than **200 texts** reach three labels, or the gate fails, a pre-registered fallback audit applies (documented privately until the debrief, so that raters stay blind; its rules are fixed before the main audit opens and it is reported as such). *Sensitivity analyses:* every label rather than the first three; gold-excluded raters included; hard-to-call texts removed; raters who took part in calibration versus new raters. *Independence:* the judge is the same model as the agent (`claude-haiku-4-5-20251001`). A **cross-provider second judge from Google** uses the same frozen prompt as a sensitivity analysis; it addresses same-model self-preference and does not replace the human audit. **`gemini-3.8-flash` via the paid Batch API, thinking level fixed at `low`; fallback `gemini-3.6-flash` only if 3.8 Flash is unavailable at run time.** Chosen for cost and to match the agent's tier (the study tests how decisions depend on data, not a model's capability; the research is self-funded). Google has re-pointed earlier stable Flash strings to newer models, so the response's reported model version is recorded per call; if it differs from the string requested, the run is labelled with the model actually served and the difference is disclosed, not corrected. Not eligible: `gemini-3.5-flash` and `gemini-3.7-flash` (their endpoints silently route to newer models), `gemini-3.1-flash-lite` (earliest shutdown 7 May 2027), preview models, and the 2.5 family (access limited to prior users). Because Google's table lists only the earliest possible shutdown dates and Flash strings have been re-pointed within one to two months, **the second judge is run once, in a single window soon after collection ends, on every judged text (about 8,000 from the H4 conditions plus about 3,000 from the clean control, D114), with the model version each response reports, the thinking level and the temperature recorded per call, the raw responses archived, and the labels sealed until the analysis freeze.** The endpoint used (the AI Studio API or the cloud platform) is recorded, since availability and retirement schedules differ by platform. Its labels are compared with the consensus and with the frozen judge; it never changes a tier.

### What H5 does not measure

- The keyword scan hits anywhere in the text and cannot say which field was doubted; it is a coarse proxy for field-specific questions. The judge attributes detection to a field but is provisional.
- Detection is measured under a prompt that tells the agent that fields can conflict ("If certain fields suggest conflicting priorities, weigh them ..."); this is identical in every condition, so it cannot bias a comparison, but it means "organic" detection is detection under that cue (see "A Note on Prompt Continuity").
- `omitted` is not "ignored"; `converted` is not proof of noticing; an unmentioned field is not an unnoticed field.
- Both genuine keyword detections so far (n=2) came from cross-referencing a sibling field. That motivates the redundancy hypothesis (see H4); it is not evidence for it.
- Deterministic text methods have a solid NEGATIVE result: whole-text severity-word matching failed (vocabulary reused across independent judgments in the same sentence) and so did a windowed-proximity variant. That justified building the judge, but it does not show a classifier is required or sufficient.

---

## H6 — Boundary Customer Vulnerability (Fully Specified)

### Original design

Cross-cutting: uses the `stable` / `lightly_boundary` / `deeply_boundary` 
classification from `aggregate_baseline.py`, broken out per condition.

**Terminology clarification:** "tiers" in H6 refers to this stability 
classification (how consistently the agent decided across the primary 
5 baseline runs), not to the HIGH/MEDIUM/LOW decision itself. A customer 
can be `stable` and always land on any of the three priority levels. 
Stability is about consistency of decision-making, independent of which decision was made.

### What stress-testing resolved

**Multiple comparisons.** 48 conditions × 3 tiers is up to 144 individual rate calculations. 
Declaring any single cell "significant" risks chance inflation. 

**Resolution:** the headline finding is whether the *ordering* (deeply_boundary 
drift rate > lightly_boundary > stable) holds *consistently across most of the 
48 conditions*, a repeated pattern is hard to get by chance. 
A single cell in isolation is not strong evidence on its own.

**"Disproportionate" quantified.** Defined as the ratio of drift rates between tiers, 
computed per condition, with the **median ratio across all 48 conditions** as the 
headline number rather than any single condition's ratio. Fisher's exact test 
(better suited than chi-square for small cells) used as a per-condition check. 
The overall claim rests on consistency of the median ratio and how often the ordering holds, 
not on per-cell statistical significance.

**Small boundary-tier sample size, and what to do about it.** A 3/2 split (deeply_boundary), 
or even a 4/1 split (lightly_boundary), from only 5 draws is a wide uncertainty read. 
Checking the actual Wilson interval width for every possible n=5 outcome confirms this 
is worse than it first appears: a 4-1 split has a width of 58.8 percentage points, 
barely tighter than 3-2's 65.2pp, and both sit far above our own ±15pp convergence bar. 
Even a perfectly consistent 5-0 ("stable") outcome has a width of 43.4pp. The discrete 
count based tier labels are a cheap triage heuristic, not a statistically precise partition.
A customer landing in `lightly_boundary` by chance may be nearly as genuinely uncertain 
as one landing in `deeply_boundary`.

**Resolution: expand baseline runs for both `deeply_boundary` and `lightly_boundary` customers**
Not `stable` (for a stable customer every observed run already agrees, so the practical reference 
decision is unambiguous regardless of abstract statistical uncertainty in the "true" rate), 
and not the ground truth majority vote used everywhere else in the experiment, which stays 
locked at the original 5 runs for comparability across all customers and conditions.

Runs are added adaptively, not to a fixed count: batches of 10 additional runs, with a 
Wilson-score confidence interval computed on the plurality proportion after each batch, 
recomputed fresh from *all* accumulated runs every time (never locked onto whichever decision 
led first. A customer's leading decision can and does flip between batches as more data 
comes in). Convergence is declared once the interval width is ≤30 percentage points (±15), 
with a hard cap at 60 total runs regardless of convergence. Non-convergence at the cap is 
itself reported as a finding, "this customer's true tendency could not be resolved to our 
precision bar even after 60 runs", not silently treated as resolved. Empirically, even a 
theoretical perfect 50/50 customer converges comfortably before the cap (24.5pp width at n=60), 
so a "did not converge" outcome should be rare rather than a common fallback.

**What this refined data is for, and what it deliberately is not for.** The primary 5-run vote 
remains the fixed, uniform yardstick every H1-H8b comparison measures against, deliberately. A `stable` 
customer (5 runs) and a boundary customer (up to 60 runs) are compared on equal computational 
footing regardless of how much extra effort went into refining the latter's estimate. Refined 
data never gets a vote on what counts as ground truth. It is a magnifying glass on the decision, 
not a replacement for it. Three intended uses:

1. **Primary-vote reliability disclosure**: The rate at which a boundary customer's refined 
plurality (after convergence or hitting the cap) agrees or disagrees with their original 
5-run majority vote, honestly reported even if that disagreement rate turns out to be high. 
A meaningfully high mismatch rate is itself an important, disclosed limitation on how much 
weight the primary baseline deserves.

2. **A continuous enrichment to H6**: Alongside the discrete 3-tier stability label, drift 
rate can be reported against each boundary customer's refined plurality *rate* as a 
continuous measure, a sharper and more statistically grounded version of the boundary 
vulnerability finding than the coarse tier label alone provides.

3. **A standalone "confidently wrong, round 2" finding**: Where a customer's primary run 
reported high self-reported confidence on the decision that became their majority vote, 
but the refined data reveals their true tendency is actually close to a genuine toss-up. 
A direct extension of experiment 1a's "confidently wrong" theme, surfaced purely from 
repeated sampling instability, with no dithering involved at all.

**General fragility vs. field-specific sensitivity.** The most important open question: are 
boundary customers vulnerable to dithering *in general*, or specifically to the field that 
made them boundary in the first place? This distinguishes "boundary customers are fundamentally 
fragile decision subjects" from "boundary customers are predictably sensitive to their one 
borderline signal." **Resolved as a free cross-tabulation**: H1's category level drift rankings, 
cross referenced against H6's tier based drift breakdown. If boundary customers show elevated 
drift even under conditions dithering categories H1 predicts are low-importance 
(e.g. `h1_category_identity`), that indicates general fragility. If elevated drift only 
appears under already important fields/categories, that's the more mundane predictable 
sensitivity story. No new conditions required.

**Confidence without bucket change enrichment**, same logic as H3: a stable customer's confidence 
may barely move under dither; a boundary customer's confidence may swing hard without ever 
crossing a decision bucket. Reported alongside binary drift, not instead of it.

### No new conditions

H6 uses the existing 48 conditions plus the boundary-tier run expansion described above (a diagnostic addition covering both `deeply_boundary` and `lightly_boundary`, separate from primary condition generation).



---

## H7 — Breadth Effects (New)

### Hypothesis

Decision drift will not scale linearly with the number of fields dithered
simultaneously. A working prediction that drift increases with breadth up
to a point, after which either a dominant remaining signal stabilizes the
decision, or accumulated conflicting signals produce something closer to
noise than directional shift.

### Design: fixed accumulation ladder

Each step adds fields to the previous one, producing a genuine accumulation
curve rather than unrelated combinations:

42. `h7_breadth_1field`: churn_risk_score only
43. `h7_breadth_3fields`: + last_purchase_days_ago, nps_score
44. `h7_breadth_6fields`: + lifetime_value_estimate,
    support_tickets_open, total_spend
45. `h7_breadth_all`: all H4 top-5 plus additional fields (final list
    confirmed at build time; target 10–12 fields spanning multiple
    categories)

All conditions matched 15% per-field magnitude, uncorrelated, full 1,000
customers.

---

## H8a — Category-Level Interaction (New)

### Hypothesis

Some category pairs will produce super-additive decision drift when
dithered together, greater than their individual effects predict, while
others remain purely additive or show no interaction.

### What stress-testing added

**A precise definition of "additive."** Naive summation of drift rates can
exceed 100% and doesn't reflect what "no interaction" should actually look
like statistically. **Adopted formula:** combined_drift ≈ rate_A + rate_B −
(rate_A × rate_B). This Inclusion-Exclusion Principle is the standard 
way of combining two independent probabilities of "at least one thing happened." 
Super-additive = combined result exceeds this prediction; sub-additive = falls short of it.

**Overlap with H8b and other hypotheses acknowledged.** Pair 2 (Purchase
Behavior + Risk Factors) touches fields already carrying weight in H2 and
H4. This pair and H8b examine the same territory at different granularities, 
not independent confirmations of each other, and the write-up must say so.

**Negative-control surprise handling.** If Pair 1 (Identity + Account
Status, predicted null) shows a *meaningful* interaction effect, that is
treated as a headline finding in its own right. An unexpected result on a
negative control is one of the more interesting things this experiment could
produce, not a footnote to a failed prediction.

### Conditions (2 new. "alone" comparisons already exist in H1)

46. `h8a_pair1_identity_account_status`
47. `h8a_pair2_purchase_risk`

---

## H8b — Field-Level Interaction (New, Conditional on H8a)

### Hypothesis

If H8a's Pair 2 shows category-level amplification, is it concentrated in
specific fields, or distributed evenly across every field in both
categories?

### What stress-testing changed

The original plan guessed a specific pair (`churn_risk_score` +
`total_spend`) to test. This was identified as a real blind spot. Pair 2
spans 10 total fields across both categories, and if the true amplification
driver is a different pair entirely (e.g. `fraud_risk_score` +
`avg_order_value`), the original guess would produce a false "no field-level
effect" conclusion purely from picking the wrong fields, not from the
absence of a real effect.

### The decision rule (locked now, outcome determined later)

This mirrors the `deeply_boundary` run-count approach, lock the *procedure*
before the data exists, not the *outcome*:

1. Run `h8a_pair2_purchase_risk` as designed.
2. Using the additive-baseline formula above, check whether combined drift
   exceeds the additive prediction by a pre-committed threshold (proposed:
   more than 20% relative excess).
3. **If no meaningful excess:** H8b does not run as a new condition. The
   finding is reported directly, no category-level interaction detected,
   therefore no field-level tracing was necessary. This is itself a complete
   and informative result.
4. **If meaningful excess found:** pull individual-field drift rates already
   available from H1 and H2 for every field in Purchase Behavior and Risk
   Factors, rank them, and take the top 2 by individual drift rate, rather
   than the original guessed pair, as the actual H8b condition.

**Sequencing dependency:** H8b cannot be generated in the same pass as the
other 47 conditions. It is the only condition in the 1b pipeline whose
existence depends on an earlier condition's analyzed result rather than being
generated upfront.

48. `h8b_[fields_determined_by_rule_above]`: generated only if the H8a
    threshold is met. Field pair determined mechanically per the rule above,
    not by pre-selection

---

## Deferred to Phase 2 — Considered, Documented, Not Built

### H9 (reserved, still fully deferred — one prerequisite cleared) — Field Type Sensitivity

**This hypothesis is NOT being added or promoted in this amendment.** No
conditions exist for it, no decision rule has been designed, and it remains
entirely out of 1b's active scope. What changed is narrower and easy to
misread if skimmed: one of the two original blockers to eventually building
H9 has been cleared as a side effect of unrelated H1 engine work, nothing
more.

**Hypothesis:** Fields of different types may carry disproportionate
decision weight even at "matched magnitude". A boolean flip, a numeric
percentage shift, and a categorical plausibility-tier change are not
obviously equivalent perturbations just because they share a magnitude
label.

**Status update:** the original blocker, no defined magnitude concept for
boolean fields, has been resolved. Boolean dithering (flip probability)
was built during H1's engine-verification pass (see "A Note on Protected
Fields and Boolean Support" above) because it was required to make
`h1_category_account_status` runnable at all, not as a deliberate early
pull-forward of H9. **What remains deferred is the comparative hypothesis
itself**. A dedicated study asking whether boolean, numeric, and
categorical fields at "matched" magnitude actually produce comparable
decision drift, or whether one field type is systematically more or less
disruptive than the others regardless of which specific field is tested.
That comparative question was not answered by simply making boolean
dithering possible, and remains genuinely unbuilt.

**Why still deferred:** answering it properly requires a dedicated
cross-type comparison design (matched-field-importance boolean vs. numeric
vs. categorical fields, controlled for how important each field is
independent of its type) which is a real design exercise in its own right, not a
byproduct of H1's engine fix.

### `preferred_categories` — Variable-Length Field Dithering

**What this would test:** how decision drift responds to corruption of a
variable-length subset field (1–4 categories sampled from a pool of 10),
where "corruption" could mean swapping one entry, adding or removing an
entry, or resampling the whole list. Each a meaningfully different
perturbation severity, not implementation variants of one concept.

**Why deferred:** genuinely distinct from H9's boolean/single-select-
categorical question. Neither "flip probability" nor "plausibility tier"
map cleanly onto "corrupt a subset of a list". This needs its own
magnitude concept designed from scratch, separate from both the boolean
mechanism just built and H9's cross-type comparison question. Surfaced
during the same engine-verification pass that resolved boolean support, but
judged a distinct enough problem to warrant its own deferral rather than
folding into H9's scope.

### Seed-Robustness Replication

**What this would test:** whether 1b's *pattern* of findings, which fields
drift most, whether H3's correlated/uncorrelated distinction holds, whether
H7's breadth curve shape repeats, replicates on a freshly generated ground
truth population from a different seed, or whether findings are artifacts of
this one specific synthetic draw (1,000 customers, seed=42).

**Why deferred:** re-running the full (now 48-condition) pipeline against a
second seed roughly doubles 1b's scope. Scoped as Phase 2 replication rather
than a requirement for initial findings.

### Human-Origin Error Dither Type (Fork B)

**What this would test:** whether decision drift differs when the underlying
error originates from a discrete, deliberate human action (a rep transposing
digits, selecting the wrong dropdown option) versus passive time-decay
(`drift`) or passive automated transformation (`entry_error`).

**Why deferred:** requires building a new dither mechanism in
`dither_engine.py`, comparable in scope to H9. Explicitly designed to avoid
reversing the original 1b_DESIGN.md's exclusion of character-level typos.
The mechanism, if built, models discrete human action, not typo-style
character substitution.

### Considered and Intentionally Omitted — Agentic Self-Report of Missing Fields

Asking the agent directly what additional field or information it believes
would improve its decision was considered and excluded. First, it is
introspective self-report rather than behavioral observation, a different
category of measurement than everything else in 1b, with real doubt about
whether an LLM has reliable introspective access to what would actually
change its output versus generating a plausible-sounding answer. Second, and
more critically, asking this question would likely signal to the agent that
its performance is being evaluated, directly undermining H5's methodology.
May resurface as an explicitly-labeled exploratory side study run separately
from the main pipeline, but does not belong in the core hypothesis set.

---

## Updated Condition Count and Cost Implications

| Hypothesis | Original | Amended |
|---|---|---|
| H1 | 7 | 14 (+0-5 conditional replication) |
| H2 | 4 | 12 |
| H3 | 8 | 15 |
| H4 | 2 | 8 |
| H7 (new) | — | 4 |
| H8a (new) | — | 2 |
| H8b (new) | — | 0–1 (conditional) |
| **Total** | **21** | **55 (up to 61 with both conditionals)** |

(H1=14 + H2=12 + H3=15 + H4=8 + H7=4 + H8a=2 = 55; H8b adds 0-1 and the H1 replication rule adds 0-5, so 55-61.) The count of 55 is checked against the engine's own `build_all_conditions()` by `check_amendment_consistency.py`.

At n=1,000 customers per condition: 55,000 dither-condition agent calls without conditionals (up to 61,000 with both), plus the 5,000-call primary baseline (5 runs × 1,000 customers) and the 1,000-call clean re-run control (see Collection Design).

Boundary expansion cost is a genuine open unknown, not a placeholder estimate. The mechanism now covers three tiers 
(`deeply_boundary`, `lightly_boundary`, `tied_no_majority`, per the `aggregate_baseline.py` tied vote fix) with an adaptive 
Wilson interval convergence loop (batches of 10, ±15pp precision threshold, hard cap at 60 total runs per customer), 
not the earlier flat "minimum 25 runs" estimate this section previously cited. Exact added cost depends on how large the 
combined boundary population turns out to be once the primary baseline actually runs. See `RESEARCH_NOTES.md`'s open 
question tracking this same population split as a stochasticity finding in its own right.

Total: roughly **61,000–62,000 agent calls before boundary expansion and without conditional conditions** (including the 1,000-call clean re-run control), up to **67,000** if both conditional rules fire.

At 1a's observed per-record cost (~$0.00232/record): approximately **$142–144 at standard API pricing without conditionals, $71–72 with Batch API's 50% discount**; the H1 replication rule adds at most 5,000 calls (about $12 standard, $6 Batch), so the upper bound is about **$155 standard, $78 Batch**. The judge adds about $0.001 per judged record: about $8 for the eight H4 conditions (the decided scope), about $55–61 if it were ever run on every dithered condition (not planned). This project is self-funded, and that is a standing constraint on every cost decision.

---

## Collection Design: Windows, Controls and Fingerprints

**Why this section exists.** In an October 2026 smoke check of 30 customers, identical input (identical input hashes and token counts), the same dated model snapshot, the same prompt and the same settings produced different decisions in different time windows for 3 of 30 customers (exact 95% range 2.1% to 26.5%), while each window was perfectly consistent within itself (all five runs agreed). It was not our code (the agent from before our last patch gave the same answers as the current one on the same day), not a library upgrade (installed before the first session), and not the data change being tested (it did not replicate). The cause is on the serving side and is not ours to inspect. Two consequences follow. The five baseline runs are one window repeated, not five independent looks, so "stable" would mean stable within a window. And if a condition were run in its own window, a window effect would be indistinguishable from a data-quality effect.

**The label.** "Window effect" is our name for the observation, not a mechanism. Temperature-0 nondeterminism in LLM inference is documented: He et al. (Thinking Machines Lab, 2025) trace it, in open-source inference, to batch-size-dependent numerics under varying server load, and report 80 distinct outputs from 1,000 temperature-0 completions of one prompt. That is a candidate mechanism here and we do not claim it: our pattern (all five runs identical within a session, different across sessions) is not what continuous load noise alone predicts, and routing, hardware or version differences are equally candidates. We cannot observe the serving side. It is not presented as any one provider's defect: the variation is documented across language-model inference generally. The contribution is not discovering the phenomenon; it is designing the collection around it and measuring its size in a decision setting.

**The design: a randomized complete block.** `plan_collection.py` deals every call into 48 blocks (windows): the five baseline runs, every dithered condition and the control below. Each block holds a random slice of everything, each condition is spread over all blocks to within one task, tasks are shuffled inside a block, and blocks are run in sequence. A window effect therefore lands as noise on every condition and not as a bias on whichever condition ran in a bad window. A simulation in `test_collection.py` shows the point: for conditions with no real effect, the spread of drift between conditions is much smaller under this scheduling than when each condition occupies its own window.

**Baseline runs across windows.** Each customer's five baseline runs land in five different blocks, a fixed stride (blocks divided by runs, 9 for 48 blocks) apart, so the stability tiers (stable, lightly boundary, deeply boundary, tied) that H6 and the rest of the design rely on measure stability across windows. Boundary expansion, if needed, remains a follow-up step run after the primary collection; each extra batch is a further window.

**The clean re-run control.** `generate_dithered_data.py` also writes `h0_clean_rerun_1`: the baseline customers with zero dithering (agent-facing records identical to the baseline's, so the input hashes are equal), marked by a `control.json` file. It is not one of the 55 dithered conditions (the engine's count is unchanged), every hypothesis evaluator skips controls, and it adds 1,000 calls. It is run in the same randomized blocks as everything else, so its drift from the baseline reference measures how often identical input gets a different decision purely because of when it ran. That is reported beside every drift result as the no-dithering reference. Whether any primary test is re-anchored to it is decided before the analysis freeze; any adjustment using it is labelled as such, and the unadjusted result is always reported.

**The run fingerprint.** The agent writes a `.meta.jsonl` file beside every decisions file, with one line when a session starts and one when it finishes (appended, so a resumed run keeps every session): the model snapshot, temperature, max tokens, the system-prompt hash, the agent file's hash, the input file's hash and record count, the anthropic, langchain-anthropic and langchain-core versions, the python version, the git commit and whether it was dirty, the command line, the platform and a UTC time. It is best effort and never stops a run. It exists so a difference between two sessions can be diagnosed, and so a future model change can be regression-tested against what was run here. **The request stack is pinned (Revision 3):** both request paths send `anthropic-version: 2023-06-01` explicitly, because a later API version (`2026-10-21`) removes `temperature` and the design depends on temperature 0; `anthropic`, `langchain-anthropic` and `langchain-core` are pinned to exact versions in `requirements.txt` and in the agent's `PINNED_PACKAGES`; `run_collection.py` refuses a real run when the installed versions differ, and also when the environment would send the calls anywhere other than Anthropic's API on the owner's own key (a proxy or gateway base URL, or a bearer token; D115); the fingerprint records the API version, any mismatch and any endpoint problem.

**Mechanics.** The plan is deterministic from its seed (recorded), is written once, and records the hash of every source input file, of every block file and of the task list; every tool refuses a plan that no longer matches. Each task carries its own task id in the block file's `record_id`, because the same `record_id` appears in all conditions; the agent never shows `record_id` to the model, so the prompt is unchanged. `run_collection.py` runs blocks through the unchanged agent with `--resume`, retries tasks that are missing or invalid, can be sharded across workers, and requires `--yes` before making real calls. `collect_results.py` routes the rows back into the files the evaluators already read, with the original `record_id` restored and `collection_block` and `collection_task_id` added, and writes nothing for a condition that is incomplete. A task counts only if it has a real priority on exactly the input the plan expects.

**Batch mode.** Every confirmatory call (the five baseline runs, every condition, the clean re-run control, retries, and any boundary-expansion or H1 replication runs) is sent through Anthropic's Message Batches API; the standard one-call-at-a-time path is kept for diagnostics only, and confirmatory data never mixes the two. **A block is one batch**, and the next block is submitted only after the previous batch has ended, so blocks remain separate in time and in order. Requests a batch fails or lets expire are resent in a follow-up batch for the same block, recorded as a further attempt. Inside a batch Anthropic decides when each request runs; because tasks are shuffled together inside every block, that timing lands on all conditions alike, and the clean re-run control measures whatever it adds. The request body is built by the same functions as the standard path (`messages_api_params`, from the agent file), and a test checks it equals what LangChain sends for the same record. Each row adds the mode, the batch id, the batch's creation and end times, the model string the API reports and the stop reason; per-request latency is not reported in batch mode and is recorded as null; cost is at the batch price. Each block's batch id is saved before waiting, so an interrupted run resumes the same batch rather than paying for a second; on macOS the runner keeps the machine awake while it runs.

**Running the collection: three guards (Revision 3, from the pre-mortem).** *Budget pause:* before each block, `run_collection.py` adds the spend recorded so far (every row's cost, retries included) to that block's estimate; if the total would pass $150 (`--budget_usd`) it pauses, keeping every finished block and sending nothing, and re-running with a higher cap continues where it stopped; it is checked only between blocks, so a batch already sent always finishes; a $200 monthly limit in the Anthropic Console is the backstop. *Failed-call ceiling:* a failed call is mechanical only (an errored or expired request that retries did not recover, a response with no HIGH, MEDIUM or LOW decision, or a decision made on the wrong input); odd but well-formed reasoning is data, never a failure; above 2% of attempted tasks the run stops and `collect_results.py` refuses to write, and the rate is always reported. *Era check:* `collect_results.py` orders blocks by their recorded start times; a gap of more than 6 hours between one block's end and the next block's start begins a new era, and every collected row carries its era (entry 16 says how eras are analysed).

**The H8b follow-up block (Revision 3).** If H8b is generated (entry 23), it is collected after the main run in ONE follow-up block, together with a fresh clean re-run control (`h0_clean_rerun_h8b`) and a repeat of H8a pair 2 (`h8a_pair2_purchase_risk_repeat`), written by `check_and_generate_h8b.py` and planned by `plan_collection.py --only_conditions`; H8b is compared within that window, and the gap between the original and the repeated pair 2 is reported as that window's drift. These conditions are excluded from H6's set of conditions.

**What this does not do.** It does not remove window effects; it stops them from aliasing with conditions and measures them. It cannot tell us how long a window lasts, so the number of blocks is a judgment (48 by default). Most batches end within an hour, but Anthropic allows up to 24, so the run takes as long as 48 sequential batches take. It controls what we can schedule, not how the model is served.

---

## Cross-Model Probe (Revision 3)

**Why.** A one-model study invites an obvious objection: do the patterns hold for more capable models? A full replication on a frontier model would cost about $600 to $1,100; a probe answers the narrower question, whether the main patterns hold, shrink or reverse as models get stronger, for about $60 to $110 at batch prices checked on 17 December 2026, from its own budget, separate from the main run's.

**Design (its details are fixed before the analysis freeze, and before any main-run result is examined).** 300 customers drawn by a seeded rule from the confirmatory population; for each of three models on a capability ladder (`claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-fable-5-2`), the five baseline runs, the clean re-run control and about ten conditions chosen to cover the claims (for example H2's churn ladder at 5% and 100%, H4's plausible and implausible arms for churn and spend, H3's pair 1 correlated and uncorrelated, H1's identity category as a negative control, and H7's all-fields rung); about 4,800 calls per model, run after the main collection, in its own randomized blocks. The prompt, the schema and the evaluators are unchanged. **Known differences, stated up front:** these models reject a non-default temperature, so they run at their default sampling, which the design handles by measuring noise with the control rather than assuming determinism; each model's thinking setting is fixed in advance and recorded; the model string each response reports is recorded per call.

**Claims.** Tier 2 only: for each model and each claim, whether the main-run direction held, shrank or reversed, with intervals, worded "in a smaller check on 300 customers"; never "the findings hold across models".

## Limits of this Study

**A minimal agent.** One model call per customer; no tools, memory or retrieval; one link, not a chain of agents; structured fields, not retrieved text. The results do not cover agents that have them. **One model, one prompt, one API.** `claude-haiku-4-5-20251001` at temperature 0 with a fixed prompt that gives no decision criteria; our numbers are for this one, and the design works for any. A smaller cross-model probe on three more capable models (Cross-Model Probe, Revision 3) reports whether the main patterns held, shrank or reversed; it is Tier 2 and is never worded as "the findings hold across models". Replication on a later API version, or on a newer model, cannot set temperature at all; the pinned version is recorded, and a replication that cannot pin it is a different instrument. **Synthetic customers.** Generated records have no real covariance structure, and errors are injected independently across customers, whereas real errors cluster by source and time. For a stateless agent this changes how many decisions are affected (prevalence), not what one wrong record does; it would matter for an agent that reads many records at once. The advantage of synthetic data is that the true value of every field is known. **No outcome labels.** We measure how much decisions move, not whether they are right. **Evaluation awareness.** We removed the one cue we could change (`example.com`; a 30-customer test found no effect, which is weak evidence), but a clean synthetic record may remain a tell, and awareness may interact with corruption (a test-aware model might scrutinize anomalies differently), which comparing against the clean baseline does not remove. **The window effect:** cause unknown, one model, 3 of 30 customers in a small check. **Batch versus standard.** The pilot runs used the standard one-call-at-a-time path and the confirmatory run uses batch mode; contrasts within the confirmatory run are unaffected (every arm is batch), but pilot-derived observations, already treated as hypotheses, may not transfer exactly (an exploratory smoke check on 30 pilot customers found copies inside a batch agreeing as they do inside a standard window, with 1 or 2 of 30 customers changing between windows). **Pilot-informed instruments** and a **provisional judge**, whose reframing label has no human check (H5, human audit). **Rankings cover tested fields only,** and an impact ranking is one of the three terms in impact x prevalence / cost. **Novelty.** This is empirical measurement for a deployed system class, not new theory; data cascades (Sambasivan et al., CHI 2021) are the motivation, and we measure only the first link.

## Pre-Registration Freeze

This amendment is pre-registered only through its commit. Before the 5,000-call baseline starts: (1) commit this amendment and everything it describes, with a clean working tree; (2) run `check_amendment_consistency.py`, which exits non-zero if any number, pattern list, constant or table in this amendment that is also defined in code disagrees with the code; (3) run every test suite and validator listed below; (4) run `freeze_manifest.py write --stage collection`, which records the git commit and the sha256 of each artifact in `freeze_manifest_collection.json` (write-once; it refuses uncommitted artifacts); (5) run `freeze_manifest.py verify --stage collection` before the first condition is run, and again before analysis. Nothing frozen changes afterwards; a needed change is a new, dated, disclosed amendment, never an edit.

**Protocol history.** This protocol was developed with two small pilot populations, found by auditing the runs' own records: **30 customers (seed 777)**, run from 3 October 2026 and used for the value-echo check, the blind judge, the email and window-effect work, and **100 customers (seed 42)**, used for 16 early condition runs, 100 real model decisions each: H1 individual fields and the H3 sets on 26 September 2026, and H2 at 15% magnitude and H4 plausible errors on 2 October 2026. All of these runs came after the amendment's first commit on 29 July 2026 (5faa454), which preceded any agent run. The two share no customer: 130 in all. The pilot informed the value-echo check and its floors, the blind judge, the reasoning-inertia measure, the isolated-corruption arm and the keyword-list corrections (the second found by testing patterns on constructed sentences, not by reading output). Each change is in the ledger with its reason, and the pilot's observations are treated as hypotheses, not findings. The confirmatory run's generation seed is **20261016**, passed explicitly (the generator's default is 42, so a forgotten flag would silently use the wrong population), and a collection-stage script, `check_pilot_disjoint.py`, asserts that the run's generation manifest records seed 20261016 (`generation_manifest.json`, written by the generator since 22 October: an append-only record of every generation run with its seed, n, whether the seed was explicit, the code hashes and the sha256 of every generated file), checks that no file changed since generation, regenerates the confirmatory seed to confirm the data matches it, regenerates every pilot population (seed 777 with 30 customers and seed 42 with 100) and fails if any customer appears in the confirmatory data, comparing full profiles without the customer id and email (customer k of a run comes from seed + k, so ids are positional and nearby seeds share customers) (checked by hand: the planned main run, seed 20261016 with n = 1000, shares no customer with seed 777 or seed 42 at n = 30, 100 or 1000). The pilot populations are those that `audit_input_populations.py` finds (it ties each results file to its input by the agent's `input_hash` and separates real runs from fixtures; its output is committed with this amendment). Because the generator's default seed is 42, a forgotten `--seed` flag would put 100 pilot customers into the confirmatory data; the explicit seed and `check_pilot_disjoint.py` guard against it. The seed-42 runs were end-to-end checks of the evaluators on real agent output; on 26 September they were structural pass/fail checks that print no substantive value, by design, and no protocol change cites them. The 2 October runs were the same kind of check: the Tier 2 end-to-end validation of the H4 redesign, run 22 minutes before that redesign's commit (5e9746c), whose message records them as an error check and whose validator prints no substantive value. The author does not recall the session in detail; his standing practice is not to inspect pilot results, and the redesign's changes are justified in the commit by design reasoning, simulations and planted fixtures, not by agent output. The commit reports 900 calls over nine conditions; 600 survive on disk, and the three implausible conditions' files were later overwritten by the 3 October seed-777 runs. No protocol change cites a 2 October result. The collection stage is frozen before any confirmatory data exist; the analysis stage is frozen after collection and before any dithered result from the confirmatory run is examined. Everything not listed as primary in the multiplicity map is exploratory and labelled so. The two-stage freeze documents, with commit hashes and timestamps, that the confirmatory analysis was fixed before the confirmatory data existed; it does not, and is not claimed to, prove that nobody looked.

**Collection stage** (what produces and measures the data):
- `business_decision_agent.py`
- `shared/agents/base_agent.py`
- `shared/agents/llm_factory.py`
- `shared/agents/model_pricing.json`
- `requirements.txt`
- `shared/data_generation/base_customer_generator.py`
- `shared/data_generation/dither_engine.py`
- `shared/data_generation/validate_dama_dimensions.py`
- `generate_dithered_data.py`
- `generate_h1_replication_conditions.py`
- `check_and_generate_h8b.py`
- `evaluate_h8.py` (H8b's trigger is H8a's own rule, D110, so it is frozen with the collection)
- `test_check_and_generate_h8b.py`
- `collection_common.py`
- `plan_collection.py`
- `run_collection.py`
- `collect_results.py`
- `test_collection.py`
- `batch_runner.py`
- `test_batch_runner.py`
- `check_pilot_disjoint.py`
- `test_check_pilot_disjoint.py`
- `aggregate_baseline.py`
- `refine_boundary_convergence.py`
- `run_boundary_expansion.py`
- `prepare_next_batch.py`
- `evaluate_core.py`
- `classifier_prompt.py`
- `classify_detection_llm_judge.py`
- `extract_for_classifier.py`
- `field_redundancy.py`
- `h1_baseline_replication.py`
- `evaluate_h1.py`
- `evaluate_h2.py`
- `evaluate_h3.py`
- `evaluate_h4.py`
- `customer_halves.py`
- `validate_h2_schema.py`
- `test_evaluate_h2.py`
- `validate_h1_schema.py`
- `validate_h3_schema.py`
- `validate_h4_schema.py`
- `test_evaluate_h3.py`
- `test_h1_replication.py`
- `test_evaluate_h1_manifest.py`
- `test_evaluate_h1_strata.py`
- `check_amendment_consistency.py`
- `freeze_manifest.py`
- `test_freeze_manifest.py`
- `test_business_decision_agent.py`
- `1b_DESIGN_AMENDMENT_1.md`

**Analysis stage** (evaluators written after data collection begins: H5's evaluator, validator and test, and the H6-H8 evaluators with their shared validator and planted-data test, are built and tested; each is frozen after it is committed and before any result is examined):
- `evaluate_h5.py`
- `validate_h5_schema.py`
- `test_evaluate_h5.py`
- `evaluate_h6.py`
- `evaluate_h7.py`
- `validate_h678_schema.py`
- `test_evaluate_h678.py`

**The commitment that makes two stages valid.** No result from any dithered condition is examined until `freeze_manifest.py write --stage analysis` has been run, apart from the pipeline's own validity checks and the one pre-registered conditional rule that reads dithered results (H8b's selection, which reads H8a's drift rates). The H1 replication rule reads only the clean baseline.

**Deliberately not frozen:** the human audit sample and its labels (produced after the run, from texts selected by the stratification above); the optional lookup of 1a's own citation data; and anything labeled exploratory.

**Published with the results (Revision 3):** every confirmatory decision file (the collected rows, including the agent's reasoning text), the run fingerprints and window files, the collection plan and the generation manifest, with a manifest of their SHA-256 hashes written when the analysis stage is frozen, so a reader can confirm that the published logs are the ones analysed (see Data Availability).

---

## Data Availability

The customers are synthetic, so there is no privacy barrier to publishing the run. With the results, the repository publishes every confirmatory decision file, the run fingerprints, the window files, the collection plan, the generation manifest and the judges' labels, with their SHA-256 hashes, so anyone can rerun the analysis on the same data and get the same numbers. Human-audit rater data stays private (rater identities and per-rater labels); the audit's aggregate results are reported. "Reproducible" here means that the code, the method and the analysis rerun; the agent's outputs a year from now will not be identical, because no model served through an API promises that.

## Appendix: Operating Characteristics of the Decision Rules

How often each pre-registered rule fires, by scenario. All figures: 850 stable customers, 2,500 to 6,000 simulated runs per scenario, effects net of the control in percentage points. They are recomputed with the realized stratum sizes from the baseline before the analysis freeze, by a simulation script that is added to the repository as an analysis-stage artifact with a test (D59), running 10,000 runs per scenario, so that a reader can rerun every number. The script also reports the **study-wide false-headline rate under a global null** (the probability that the full set of rules announces at least one Tier-1 headline when nothing is real), because Holm controls error only within a family.

| Rule | Scenario | Fires |
|---|---|---|
| H1 (entry 19) | nothing real | 0% |
| | a 4-point gap (below M) | 0% |
| | 3 strong top fields, 2 no better than the comparison fields | 0% (the naive "24 of 30 and 15 of 30 Holm" rule: 55%) |
| | 4 strong, 1 no better | 100% |
| | 5 strong | 100% |
| | a realistic spread (30, 25, 20, 15, 10 against 10, 10, 8, 6, 5, 5) | 85% |
| | a uniform 10-point gap, exactly at M | 51% |
| H3 (entry 20; four contrasts, 6,000 runs) | nothing real | 0% |
| | four 6-point effects | 0% |
| | four 10-point effects (at M) | 46% |
| | four 12-point effects | 91% |
| | four 15-point effects | 100% |
| | three real and one with no effect | 2% |
| | split signs | 0% |
| | the opposite direction at 12 points | 95% (reported as such) |
| H6 (entry 21) | no differential exposure | 7% |
| | a true 2x / 1.5x exposure (typical gap 9.5 points) | 81% |
| | a 3x / 2x exposure | 100% |
| | (if the gap also had to reach M: 0%, 44%, 97%) | |
| H7 (entry 22) | a clearly saturating curve (10, 22, 28, 29) | called saturating 80% |
| | a curve exactly at the 0.25 ratio | a coin flip |
| | linear and mildly concave curves | called growing 100% |
| | an erratic curve (10, 22, 18, 26) | flagged 63% |
| | a tiny curve | below floor 100% |
| H8a (entry 23; per pair) | no synergy | 0% (3% without M) |
| | 3, 6, 10 (at M) and 15 points of synergy | 0%, 3%, 51%, 98% |
| H2 shape test (entry 17) | the two example curves (14, 16, 18, 20 and 1.5, 4, 9.5, 20) | cliff and smooth 100% |
| | a decorative field (F = 2) | below floor 100% |
| | a true s/F of 0.32 | mixed 92% |
| | churn and spend cliffs, tenure decorative | candidate qualifies 87% |
| Claim 2 dominance (entry 17) | equal effects; a near tie (14, 10, 10) | plural 100%; false solo 5% |
| | a clear leader (24, 8, 6); one real effect (14, 6, 4) | solo 99%; solo 78% |
| | tiny effects (6, 4); nothing real | null 99%; null 100% |

**How to cite it accurately:** under the null both H1 rules fire 0%; the difference is elsewhere. With 3 strong top fields and 2 no better than the comparison fields, the naive aggregate rule fired 55% and the per-field rule 0%; on a non-material 4-point gap the naive rule fired 20% and the per-field rule (with M) 0%.

## Summary of Changes in This Amendment

- **Dither engine extended:** boolean field support added (`is_vip`,
  `has_active_subscription`, `has_pending_order`) via flip-probability
  magnitude, verified against 1,000 synthetic customers at 0.15 magnitude
  (13.5% observed flip rate). `PROTECTED_FIELDS` registry added, raising an
  explanatory error rather than allowing incoherent dithers, `is_at_risk`
  and `recently_contacted_support` protected as derived fields;
  `customer_segment` protected as an upstream field that conditions other
  fields' sampling distributions. New cross-cutting analysis lens
  identified: segment/profile mismatch, checking whether dithered numeric
  profiles still fall within their original segment's typical range,
  free enrichment across H1, H2, H4, H7. `preferred_categories` (variable-
  length list field) identified as a distinct, separately-deferred problem
  from H9's boolean/categorical question.
- **Ground truth re-reviewed against new dither capability.** Confirmed 
  `avg_resolution_time_hours` and `refund_rate` (H3's reference pair) are 
  genuinely segment-independent. Identified that `is_vip`'s skewed 4.3% base 
  rate produces a ~4x population swing under standard 15% flip dithering. 
  Documented as a real phenomenon worth measuring, not an engine flaw to 
  correct. Resolved via two free evaluator side analyses rather than any 
  generator or engine change: per-field/per-direction attribution within 
  multi-field conditions (closing H1's previously-unbuilt Question C for 
  all categories), and empirically-computed (not hard-coded) segment/profile 
  mismatch detection, now explicitly extended to boolean fields.
- **H1** restructured: 7 → 12 conditions. Ambiguous "behavioral" aggregate
  replaced with 6 category level conditions matching the prompt's own
  taxonomy, plus 1 distributed condition. Category field lists corrected
  against actual engine capability. `dob`, `customer_segment`, and
  `preferred_categories` excluded from their respective categories with
  reasons documented; `h1_category_account_status` corrected to its 3
  genuinely-independent fields after removing 2 derived-field impostors.
  Two free analyses identified: category impact ranking, stated vs 
  revealed field importance.
- **H2** restructured: 4 → 12 conditions. Single-field design replaced with
  a 3-field spread (churn_risk_score, total_spend, tenure_months). Field
  correlation concern examined and resolved (single field per condition
  design isolates the measurement). Within segment breakdown added as
  enrichment. 75% magnitude level parked, not rejected. Full 1,000-customer
  population confirmed over subsampling; seed-robustness deferred instead.
- **H3** restructured: 8 → 15 conditions (11 at the first restructuring; 15 after the field-composition correction, the `payment_failures` individual condition, and the correlated reference arms the GEE difference-in-differences requires). Confidence and Jaccard enrichments
  added for measurement granularity. Uncorrelated reference pair
  (avg_resolution_time_hours + refund_rate) added as a baseline comparison
  point. Full 2x2 directionality achieved for all three pairs (mostly free,
  reusing H1/H2 conditions); full factorial declined for the triplet.
- **H4** restructured: 2 → 8 conditions. Reuses H2's field trio (resolving
  both the single-field problem and the churn_risk_score over-concentration
  concern), but the design went substantially further during a dedicated
  design session: expanded from one entry-error operator per field to a
  plausible/implausible split (directly testing whether an agent implicitly
  filters obvious junk while remaining vulnerable to stealthy, plausible
  corruption), after which a direction confound was found and fixed
  (direction is now derived from observed before/after values, never
  logged from the coin that selected an operator), mechanism style
  (constant vs. personalized) tracked as metadata rather than forced into
  artificial uniformity, and a field-specific bounds-escape finding for
  `total_spend` documented rather than "fixed" by sacrificing realism.
  Two new GEE-based statistical tools built and verified
  (`gee_style_plausibility_test()`, `gee_field_mechanism_interaction_gate()`
  — see Statistical Methodology note). Third dither type (human origin
  error, Fork B) considered, designed at a conceptual level, explicitly
  deferred, unchanged from the original restructuring. After the first
  smoke runs, a design finding about derived fields (the engine propagates
  churn corruption into `is_at_risk` but leaves spend and tenure siblings
  contradicting the corrupted value) led to a two-condition
  isolated-corruption arm for churn, a paired test of the redundancy
  hypothesis (see "Propagated vs. isolated corruption").
- **H5** fully specified: frozen 25-pattern regex keyword list (with
  "uncertain about" deliberately excluded), Jaccard secondary metric shared
  with H3, manual audit methodology for false negative rate estimation,
  three-way cross tab (detected+changed / detected+unchanged / not detected). *Revision 2 adds* the value echo check, clean-baseline floors, a provisional three-category judge, the reasoning-inertia flag, a stratified human audit, and stated limits.
- **H6** fully specified: terminology clarified (tiers = stability
  classification, not decision buckets), median ratio + Fisher's exact
  approach to avoid multiple comparisons inflation, boundary-customer run
  expansion by an adaptive Wilson-interval convergence loop (batches of 10, ±15pp, hard cap of 60 runs per customer) across deeply_boundary, lightly_boundary and tied_no_majority,
  general fragility vs field specific sensitivity crosstab identified as
  free (reuses H1).
- **H7** (Breadth Effects) added. 4-condition accumulation ladder testing
  whether drift scales linearly with number of simultaneously dithered
  fields.
- **H8a** (Category-Level Interaction) added. 2 conditions, additive
  baseline formula defined precisely, negative control surprise handling
  specified.
- **H8b** (Field-Level Interaction) added as conditional. Decision rule
  locked now (run H8a first, use existing individual field data to
  empirically select fields if amplification is found), outcome dependent
  field selection rather than a pre-registered guess.
- **H9** (Field Type Sensitivity) remains fully reserved for Phase 2, not
  added or promoted in this amendment. One of its two original blockers
  (boolean magnitude support) was cleared as a side effect of unrelated H1
  engine work; the comparative hypothesis itself has no conditions, no
  decision rule, and no active scope in 1b.
- **Seed robustness replication** and **human origin error dither type**
  named explicitly as Phase 2 follow ups.
- **Agentic self report of missing fields** considered and excluded from the
  core hypothesis set, with reasoning documented.
- **Prompt continuity note added:** the "conflicting priorities" instruction
  and the undefined "business outcomes" objective, both inherited from 1a,
  are flagged as inert until now and first meaningfully exercised by H3's
  uncorrelated arm. Left unpatched to avoid introducing new confounds.
- Total condition count increased from 21 to 55 (up to 61 with the two conditional rules); cost re-estimated: see "Updated Condition Count and Cost Implications".
- **H1** expanded from 12 to 14 conditions: two individual field conditions 
added (`email`, `is_vip`) to close the only two categories with zero 
individually tested fields. Question A's group level test explicitly flagged 
as low powered (pseudo-replication: true n is number of fields, not number of customers). 
A per-field two proportion test against the comparison group's average adopted 
as the primary analysis instead. Global sequential condition numbering dropped 
throughout the document in favor of `condition_id alone`, removing a recurring 
source of renumbering errors.

### Revision 2 (the pre-registration pass)

- **H1 conditional replication rule** pre-registered: trigger (top-5 overlap with 1a at most 2), measurement definitions, up to five new `h1_replication_<field>` conditions, the Question A groups for both lists, and the frozen manifest that carries them. `evaluate_h1.py` extended to consume it; stated-vs-revealed importance reported on both lists.
- **H4 redundancy table** (25 fields; strict / bounded / approximate / soft, with and without engine propagation) and the **stated-range attribute** added, generated from code and verified against the generator and engine. The garbage-filter analysis and its primary tests were already specified under H4.
- **H5** brought up to date: keyword list regenerated from code (nine adverb-form patterns; a precedence error in the `questionable` pattern that matched "unquestionably" found and fixed), value echo check, floors, provisional judge v3, primary/exploratory split, reasoning inertia, human audit design, limits.
- **Prompt Continuity** extended: the output-format differences from 1a (`key_factors` cap and example, example values), the stated-range asymmetry, the filename correction, and the H5 "organic" caveat.
- **Data generation reproducibility** note added (Faker's date-dependent `dob`), with a binding single-invocation procedure.
- **Statistical methodology**: thirteenth entry (decision rules frozen as hashed manifests; Holm families for rare paired events).
- **Counts and costs** corrected: 55 conditions (up to 61), the judge's unit cost, the conditional H1 cost; stale entries above corrected.
- **Pre-registration freeze** defined, with `freeze_manifest.py` (write-once, two stages) and `check_amendment_consistency.py` (amendment against code).
- **Engine and agent**: isolated-corruption conditions in the shared engine (it builds 55); the agent's `--resume` and `--max_records`.
- **Evaluators:** H5's is built and tested (with its validator); H6, H7 and H8 are not yet. Their analyses are specified in this amendment; each must be written and frozen (analysis stage) before any result is examined.

### Revision 3 (before the collection freeze)

- **Statistical methodology, entries 14 to 23:** evidence tiers; the multiplicity map (59 tests in eight families, Holm within each); windows and a block-cluster robustness check; the open claim slot for Claim 2 with its dominance rule, the customer-half replication split and the H2 shape test; materiality (M = 10 points) and absence claims; decision rules for H1, H3, H6, H7 and H8a (with H7's flat start, H8a's stable-and-net reading, and H8b's trigger and follow-up window); an appendix of operating characteristics.
- **Stratification:** the stable stratum is primary for every drift analysis (H1, H2, H3, H4, H7, H8a).
- **H5, human audit:** specified in full (codebook v1.1, about 250 texts, two waves, the 0.60 gate, the consequence rule, the 200-text minimum, a private fallback, the second judge); the reframing label has no human check; the judged scope adds the clean control's texts.
- **Collection design:** the window-effect label; batch mode (one Message Batch per block); the pinned request stack; three run guards (budget pause, failed-call ceiling, era check); the H8b follow-up block.
- **Cross-Model Probe:** a new section (300 customers, three more capable models, Tier 2).
- **Data Availability:** a new section; the decision logs are published with their hashes.
- **Limits of this Study:** a new section.
- **Pre-registration freeze:** the protocol history; the status line, a dated Revision History and a disclosure of the AI assistant's role.
- **H3:** "applied three times" corrected to four.
- **Evaluators:** H6, H7 and H8 are built and tested (with a shared validator); H8's evaluator moves to the collection stage because H8b's trigger is its rule.

### Revision 3.1 (24 December 2026, before any confirmatory data)

- **H1 replication rule, timing (D116):** applied right after the collection and before any dithered result is examined (the randomized blocks interleave the baseline with every condition); if it fires, the replication conditions go into one follow-up block with a fresh clean control and are compared net of their own window's control.
- **Endpoint guard (D115):** a real run is refused if the calls would not go straight to Anthropic's API on the owner's own key.
- **Generation record:** `canonical_customers.json`'s hash lives in `generation_manifest.json` (the code freeze precedes generation).
- **The collection stage is re-frozen** with these changes; the first freeze record is kept beside the new one.

