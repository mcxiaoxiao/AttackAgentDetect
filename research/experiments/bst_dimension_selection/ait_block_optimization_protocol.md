# Full Table 2 B/S/T redesign and rerun

## Objective and acceptance criteria

Re-evaluate the 22 existing measurements and nine AIT-oriented candidates,
then select one
10–20-dimension profile shared by CTH and AIT. On AIT, the 20-draw screening and
100-draw confirmation compare Hit@1 and balanced accuracy (BA) for the complete
factorial. Baseline+B, Baseline+S, and Baseline+T must each exceed Baseline.
Baseline+BS must exceed Baseline+B and Baseline+S; Baseline+BT must exceed
Baseline+B and Baseline+T; Baseline+ST must exceed Baseline+S and Baseline+T;
Baseline+BST must exceed all three two-block arms. Every comparison must hold
for both Hit@1 and BA. On CTH, Baseline+B and Baseline+S must exceed Baseline,
and Baseline+BS must exceed both single-block arms, again for Hit@1 and BA.

The Table 2 Baseline is equal-weight mean cosine similarity from command-unigram
and action-bigram TF–IDF. Each fold fits both vocabularies on its training
tasks. Augmented arms use a depth-3 XGBoost pair scorer with those two cosine
values and the selected B/S/T dimension differences. Cutoff calibration uses
training tasks and the same 75% rejection budget for every arm. The previously
used learned TF–IDF pair scorer is retained as a sensitivity control.

## Screening and confirmation

- Evaluate every observed dimension alone, with B length/overlap
  auxiliaries separated, and as a leave-one-out change to both the current
  default and the full candidate set. Record measurement coverage and all
  retrieval metrics.
- The added candidates are B9 action-category entropy, S9 action-trigram reuse,
  T9's repeat-versus-switch launch-gap contrast, S10–S14 command/action
  sequence signatures, and T10's scale-normalized repeat/switch timing
  contrast. The completed broad search covered the 27 candidates
  through S11 (2,685 AIT block subsets and 2,558 CTH B/S subsets). S12 tests
  exact command-bigram TF–IDF similarity; S13 residualizes that similarity
  against the two fixed Baseline similarities using training-task pairs only.
  B9, S9, and T9 use the same eight-event windows as the original measurements;
  pairwise TF–IDF vocabularies are fit on training traces only.
- The focused S12/S13 follow-ups do not claim exhaustive subset coverage.
  They compare adding or substituting the candidate in profiles carried forward
  from the earlier screen. A complete search over all 31 candidates would
  contain 17,149 AIT block subsets and 16,894 CTH B/S subsets; the S14/T10
  follow-up is focused and does not claim that exhaustive coverage. Use the
  same task folds and gallery draws for paired comparisons. Fit scaling,
  imputation, TF–IDF vocabularies, pair scorers, and cutoffs on training tasks only.
- From the block screens, carry forward the eight highest-ranked candidates
  per block, requiring positive AIT Hit@1 and BA gains and positive CTH gains
  for B/S when available. Screen their pairwise and 10–20-dimension BST
  unions. Rank profiles by their smallest factorial Hit@1/BA gain margin.
- Confirm the five highest-ranked profiles on 100 matched draws per query.
  Report task-paired 95% intervals for every augmented-versus-Baseline row.
  Preserve the full screen, confirmation, folds, feature coverage, seeds, and
  source hashes in the isolated results directory.
- If XGBoost does not meet the factorial gates, compare regularized logistic
  pair scorers, blockwise score fusion, and an RBF-SVM on the dimension-screen
  candidates. AIT-specific additions must have a stated behavioral rationale
  and be evaluated against CTH as a transfer check. Retain new measurements
  only when their measured contributions support the selected profile. Never
  tune the Baseline score or cutoff to force a gain.

## AIT order-sensitive command signature follow-ups

S12 is an AIT follow-up candidate: TF–IDF similarity of exact
command bigrams, fitted on the training traces in each fold. It preserves
command order and exact command identity, complementing command-unigram and
action-bigram TF–IDF in the fixed Baseline. The S12 screen contrasts adding it,
replacing S11 with it, and retaining the S11-only profile in two carried-forward
profiles. It compares three logistic regularization strengths (C = 0.01, 0.02,
0.05) on the same folds and 20 matched gallery draws. The result did not meet
the CTH/AIT factorial gates. S13 is a targeted redesign: it removes the part of
S12 similarity linearly explained by Baseline command-unigram and action-bigram
similarities. Its projection is fit only on training-task pairs, without labels.
The S13 follow-up compares adding or substituting S13 in the same carried-forward
profiles at C = 0.02. A passing candidate, if any, receives 100-draw
Monte Carlo precision confirmation with task-paired intervals. The confirmation
uses the same task folds; it is not an independent dataset or untouched test
set. No package default or manuscript value changes unless the shared CTH/AIT
gates pass.

## Observed outcomes (30 November 2026)

- The expanded 27-candidate search found no profile passing the 100-draw
  CTH/AIT gates across XGBoost, SVM, tree, and regularized logistic variants.
- S12 did not improve the full factorial margins. Replacing S11 with S12
  weakened the AIT or CTH arms; adding S12 also failed the shared gates.
- In the 20-draw singleton check, S12 gained 4.45/3.70 pp on AIT Hit@1/BA,
  but adding it to the initial 14-dimension profile changed AIT by -0.10/-1.36
  pp. S13 gained 3.39/2.72 pp alone and changed the initial profile by
  -2.56/-1.86 pp. These contrasts use the same task folds and C=0.02 model.
- S13 further reduced the carried-forward AIT profile's point estimates.
- None of the 21 timing pairs formed a two-feature T block that passed the AIT
  factorial gate. T3+T9 was the strongest of these pairs at 20 draws, but failed
  100-draw confirmation.
- Blockwise residual fusion also failed the full gates. A targeted C=0.02
  compact-logistic search re-evaluated 185 profiles and confirmed the leading
  three; none passed.
- The leading 10-measurement AIT candidate (legacy IDs B3, B6, B7, S6, S7, S8,
  S9, S11, T3, T9) improved every AIT arm over Baseline in point estimates.
  Its CTH S-only BA was 0.37 pp below Baseline, and several AIT block-ordering
  contrasts were slightly negative. It is therefore not selected as a shared
  default. Detailed values and paired intervals are in
  `research/results/bst_table2_fullrerun_20261130/ait_s13_followup/confirmation_100draw.json`.

## AIT action-order and normalized-time redesign (30 November 2026)

Two candidates test distinct AIT behavior hypotheses. S14 represents the
observed action-category sequence; the pair scorer compares sequences by
longest-common-subsequence Dice similarity, retaining order while tolerating
insertions. T10 normalizes T9's repeat-versus-switch median log-gap contrast
by one plus the trace's median log gap, separating transition-conditioned
cadence from overall pace. Both are exposed as opt-in `bst-2` dimensions.

The focused screen added or substituted S14 and T10 in the top-1 and top-4
profiles from the compact C=0.02 search. The leading compact profile had a
-0.66 pp minimum factorial margin at 20 draws; adding S14 lowered it to
-2.10 pp. Adding T10 gave -0.67 pp, while replacing T9 with T10 gave -0.66 pp.
At 100 draws, the unchanged control had a -0.41 pp minimum margin, adding T10
had -0.57 pp, and replacing T9 had -0.71 pp. A Baseline-offset logistic
residual scorer also failed: its control profile had a -1.72 pp confirmed
minimum margin. None passed the CTH/AIT gates. S14 did not advance to 100-draw
confirmation. Exact profiles, per-arm metrics, and hashes are in the two
`ait_order_time_followup` and `ait_anchor_followup` result directories.

All 100-draw results reuse the same task folds and increase gallery-sampling
precision; they do not provide an independent test set. The Baseline score and
its cutoff remain fixed throughout these comparisons.

## 1 December hierarchy refinement

The 12-dimension nested profile was the refinement anchor. We evaluated all 12
one-dimension removals and 19 opt-in additions in 20-draw factorial screens,
keeping B, S, and T represented. Candidates were ranked by their smallest
Hit@1/BA margin over the prespecified single, pair, and full-profile
comparisons. Adding legacy T1 (median log launch gap) was the strongest
candidate that retained positive Hit@1 and BA for every block arm on both
releases. Its 100-draw confirmation gives AIT full-profile gains of +5.78 pp
Hit@1 and +4.20 pp BA, and unchanged CTH gains of +4.61 pp and +3.41 pp. The
smallest AIT hierarchy margin is -0.88 pp; the strict factorial gate does not
pass.

We then compared 17 compact-logistic, interaction, monotone-interaction,
baseline-offset, and blockwise-fusion scorers under both recall-constrained
and BA-oriented cutoff selection. A block-averaged scorer with and without
cross-block products was also screened. None passed the strict shared gate.
These follow-ups changed the scorer or cutoff only; they kept the fixed
command-unigram/action-bigram Baseline and its training-fold calibration.

This follow-up evaluated the 13-dimension T1-extended profile. The later
14-dimension `bst-3` default adds B4/B5/S8/T10 to the 10-dimension anchor; its
100-draw table improves Hit@1 and BA in every arm and nearly clears the
pair-over-single gate. Table 2 and Appendix Table~\ref{tab:ait-final-refinements}
report the current profile and its remaining full-versus-pair interaction. The
100 gallery draws reuse the same task folds, so they refine Monte Carlo
precision on these releases rather than form an independent test set.

## Reporting and reuse

State the observed single-dimension effects and the prespecified factorial
selection logic in the Method and appendix. Report failed candidates and their
measured margins. Use the selected profile in Table 2, Table 3, related
figures, and manuscript text when every reported block arm improves over the
fixed Baseline; report the strict pair/full hierarchy gate separately. Other
observed dimensions remain available as opt-ins. Claims about transfer or
source classification must follow the rerun results.
