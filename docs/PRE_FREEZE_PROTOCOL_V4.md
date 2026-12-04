# Pre-Freeze Confirmatory Protocol & Scope Contract (`CSS-CT` v4)

> **Purpose:** Lock the primary scientific question, 2x2 factorial contrasts, primary metric, zero-support N/A rules, within-stream aggregation, domain-transfer scope, and dev-before-test discipline **prior** to running final `CONFIRM_FREEZE_TEST=True` evaluation.

## 1. Primary Scientific Questions & 2x2 Factorial Contrasts

Every model-merging claim is evaluated on the **exact same protocol, split, UIDs, stream order, seed, calibration budget, and trained stage expert bank**:

1. **Primary Readout Contrast (Fixed `tsvm` Weights):** `tsvm:zero_mnar - tsvm:ncm` (with `tsvm:zero_mnar - tsvm:oas_lda` as full-rank linear reference). Measures how much `CSS-CT` conjugate transport + epistemic precision + re-anchoring improves over isotropic NCM on identical merged weights.
2. **Primary Merge Contrast (Fixed `CSS-CT` Readout):** `tsvm:zero_mnar - mean:zero_mnar`. Measures whether subspace task-vector consolidation (`tsvm`) provides net gain over uniform averaging (`mean`) when readout is held constant.
3. **Full System vs. Frozen Baseline:** `tsvm:zero_mnar - theta0_frozen:zero_mnar` (complemented by `tsvm:zero_mnar - pal_rls:raw`). Note that `theta0_frozen` uses a frozen `theta_0` bank rather than rotated adapted stage features, so this measures **adapted-system + rotated-bank** effect rather than pure weight-space gain.
4. **Merge x Readout Interaction (DiD):** `(tsvm:zero_mnar - tsvm:ncm) - (mean:zero_mnar - mean:ncm)`. Tested with paired row-resample bootstrap (`paired_bootstrap_interaction_diff`). Whether positive (synergistic) or near zero (broadly beneficial plug-in readout across mergers), both outcomes are scientifically valid and reported transparently.

## 2. Primary Metric & Zero-Support Reporting Rule

- **Primary Accuracy Metric:** `Paired Macro-F1` on complete dev/test splits (reported alongside `macro_f1_7cls`, `3-View Mean F1`, per-class support / `TP` / `FP` / `FN`, `ECE`, and `bECE`). Notice `missing_or_found_people` in CrisisMMD dev has `n = 4` samples, so `macro_f1_7cls` and exact support tables must accompany 8-class `Macro-F1`.
- **Zero-Support Recovery Metric:** `zero_support_unimodal_recall` measures unseen-tower recall on classes whose training support for that tower is strictly zero (`S_m != Y_seen`).
  - In persistent P3 and P4 whenever at least one class lacks observed support on a tower, `zero_support_status == "active"` and exact missing class IDs/support per stage are recorded in `stage_support_ledger`. At lower missingness rates all classes can have examples on both towers. In that case the zero-support endpoint is inapplicable even if some individual records are still unimodal.
  - In `P1` and `P2` after Stage-2 delayed completion, every class has observed both modalities in `StreamingClassBank`, so `zero_support_unimodal_recall` is `None` (`Not Applicable (paired completed)`).

## 3. Separating Stream Difficulty, Training Seed Stability & Label Disagreement

- **Coupled vs. Fixed Class Order:** Standard multiseed Piece 1 varies `seed` and `class_order_seed = seed` jointly (`split_seed = 11` fixed). In the historical manifest-only partition of imbalanced CrisisMMD `P3 (rho=1)`, varying early classes changes text-only fit counts from `11,256 / 11,986` (`seed=11`) down to `2,030 / 11,986` (`seed=55`). Therefore:
  1. Absolute F1 across coupled multiseed reflects **both** optimization variance and stream difficulty; within-stream paired contrasts (`within_stream_factorial_contrasts`) are reported strictly inside each `(seed, cell)` first before averaging.
  2. Pure training RNG variance is isolated on `CLASS_ORDER_MODE = "fixed_11"` (fixing `--class-order-seed 11` across training seeds using `--arms-subset tsvm mean theta0_frozen`).
- **CrisisMMD modality-specific labels.** All 2,237 dev UIDs use the joint target `label` for every prediction view. In the locked dev annotations, 998 UIDs have matching text, image and joint labels. Of the 1,239 UIDs where the text and image labels differ, the joint target matches only the text label for 611 and only the image label for 628. Consequently, comparing image predictions against the joint target and against `label_image` on the disagreeing subset uses 611 UIDs. The analogous text comparison against `label_text` uses 628. These subsets contain different examples and class distributions. Report the support counts with each score. These counts describe the annotations and do not establish which input determined a model prediction.
- **Bootstrap Estimand Scope:** `paired_bootstrap_diff` and `paired_bootstrap_interaction_diff` condition on fixed trained models via paired cluster resampling (`group_id` / CrisisMMD `image_sha256`, `estimand = "fixed_trained_models_cluster_resample"`) whenever `>= 20` clusters repeat (`20 <= n_clusters < n`), falling back to paired row resampling (`estimand = "fixed_trained_models_row_resample"`) otherwise — neither estimates cross-seed training variance.
- **Prompt-Paraphrase Transfer & PAL-RLS Delayed Completion:** Prompt-paraphrase transfer is reported as `Raw (theta_0 prompts) -> Re-Anchored` (`unseen_prompt_vs_theta0_f1 -> unseen_prompt_reanchored_f1`) alongside adapted self-prompt F1 (`unseen_prompt_paired_f1`). On `P1/P2` delayed completion stages, `PAL-RLS` performs exact Stage-1 downdate + Stage-2 paired replacement (`pal_replace_completion`) so Stage-1 cohorts are neither double-counted nor left unimodal.

## 4. Empirical Generalization & Masking Scope

- **CrisisMMD Events:** All `7` CrisisMMD disaster events appear in both train and dev (`unseen_dev_events = []`). Results measure generalization to **new UIDs within seen events** unless a separate event-holdout split is run.
- **ScienceQA-MM8 Framing:** ScienceQA-MM8 is a **second-domain in-domain continual evaluation** on an 8-topic image-paired subset repartitioned into cluster-disjoint P1-P4 stages (not zero-shot CrisisMMD-to-ScienceQA transfer).
- **Controlled MNAR Scope:** P3/P4 modality absence is induced by deterministic class/stage/rate masking (`P_train(m in M | y = c, stage)`), testing structured zero-support recovery rather than naturally occurring field missingness.

## 5. Dev-First Verification & Test-Freeze Governance

- All model/hyperparameter/design verification MUST complete on locked `v4` `dev` runs (`CONFIRM_FREEZE_TEST = False`) with `RUN_LOCK.json` linking `run_id`, `run_fingerprint`, `code_tree_sha256`, `dataset_manifest_sha256`, and `stage_contract_sha256`. The audit ledger counts existing test files without reading their scores. It cannot establish whether someone inspected the scores earlier. For each proposed confirmatory claim, record the dated method freeze and prior use of the same holdout. If earlier test feedback informed development, report subsequent scores on those UIDs as a reused-holdout evaluation. Independent confirmation requires a separately reserved population. If prior use is unknown, report that uncertainty.


## Exact-image sensitivity and attribution

CrisisMMD retains the official dev and test rows. New fit/calibration partitions cluster exact image bytes, image paths, text digests and record groups transitively. Split locks record shared image digests where both splits were audited. The dev-only loader reads train and dev media. In the official archive, 48 of 2,237 dev rows share image bytes with train, and 68 of 2,237 test rows share image bytes with train or dev. The secondary endpoint removes these rows and uses the same predictions and the full class vocabulary. The report includes class support. This measures exact-byte overlap; re-encoded images may remain. Historical runs need aligned UID predictions or inference from the original models for this analysis. Training with the revised fit partition constitutes a new run.

The secondary raw-readout comparison reports CSS-CT minus raw for Mean and TSV-M separately on each view. Their difference estimates interaction with the choice of merge. Keep the NCM-based contrasts above as the primary comparisons. All effects from previously inspected test scores are descriptive.

### DMD paired evaluation population

The [UCI release](https://archive.ics.uci.edu/dataset/456/multimodal+damage+identification+for+humanitarian+computing) lists 5,879 JPGs and 5,832 text files. Matching by class directory and basename yields 5,831 candidate pairs, 48 images without a matching caption and one unmatched text file. Candidate counts are 346 fires, 384 floods, 514 damaged nature, 1,390 damaged infrastructure, 240 human damage and 2,957 non-damage. Report the actual eligible count from the preparation receipt after decoding the images and checking nonempty captions. Official preparation verifies the published filename and size inventory. The receipt also records the source archive and extracted file content hashes. A custom repack can have a different directory layout.

### Incidents1M observation-privilege comparison

The pinned DisasterVQA annotation file at revision `f341ce34814a93bad8abfe73da898a309116a59e` contains 377 Incidents1M image IDs. The task filters retain 368. Among them, 367 annotated strings and 366 question-and-choice strings are distinct. At seed 11, clustering only the annotated strings placed one question-and-choice string in both train and dev. Joint identity clustering on both text representations and image identity gives 259 training, 54 dev and 55 test IDs. Across P1-P4 the two input conditions match on every stage's fit and calibration IDs and the full dev and test IDs. Scores from the earlier 55-dev/56-test partition need separate reporting.

### Matched comparisons and diagnostic metrics

Across training seeds, pool only cells sharing the data split, model and training recipe. Coupled-order runs may vary class order with the seed. Fixed-order runs must match the fit/calibration UIDs, labels, order and observed masks, with the full stage contract as a conservative fallback for older artifacts. Across backbones, match the stage contract and effective batch size and the optimizer batch policy. The row-first sampler permits architecture-specific microbatches because the ordered memberships of optimizer updates are fixed before modality grouping. Older archives with different microbatch sizes require separate reporting. Each factorial contrast uses the same eligible cells for every seed and all of its operands. Report the mean and sample standard deviation across **seed means**. With a single seed, the spread across protocols cannot estimate seed variability.

Compute disagreement and unseen-image-content Macro-F1 over the fixed benchmark class list, assigning zero F1 to classes with no true or predicted examples. Report class support and the present-target-class statistic separately. The three-view mean requires text, image and paired predictions. The same-bank runner saves per-UID class predictions for each scored arm and readout, enabling subgroup rescoring from saved predictions. Historical artifacts support only the arms and readouts they actually contain.

### Expert-update magnitude control

Treat active-matrix averaging as a secondary comparator for the primary TSV-M versus Mean contrast. Mean divides each accumulated matrix by the total number of stage experts. The exposure baseline divides by the number with Frobenius norm above 1e-12 for that matrix, returning zero when none is active. Report exposure minus Mean, TSV-M minus exposure and OPCM minus exposure in the same cell under CSS-CT. A difference after the exposure control can still reflect both update magnitude and direction. These contrasts are descriptive and use the existing trained experts and readouts. Historical runs keep the sampler used during training.

On FP16 runs, a gradient overflow retries the same effective batch at the reduced gradient scale. Stage updates and their learning-rate schedules advance after a successful update. A persistent overflow aborts the run. New evidence records retry counts; older artifacts do not establish how many updates AMP skipped.
