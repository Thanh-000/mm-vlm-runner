# Canonical `CSS-CT` Framework Specification (v4)

> **Scope:** Formal mathematical and system contract for **Zero-Support Missing-Not-At-Random (MNAR)** continual multimodal Vision-Language Model (VLM) adaptation and weight consolidation (**Canonical Spherical Sufficiency & Conjugate Transport — `CSS-CT`**).

---

## 1. Problem Setting & Privilege Contracts

We consider a sequential multimodal stream over `T` chronological stages `t = 1, ..., T`. Each sample `(x_T, x_I, M, y) in D_t` carries a label `y in Y_seen(t)` and an observed modality mask `M subseteq {T, I}` (`"text"`, `"image"`, or paired `("text", "image")`).

- **Split & Protocol Integrity (v4):** `train` is partitioned at the identity-cluster level using UID/group, image path, image bytes and text digest. Fit and calibration share no such identities. Official CrisisMMD evaluation rows are preserved, and exact-image overlap with earlier splits is audited separately. In `P1`/`P2`, early group `G_1` arrives unimodally in Stage 1 (`"text"` / `"image"`) and the same UIDs complete to paired `("text", "image")` in Stage 2 (without double-counting Stage-1 modalities in `StreamingClassBank` via `bank_new_mod` / `bank_new_pair`), before `G_2..G_{T-1}` arrive paired. In `P3`/`P4`, early classes stay unimodal across all stages. Online replay `seq_replay256` strictly satisfies `UID(B_t) subseteq UID(B_{t-1}) union UID(D_fit,t)`.
- **Schedule & Observation Exposure Separation (`P1/P2` vs. `P3/P4`):** All four protocols share the fit UIDs. For 8-class benchmarks (`CrisisMMD`, `DisasterM3`, `ScienceQA-MM8`), `P1/P2` observe the first cohort twice under `[3, 0, 3, 2]` while `P3/P4` observe each UID once under `[2, 2, 2, 2]`; for 6-class benchmarks (`DMD`, `Incidents-VQA`), `num_stages = 3` yields `[3, 0, 3]` for `P1/P2` and `[2, 2, 2]` for `P3/P4`. Consult the run exposure ledger for row counts after grouping images by content. Within-protocol comparisons (`raw` vs. `+NCM` vs. `+cal` vs. `CSS-CT`) are 100% schedule- and exposure-matched, while cross-missingness isolation at fixed schedule and `1x` fit observations is provided by **Piece 3 (`P3/P4` severity sweep `rho in [0, 1]`)**.
- **Zero-Support Structural MNAR (`P_train(m in M | y = c) = 0`):** There exist classes `c notin S_m` whose modality `m` is structurally absent across **all** training stages `D_1 .. D_T` (for example, `Y_early` observed Image-only in `P4`, or Text-only in `P3`).
- **Mask Graph vs. Bipartite Tower Coupling (`G_obs`):** Connected components of exact mask patterns (`components`) track classes co-observed under identical `M`, whereas **tower softmax / Hessian coupling** between classes occurs across **tower-class bipartite components (`bipartite_components`)** (`c_1, c_2` coupled whenever a shared tower `m` observes both `c_1, c_2 in S_m`). Disconnected mask components do **not** decouple class logits when a shared tower (e.g. Image in `P4`) spans multiple mask components; exact zero gradient on unsupported prototypes (`nabla_{p_c} L_MNAR = 0` for `c notin S_m`) holds cleanly per unsupported tower prototype while the shared backbone itself still updates from supported classes.
- **Observation-Privilege & Cache Completeness Controls (`text_source_mode`, Inventory Gates):** On `incidents_vqa` and `disaster_m3`, default `text_source_mode="annotated_report"` includes post-annotation QA answers/disaster reports alongside mask scrubbing, while `text_source_mode="pre_annotation_only"` (--text-source-mode) uses available pre-annotation text. DisasterM3 requires a real pre-caption or prompt for every eligible image. Both modes use the annotated text digest to define identical partitions. Incidents also groups identical question-and-choice texts before splitting, including cases with distinct ground-truth answers. The runner also checks the text actually presented in each mode and rejects cross-split duplicates. Dataset caches (`scienceqa_mm8`, `incidents_vqa`, `disaster_m3`) verify full manifest-to-image inventory before training/scoring, and supplementary ZIP merges verify collision-free inventories + mandatory completed `RUN_LOCK.json` provenance before extraction.
- **Initial Incomplete vs. Current Zero-Support & Non-Negative Peak Forgetting:** `missing_mod_recall` explicitly tracks classes with incomplete multimodal fit masks (`initial_incomplete_classes`, returning `None` when full paired coverage holds at `rho = 0`), strictly separated from current `zero_support_unimodal_recall` (`S_m != Y_seen`, marked `Not Applicable` when `P1/P2` completes all modalities), recorded per stage in `stage_support_ledger`. Stage trajectories report both signed `g1_delta_from_stage1_f1` and non-negative `max_g1_peak_drop_f1` alongside `all_cohorts_max_peak_drop_f1`.
- **Pre-Freeze Scientific Separation (`PRE_FREEZE_PROTOCOL_V4.md`):** Stream-difficulty exposure (`fit_obs_modality_counts`), `2x2` Merge x Readout factorial contrasts (`factorial_contrasts` + `did_tsvm_vs_mean_css_minus_ncm` interaction bootstrap), per-UID discrete predictions (`UID_PREDICTIONS_{split}.json`), CrisisMMD modality-label disagreement stratification (`label_disagreement_analysis` + `event_overlap`), and `code_tree_sha256` lock provenance are formally tracked with separate fingerprints for revised partitions. See [PRE_FREEZE_PROTOCOL_V4.md](PRE_FREEZE_PROTOCOL_V4.md).
- **Strict Resource & Label Privileges (`zero_mnar`):**
  1. **Zero Stored Exemplars (`0` replay buffer):** The CSS-CT bank accumulates class statistics without retaining per-UID training vectors (`bank_new_mod`, `bank_new_pair`).
  2. **Zero Calibration Labels (`0` `D_cal` labels):** Unlabeled anchor evaluation streams `U_cal` (`calibration_latest_views`) and class prompt prototypes `P` (`orig_prompts`) may be inspected as *features only*; labels in `D_cal` are strictly forbidden (in `P1/P2`, `U_cal` Stage-1 views complete alongside Stage-2 data disclosure).
  3. **Model-Agnostic Plug-and-Play Consolidation:** Any weight merger `Delta W_merged = M(Delta W_1..T)` or sequential adapter trajectory (plus frozen baseline `theta0_frozen`) can be evaluated directly under `CSS-CT` without retraining.

---

## 2. Pillar 1 — Exemplar-Free Canonical `theta_0` Bank (`O(|Y|d + d^2)`)

All historical evidence lives permanently inside the frozen pretrained canonical frame `theta_0` on the unit hypersphere `S^{d-1}` (`StreamingClassBank`).

At the end of stage `t`, for each modality `m in {T, I}` with stage adapter features `U_m^{(t)}` and frozen base features `U_0^{(t)}`:

1. Compute the single **isometric uncentered orthogonal map** `Q_{m,t->0} in O(d)` (`fit_canonical_reanchor(U_0^{(t)}, U_m^{(t)})`) and rotate normalized embeddings onto `theta_0`: `u_tilde = u_m^{(t)} @ Q_{m,t->0}^T`. Because `Q in O(d)` preserves `L2` norms (`||u_tilde||_2 = 1.0`), no mean-shift off the unit sphere occurs.
2. Accumulate exact Chan-Golub-LeVeque running class centroids `(N_{m,c}, mu_{m,c}^{(0)})` for `c in S_m`, total sample counts, exact pooled within-class scatter `S_m^{(0)} in R^{d x d}` (including between-batch centroid shift terms `(N_old * N_new / (N_old + N_new)) * outer(delta, delta)` across repeated-class updates, with `dof_m = sum_c (N_{m,c} - 1)`), and paired cross-moments from paired `theta_0` base embeddings:
   `B_0 = { (N_{m,c}, mu_{m,c}^{(0)})_{c in S_m}, S_m^{(0)}, (N_TI, s_T^{(0)}, s_I^{(0)}, C_TI^{(0)}) }`
3. **Exact Constant Memory Footprint:** `memory_floats() <= O(|Y|d + d^2)` (~3.1 MB in `fp32` / ~6.2 MB in `fp64` for `d=512`; ~6.8 MB in `fp32` / ~13.6 MB in `fp64` for `d=768`), independent of dataset cardinality `N`. This bound covers bank state only. The benchmark runner can cache per-UID frozen features, materialize evaluation arrays, and train privileged replay or joint-oracle arms. Report peak runner memory separately from the bank footprint.

---

## 3. Pillar 2 — Single Isometric `O(d)` Frame Re-Anchoring

Given any consolidated or continually adapted encoder `theta_merged` (`14` weight mergers, `seq_ft`, `seq_lmnar`, `mg_clip`, etc.), we bring the encoder back into `theta_0` **once** rather than repeatedly transporting the bank:

1. **Unlabeled Canonical Anchors (`P U U_cal`, zero labels):** Extract unadapted `theta_0` and adapted `theta_merged` embeddings on unlabeled calibration views `U_cal` (plus class prompts `P` for text).
2. **Closed-Form Orthogonal Procrustes:**
   `Q*_{m->0} = argmax_{Q in O(d)} Tr(Q^T (lambda_id I_d + U_0^T U_merged)) = U_svd V_svd^T`
3. **Direct Canonical Lookup (`canonical_stats`):** During inference, test features are rotated once by `u_canonical = l2_normalize(u_merged @ Q*_{m->0}^T)` and scored directly against canonical `B_0` in `theta_0` — eliminating redundant Procrustes steps.
4. **Isometric Norm Preservation & Projection Weight Folding:** Because `Q*_{m->0} in O(d)` is an exact orthogonal isometry on `S^{d-1}`, it avoids linear-centering hubness inflation (`Excess Gini`), folds with zero extra runtime parameters into CLIP text/image projections and SigLIP text heads (`exact_weight_fold` / `exact_weight_and_bias_fold`, verified by `verify_projection_weight_fold`) while SigLIP's image tower applies a post-pool `d x d` orthogonal rotation (`post_pool_orthogonal`, `extra_params = d * d`), partially recovers cross-modal retrieval `I->T R@1` without retraining, and measures Prompt-Paraphrase Transfer F1 relative to frozen `theta_0` (`unseen_prompt_vs_theta0_f1 -> unseen_prompt_reanchored_f1`, alongside adapted self-prompt F1 `unseen_prompt_paired_f1`).

---

## 4. Pillar 3 — Conjugate Empirical-Bayes Transport, Marginal Precision & Sufficient-Statistic OOF `tau_m`

Inside `theta_0`, for each tower `m in {T, I}` (`SelfNormalizedBayesTransportHead`):

1. **Two Independent Cross-Modal Sensors (`Sim(d)` Cone-Matched):**
   - **Prompt Sensor (`prompt`):** Cone-aperture-scaled orthogonal Procrustes `mu_bar_m + gamma_P R (phi_c - phi_bar)` with `gamma_P = sigma_m / sigma_P` mapping frozen prompt prototypes `P_{obs}` onto observed centroids `mu_{m, obs}^{(0)}`.
   - **Cross-Modal Moment Sensor (`cross`):** Exact covariance Procrustes computed solely from `O(d^2)` sufficient moments `(N_TI, s_T^{(0)}, s_I^{(0)}, C_TI^{(0)})` transporting observed centroids from complementary tower `m'` to `m` with cone-aperture scaling `gamma_CM`.
2. **Unbiased Leave-One-Class-Out Reliability Weights:** Evaluating centered residual correlation `r_P^eff, r_CM^eff` on held-out leave-one-class-out centroids centered strictly at the held-out subset mean `mb_l` (avoiding `-1/(K-1)` mean-leakage bias) yields conjugate weights `w_s = r_s^eff / (1 - (r_s^eff)^2)`, synthesizing missing class centroids `c notin S_m` at average observed norm `nu_bar_m`, plus empirical-Bayes shrinkage on low-count observed classes (`10 / (n_c + 10)`).
3. **Spectral-Floored Marginal Epistemic Precision & Unconditional Spherical Equalization:** When `S_m != Y_seen`, OAS covariance inversion without epistemic transport shrinkage explodes along unobserved orthogonal directions, while raw isotropic `(Tr(Sigma) / d) I_d` shrinkage on low-rank VLM manifolds over-amplifies orthogonal tail noise. `CSS-CT` v4 floors unobserved tail eigenvalues to effective manifold variance `lambda_eff = max(Tr(Sigma^2) / Tr(Sigma), Tr(Sigma) / d)` (`Sigma_floor`), forms `Sigma_m^{ep} = (1 - alpha_m) Sigma_floor + alpha_m lambda_eff I_d + sigma^2_trans I_d` with `alpha_m = max(1 - |S_m| / |Y|, 1 - max(r_P^eff, r_CM^eff)^2)` (`0` when full-support `S_m = Y_seen`), and equalizes Mahalanobis centroid norms `||mu_c||_{Omega_m}` across all classes on `S^{d-1}`.
4. **All-Class Tangent-Projected `Sigma_OAS` Stat-OOF Temperature Calibration (`_fit_stat_oof_tau`):** Calibrates scalar `tau_m > 0` in exact nat-scale via L-BFGS NLL over 5-fold parametric out-of-fold draws tangent-projected onto `u_c^perp` on `S^{d-1}` from full-rank `Sigma_OAS` covering **all `|Y|` classes** (both observed and transported centroids with square-root count-dampened tail sampling).
5. **Multimodal Fusion:** `ell_m(x; c) = tau_m * (u_canonical^T Omega_m mu_hat_{m,c}^{(0)} - 0.5 mu_hat_{m,c}^{(0)T} Omega_m mu_hat_{m,c}^{(0)})`, summed across available test views `ell_paired = ell_T + ell_I`.

---

## 5. Counterfactual `L_MNAR`, Decoupled `tower_ce` Control & Causal Benchmark

While `CSS-CT` operates purely plug-and-play without changing stage training objectives, `mnarm` provides both **per-tower CE (`seq_tower_ce`, `compute_per_tower_ce_loss`)** and **training-time `L_MNAR` (`seq_lmnar`, [l_mnar.py](../src/mnarm/methods/l_mnar.py))**. Under full support (`S_m = Y_seen`) and unit propensity (`pi = 1`), `seq_tower_ce` and `seq_lmnar` are bit-for-bit identical, isolating gradient masking + propensity from cross-modal mean-feature softmax (`seq_ft`). Together with `theta0_frozen` (frozen pretrained `theta_0` + streaming bank) and unconfounded `css_raw_frame` ablation (`use_reanchor=False`, `use_target_stats=False` — canonical-bank head scored directly on raw non-reanchored adapted features), every benchmark verdict cleanly separates **Contract -> Source Bank -> Merge Operator (`14` benchmark implementations) -> Readout Regime** under strict `allow_test: false` development hygiene.
