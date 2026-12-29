# PGM: Platonic Gauge Merging

PGM is a continual model-merging method for dual-tower vision-language models (CLIP, SigLIP) trained with one LoRA expert per stage. It keeps the sequential orthogonal cleaning of OPCM (Orthogonal Projection-based Continual Merging) and changes how each stage is added to the running merge. The implementation is `src/mnarm/methods/pgm.py` and `pgm_shared.py`, and the arms are in `src/mnarm/runners/pgm_arms.py`.

## 1. Status

| Item | State |
|---|---|
| Algebra of the cleaning step, equivalence with OPCM at unit coefficients | Implemented and unit-tested |
| Coefficient search on the kernel error, exposure weights, group granularity | Implemented, wired into pipeline arms, tested on synthetic and mock-VLM data |
| Rotation (gauge) fold into projections | Existing `reanchor` code, reused as is |
| Group-Procrustes consensus, shared-shift filling for missing classes | Implemented in `pgm_shared.py` and unit-tested, not wired into any arm |
| Any result on real CLIP, SigLIP or CrisisMMD features | None yet |
| Hypotheses H0 to H3 | Untested |

Statements in sections 3 and 4 are labelled as proved, borrowed or conjectured. Nothing below should be cited as an empirical finding.

## 2. Motivation

OPCM merges stage experts sequentially by projecting each new task update to be orthogonal to what has been merged, then rescaling. It treats every stage, tower and layer identically and never looks at the quantity that matters at test time for a contrastive model: the image-text logits.

For a dual-tower model the logits depend on the towers only through the cross kernel K = F_I F_Tᵀ of normalised image and text features. Two consequences follow.

1. A rotation applied to both towers at once leaves K unchanged. A rotation applied to one tower changes K, but it can be undone by folding the inverse rotation into that tower's projection. This is what `reanchor` does.
2. Drift that is not a rotation cannot be folded away. It has to be controlled when the experts are merged, which is where the coefficients below act.

The Platonic Representation Hypothesis (Huh et al., 2024) and its formal treatments (Balestriero and LeCun; Gupta et al. on contrastive models) motivate the view that good encoders agree up to a gauge, namely an orthogonal map, and that this gauge is only identified from paired anchors. The formal results are about idealised settings (see section 4). For CLIP and SigLIP they are suggestive, not a guarantee.

## 3. Method

### Notation

- θ₀: frozen base model. ΔW_t: LoRA update of stage t for one weight tensor, merged per tower (vision, text).
- F_θ: normalised features of the model θ on a set of anchor images (n rows). F₀ is the same for θ₀.
- U: classes with zero support for the modality of the tower being merged. P_U are their text prompts.
- K_θ[:, U] = F_I(θ) F_T(θ; P_U)ᵀ restricted to the zero-support prompts.
- g: coefficient group (a tower, a layer, or a tensor, selected by `group_by`).

### Equations

(1) Rotation share of drift for one tower, in closed form:

ρ_rot = 1 − min over orthogonal R of ‖F_θ R − F₀‖² / ‖F_θ − F₀‖²

with min over R equal to ‖F_θ‖² + ‖F₀‖² − 2 ‖F_θᵀ F₀‖_* (nuclear norm). This is the H0 quantity and is computed by `mnarm.eval.h0_diagnostic`.

(2) Merged model for coefficients α = (α_g) and stage weights γ_t:

θ(α) = θ₀ + Σ_t γ_t α_{g(t)} Π_t ΔW_t

where Π_t is the OPCM orthogonal cleaning of stage t against the accumulated update (diagonal and top-r_α block of Uᵀ ΔVᵀ removed, r_α from the cumulative singular-value share alpha_split = 0.5), followed by OPCM's norm rescaling with the previous scale undone.

(3) Kernel error on zero-support classes:

ε_U(α) = ‖K_θ(α)[:, U] − K_θ₀[:, U]‖_F

(4) Coefficient selection, per tower, per stage, greedy coordinate descent over groups on the grid (default 0, 0.25, 0.5, 0.75, 1):

α* = argmin over α of ε_U(α)² + lam · Σ_g (1 − α_g)²

The ridge term pulls coefficients to 1, so with lam large PGM reduces to OPCM.

(5) Gauge fold: the orthogonal map found by Procrustes on anchors is multiplied into the tower's output projection (existing `reanchor` path), which restores K when the drift is a pure rotation.

### Algorithm

1. For each tower separately, skip stages whose update for that tower is zero.
2. Stage 1 is added with coefficient 1 (nothing to search).
3. For stage t, clean the update against the accumulated merge with the OPCM rule, scale by γ_t.
4. For each group g in turn, evaluate the grid values, keep the one that minimises (4) given the other groups. Repeat for `sweeps` sweeps.
5. Add the update, rescale as OPCM does, record the coefficients in `pgm_trace`.
6. Score the merged model with the normal evaluator, which includes the rotation fold of equation (5).

The exposure weight γ_t is the share of stage-t training rows that carry the tower's modality, divided by the maximum over stages (`stage_gamma`). The anchors for ε_U are image batches from calibration records (`build_anchor_batches`), and U is read from the zero-support class lists of the protocol. In P3 the anchors are therefore biased to image-observed classes.

With all coefficients equal to 1, `use_gamma` off and renormalisation on, `pgm_merge` equals the repository's OPCM merge. This is tested (`pgm_plain` equals `opcm` in the mock pipeline).

### Propositions

- **Proposition 1 (decomposition, proved, tested).** ρ_rot lies in [0, 1] because R = I is feasible. ρ_rot = 1 if and only if F₀ = F_θ R for some orthogonal R. R = I is optimal (ρ_rot = 0) if and only if F_θᵀ F₀ is symmetric positive semidefinite. Proof: minimising ‖F R − G‖² is maximising tr(Rᵀ FᵀG), whose maximum is ‖FᵀG‖_*, and tr(M) = ‖M‖_* holds only for symmetric positive semidefinite M.
- **Proposition 2 (logits, proved, tested).** (F_I Q)(F_T Q′)ᵀ = F_I Q Q′ᵀ F_Tᵀ. If Q = Q′ then K is unchanged, otherwise K changes in general. If one tower drifts by a pure rotation R, folding R⁻¹ into that tower's projection restores K exactly on the anchors.
- **Proposition 3 (identification, borrowed).** The rotation is determined uniquely when the effective rank r of the anchors equals the feature dimension k. If r < k a continuous gauge of dimension (k − r)(k − r − 1)/2 remains (Balestriero and LeCun, Proposition 2; the published correction note on the same-state limit). Paired anchors fix relative frames between towers, never a global frame.

### Borrowed results, not re-proved

- Gupta et al. (canonicalisation of contrastive models): if kernels agree on an anchor set, two models differ by one orthogonal map shared by both towers, with an estimation error bound of the form (√r / σ_min(F)) (ε + δ_f). The constants must be re-checked against the paper before citing.
- Balestriero and LeCun, Theorem 2: misalignment bounded by a constant over the eigengap times the kernel mismatch. Theorem 3: error lower bound 2k(1 − min ρ) with independent nuisances. These are stated for JEPA-style encoders. The same paper reports that CLIP retrieves better than their JEPAs and that zero-pair alignment fails for non-JEPA encoders, so these theorems are only suggestive for CLIP and SigLIP.

### Not proved, may be false

- That most of the drift of a merged model is a rotation (H0). MOMA-type work says yes, Mod-X-type work says it is not the main cause.
- That the α* of (4) improves merging. There is no guarantee. The greedy search is per stage and does not optimise the whole sequence.
- That the shared part of the kernel shift extrapolates to classes missing in a tower (H2).
- PCA before Procrustes in the diagnostic is valid only if the rotation lives in the retained subspace. On synthetic data a full-space rotation gave ρ_rot of only 0.66 after projection to 16 dimensions. Run the diagnostic with and without PCA.

## 4. Hypotheses and gate experiments

The experiments are ordered by cost. Stop at the first failure.

| Hypothesis | Measurement | Controls | Stop if |
|---|---|---|---|
| H0: a substantial share of merged-model drift is rotatable | Held-out ρ_rot per merged model, tower and protocol. H0-lite: change in unseen-prompt F1 from reanchoring (`encoder_preservation`) | Shuffled-pair rotation and random orthogonal map | ρ_rot does not exceed the shuffled control, or the rotation does not improve ZS-Uni or unseen-prompt F1 |
| H1: the two towers share a kernel shift | Cosine agreement of kernel-shift descriptors (`kernel_shift_descriptors`, `descriptor_agreement`) between towers at the same stage on fully paired classes | Descriptors from shuffled class labels | Agreement is not above control |
| H2: the shared part extrapolates to missing classes | Leave-one-class-out prediction of descriptors (`fill_missing_shift`) | Zero fill, mean fill | LOCO correlation is not above control |
| H3: PGM beats OPCM and the benchmark mergers | Paired F1, ZS-Uni, bECE on P1 to P4, several seeds, paired bootstrap with Holm-Bonferroni correction | OPCM and benchmark mergers (TIES, MagMax, TSV-M, DC-LoRA, mean) | No gain over OPCM beyond seed variance |

Anchor check before reading H0: report the anchor effective rank, σ_min and the gauge dimension from `anchor_report` and `gauge_dim`. If the effective rank is far below the feature dimension, ρ_rot is not identified.

Running H0 without a GPU run is not possible, because it needs features of merged models. The cheapest real run is one P3 run with `--arms-subset theta0_frozen opcm` and `save_checkpoints: true`, followed by `python scripts/h0_from_results.py outputs/...`. For feature-level ρ_rot save per-tower anchor features to an npz with keys f0_img, f0_txt, and name_img, name_txt for each merged model, then run `python -m mnarm.eval.h0_diagnostic feats.npz [pca_dim]`.

## 5. Baselines and positioning

PGM is compared with the original OPCM and the benchmark mergers already in the repository (TIES, MagMax, TSV-M, DC-LoRA, mean and the others in `ALL_MERGE_METHODS`). OPCM† (OPCM followed by the orthogonal re-anchor and the `CS²` readout, key `opcm:zero_mnar`) is the authors' earlier method. It is used inside PGM as the readout and as an internal ablation row, not as an external opponent.

OPCM appeared at NeurIPS 2025 (arXiv 2501.09522). Check the venue label in any results table.

## 6. Limitations

- First stage has no coefficient search.
- Greedy per-stage search, no global optimality.
- Anchors come from calibration records with images.
- Bootstrap confidence intervals do not include training-seed variance.
- The mock-pipeline tests exercise wiring only. In them all selected coefficients are 1, so the effect of coefficient selection is not demonstrated on any data.
- GPA consensus and shift filling (H1 and H2 machinery) are not in the arms.

## 7. Code map

| Piece | Location |
|---|---|
| OPCM cleaning and PGM merge | `src/mnarm/methods/pgm.py` |
| Procrustes, GPA consensus, shift filling, descriptors | `src/mnarm/methods/pgm_shared.py` |
| Dispatch (`merge_task_deltas(..., "pgm", ...)`) | `src/mnarm/methods/merging.py` |
| Pipeline arms and variants | `src/mnarm/runners/pgm_arms.py` |
| Ablation driver | `src/mnarm/runners/pgm_ablation.py` |
| H0 diagnostics | `src/mnarm/eval/h0_diagnostic.py`, `scripts/h0_from_results.py` |
| Tests | `tests/test_pgm.py`, `tests/test_pgm_pipeline.py`, `tests/test_h0_diagnostic.py` |
