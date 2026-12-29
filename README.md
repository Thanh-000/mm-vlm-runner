# Continual Multimodal Learning under Zero-Support Missingness (`mnarm`)

Anonymous code repository. It contains two lines of work on the same pipeline:

- **`CS²`** (Canonical Second-Order Sufficiency): a training-free, exemplar-free readout for continual multimodal learning when some modality is never observed for some classes (`P_train(m ∈ M | y) = 0`).
- **`PGM`** (Platonic Gauge Merging): a continual model-merging method for dual-tower vision-language models. It extends `OPCM` (Orthogonal Projection-based Continual Merging) with coefficients chosen by the cross-modal kernel on zero-support classes, exposure-aware stage weights and an explicit gauge (rotation) step.

Documentation:

- [docs/PGM_METHOD.md](docs/PGM_METHOD.md): motivation, notation, equations, algorithm, hypotheses H0 to H3, what is proved, borrowed or untested.
- [docs/PGM_ABLATION.md](docs/PGM_ABLATION.md): component ablation protocol, metrics, how to read the outputs.
- [docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md](docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md): proofs for `CS²`.
- [docs/AUTHOR_CODE_PARITY_ICCV.md](docs/AUTHOR_CODE_PARITY_ICCV.md): baseline implementation parity.

## Status of the evidence

The test suite runs on CPU with synthetic data and a mock VLM. It verifies algebra, invariants, wiring and the anonymity gate. No result of `PGM` on real CLIP or SigLIP features has been produced yet. The gate experiments H0 to H3 in `docs/PGM_METHOD.md` decide whether the method is worth reporting.

## Installation

```bash
pip install -r requirements.lock.txt
pip install --no-build-isolation --no-deps -e .
```

On GPU machines install a CUDA build of PyTorch first. Python 3.11 or newer is required.

## Data layout

The runners expect two inputs. `--seq-inputs` is the folder with the protocol sequence inputs (partition contracts, manifests and plans). `assets/crisismmd_contracts_json.tar.xz` holds the CrisisMMD contract files only, with no images. `--images` is the dataset image root, for example `CrisisMMD_v2.0`. Datasets are not distributed with this repository.

## Quickstart

```bash
pytest
python scripts/generate_iccv_paper_figures.py --pdf-dir figures
```

## Running `PGM`

`PGM` is implemented as additional arms of the Same-Bank runner. The arms use the same trained LoRA experts, the same bank and the same evaluation as every other merged arm, so the comparison against `OPCM` and the other mergers is paired.

1. Check the config. `configs/pgm_crisismmd_clip_b16.yaml` sets `include_pgm: true` and lists the arms. To use the same switch in another config add these keys.

```yaml
include_pgm: true
pgm_defaults:
  lam: 1.0
  sweeps: 1
  alpha_split: 0.5
  grid: [0.0, 0.25, 0.5, 0.75, 1.0]
  group_by: layer
arms_subset: [theta0_frozen, opcm, pgm_full]
```

2. Run one protocol set.

```bash
python -m mnarm.runners.iccv_same_bank \
  --config configs/pgm_crisismmd_clip_b16.yaml \
  --seq-inputs path/to/crisismmd_seq_inputs \
  --images path/to/CrisisMMD_v2.0 \
  --out outputs/pgm_b16 \
  --protocols P4 P3 P2 P1 \
  --skip-suite-summary
```

3. Read `outputs/pgm_b16/*/ICCV_PROTOCOL_RESULTS.json`. Each `pgm_*` arm carries `pgm_trace` (selected coefficients per stage and tower) and `pgm_spec` (the variant settings), next to the usual `regimes`, `encoder_preservation` and `cone_drift` fields. Paired contrasts against `OPCM` are written by the existing contrast code as `pgm_full_minus_opcm`, `pgm_full_minus_pgm_no_eps`, `pgm_full_minus_pgm_no_gamma`, `pgm_full_minus_pgm_tower` and `pgm_full_minus_pgm_tensor`.

Variant names must start with `pgm_`. Custom variants are given under `pgm_variants` in the config as a mapping from name to overrides of `use_eps`, `use_gamma`, `group_by` (`tower`, `layer` or `tensor`), `lam`, `sweeps`, `alpha_split` and `grid`.

## Component ablation study

The ablation driver trains and evaluates every variant on the same experts and aggregates over seeds.

```bash
python -m mnarm.runners.pgm_ablation \
  --config configs/pgm_crisismmd_clip_b16.yaml \
  --seq-inputs path/to/crisismmd_seq_inputs \
  --images path/to/CrisisMMD_v2.0 \
  --out outputs/pgm_ablation \
  --protocols P4 P3 P2 P1 \
  --seeds 11 12 13
```

Add `--resume` to skip finished seeds and `--summarize-only` to rebuild the tables from existing outputs. `--variants` restricts the variants. The driver writes `PGM_ABLATION.csv` and `PGM_ABLATION.md` in the output folder. The default variants are as follows.

| Variant | What it removes or changes |
|---|---|
| `pgm_full` | Nothing: kernel-selected coefficients, exposure weights, layer groups, `lam = 1` |
| `pgm_no_eps` | Kernel selection (all coefficients 1): `OPCM` with exposure weights only |
| `pgm_no_gamma` | Exposure weights (all 1): `OPCM` with kernel-selected coefficients only |
| `pgm_tower` | Coefficient groups: one per tower |
| `pgm_tensor` | Coefficient groups: one per tensor |
| `pgm_lam_low` | `lam = 0.1`, kernel term dominates |
| `pgm_lam_high` | `lam = 10`, coefficients pulled towards 1 |

The rotation step (folding the per-tower orthogonal map into the projections) is the existing `reanchor` code. Its effect is read from `encoder_preservation.unseen_prompt_reanchored_f1` against `unseen_prompt_vs_theta0_f1`, and summarised by the H0 helper below. The group-Procrustes consensus and the shared-shift filling in `methods/pgm_shared.py` are tested as units but are not wired into the arms, so they are not part of this ablation. Details are in `docs/PGM_ABLATION.md`.

### H0 diagnostics

```bash
python scripts/h0_from_results.py outputs/pgm_b16 --csv h0.csv
```

This reads the results already written by the runner. For feature-level numbers use `mnarm.eval.h0_diagnostic` on cached features of one tower (`python -m mnarm.eval.h0_diagnostic feats.npz`).

## Nomenclature of the `CS²` code

To preserve exact compatibility with locked evaluation checkpoints, internal JSON/runner keys map 1-to-1 to the paper nomenclature:

| Paper Symbol | Internal Code / Checkpoint Key | Meaning |
|---|---|---|
| **`CS²-TF`** | `theta0_frozen:zero_mnar` (`SelfNormalizedBayesTransportHead`) | Training-Free Canonical Second-Order Sufficiency on frozen `θ₀` (`0` backprop, `0` exemplars, `0` `D_cal` labels) |
| **`OPCM†`** | `opcm:zero_mnar` | Corollary 1 Orthogonal Canonical Alignment `R_{m→0} ∈ O(d)` + `CS²` readout on merged `OPCM` weights |
| **`CS²-CL`** | `cs2_cl:zero_mnar` (`closed_loop_v6.py`) | Closed-Loop `E→M` LoRA + Functional Gram consolidation diagnostic arm |
| **`GDA-CLIP`** | `MultimodalGDACLIPClassifier` (`gda_clip_baseline.py`) | Two-tower GDA-CLIP adaptation (KS estimator or OAS control, fixed or calibrated alpha) |
| **`D-Split` (`D-Txt`, `D-Img`)** | `P1`, `P2` | Delayed-completion multimodal protocols |
| **`Z-Split` (`Z-Txt`, `Z-Img`)** | `P3`, `P4` (`ρ = 1.0`) | Persistent Zero-Support MNAR protocols (`ℋ_obs` disconnected) |

## Core architecture (`CS²` Pillars)

1. **Canonical `O(|Y|d + d²)` Streaming Bank (`StreamingClassBank`):** Accumulates exact Chan-Golub-LeVeque class centroids, pooled within-class scatter, and `O(d²)` paired cross-moments `(N_TI, s_T, s_I, C_TI)` in `θ₀` (`≈ 6 MB` in `float64` for `d = 512`), with `0` stored exemplars and zero Stage-2 double-counting (`bank_new_mod` / `bank_new_pair`).
2. **Dual-Sensor `Sim(d)` Conjugate Transport & Spectral-Floored Epistemic Precision (`bayes_transport.py`, `spherical_stats.py`):** Synthesizes missing `(m, y)` centroids from cone-aperture-matched Prompt and Cross-Modal Moment sensors with Leave-One-Class-Out reliability weights `w_s = r_s / (1 - r_s²)`, clamps small eigenvalues of `Σ_OAS` at participation-ratio floor `λ_eff = max(Tr(Σ²)/Tr(Σ), Tr(Σ)/d)`, forms tower-shared marginal epistemic covariance `Σ_m^{ep} = (1 - α_m) Σ_floor + α_m λ_eff I_d + σ²_{trans,m} I_d`, equalizes spherical Mahalanobis norms, and calibrates multiplicative nat-scale `τ_m > 0` (`ℓ_paired = τ_T z_T + τ_I z_I`) via all-`|Y|` tangent-projected 5-fold Stat-OOF NLL.
3. **Isometric `O(d)` Frame Re-Anchoring (`reanchor.py`, Corollary 1):** Maps drifted adapted/merged towers back into `θ₀` using unlabeled anchors `P ∪ U_cal` (`0` labels), folding with `0` extra runtime parameters into CLIP text/image projections and SigLIP text heads (plus post-pool `d × d` orthogonal rotation on SigLIP image).
4. **Split checks:** Reject duplicate sample IDs. Preserve official evaluation splits and audit image-content overlap separately. In the checked CrisisMMD v2.0 release, 48 of 2,237 dev rows share image bytes with train (43 distinct SHA-256 values). Report the official score alongside `unseen_image_content` on 2,189 retained rows and check class support. This sensitivity analysis only removes exact duplicates.

## Running the baseline suite (`dev` only)

```bash
python -m mnarm.runners.iccv_same_bank \
  --config configs/iccv_crisismmd_clip_v5.yaml \
  --seq-inputs path/to/crisismmd_seq_inputs \
  --images path/to/CrisisMMD_v2.0 \
  --out outputs/iccv_same_bank_clip \
  --protocols P4 P3 P2 P1
```

### GDA-CLIP and RebQ comparisons

The v5 author-baseline configuration enables four GDA-CLIP tracks. For a frozen-only comparison, append the following arguments to the command above.

```bash
--skip-suite-summary --arms-subset theta0_frozen gda_clip_ks gda_clip_ks_val_a gda_clip_oas gda_clip_oas_val_a
```

The KS track uses the [GDA-CLIP estimator](https://github.com/mrflogs/ICLR24/blob/main/main_few_shots.py) on frozen, normalized features. Each tower counts each observed training UID once, without repeated image augmentations. A missing class on one tower gets zero discriminant contribution there and retains its zero-shot prompt score (scale 100). Paired logits sum both towers. OAS replaces the precision estimator as a separate control. These are adaptations to the continual observation protocol.

Compare the fixed tracks (alpha 1, no calibration labels) with other label-free readouts. The `_val_a` tracks select alpha independently per tower by labeled calibration accuracy. When a tower lacks calibration data it keeps alpha 1. The `gda` field records class counts, calibration counts, coefficients and fallbacks. The `raw` regime identifies the native readout, including the selected alpha in calibrated tracks. Old outputs without these tracks require a new run.

RebQ uses fixed 384 by 384 white placeholders for hidden images, including synthetic missing views. This differs from matching the hidden image's aspect ratio. Recompute RebQ results before comparing with this implementation. The v5 parity summary includes RebQ only with `--include-rebq` and withholds means for incomplete seed/protocol grids.

### Reusing results

CS²-CL v6 locks now include the three loss coefficients, prior alpha and ridge fraction. The RebQ fingerprint includes its own optimizer, prompt and classifier settings. Keep older results separate. An older fingerprint alone cannot establish equality of these settings. Check the original configurations and logs before using historical runs in a controlled comparison.

### Diagnosing v6 on dev

Use `configs/iccv_crisismmd_clip_v6.yaml` and add the following flags to the same-bank command above in place of the v5 subset.

```bash
--skip-suite-summary --arms-subset theta0_frozen cs2_cl cs2_cl_em_opcm gda_clip_ks gda_clip_ks_val_a gda_clip_oas gda_clip_oas_val_a
```

When both Frozen and CS²-CL are selected, the dev evaluator reuses the same predictions and embeddings to run a 2 × 2 × 2 comparison. In `arms.cs2_cl.regimes.swap_b0t1i0`, the bits select the bank, text features, and image features, respectively. Zero uses frozen inputs and one uses adapted inputs mapped to the original frame. All eight cells use the v6 head recipe. The all-one result is `zero_mnar`. The old Frozen arm uses a different head recipe. The matched all-zero control makes that difference explicit.

`arms.cs2_cl.matched_controls` decomposes paired Macro-F1 in percentage points. The change of readout, bank effect and aligned feature effect sum to the total change. The latter two average both intervention orders. Text and image split the feature effect by averaging both tower orders at both banks. Interaction, alignment and temperature are separate contrasts. Do not add them to the decomposition. Effects are conditional on one trained model and the evaluation distribution.

GDA-CLIP dev diagnostics reuse each fixed or calibration-selected head on frozen and realigned features. `centered_dev` subtracts the shared discriminant offset on supported classes for an incomplete tower. This exploratory control leaves prompt scores untouched. No diagnostic uses dev labels for fitting. The standard test path excludes these interventions.

For the archived seed-11 pilot, run the following from an installed checkout. This separate CPU analysis uses a complete frozen B/16 cache as a lookup table and reconstructs the new stage masks. It checks all four schedule and manifest hashes against pilot evidence. Only train and dev features are consumed. Local output contains per-sample predictions and should stay outside the repository.

```bash
python scripts/compare_frozen_v6.py --cache path/to/authorized_cache.zip --pilot path/to/pilot.zip --snapshot path/to/clip_b16_snapshot --out path/to/local_results
```

## Evaluation metrics

Every arm is scored by the existing evaluator. Main reported quantities per regime: paired, text-only and image-only Macro-F1, three-view mean and worst-view F1, accuracy, 7-class Macro-F1, worst-class F1, prediction Gini, early, late and missing-modality recall, zero-support unimodal recall (`ZS-Uni`), ECE, class-balanced ECE (`bECE`, 15 bins), NLL, Brier score, retrieval R@1, cone drift per tower, and paired bootstrap confidence intervals with Holm-Bonferroni correction. Per-stage trajectories come from `iccv_trajectory`, and compute cost from the profiler. Bootstrap intervals resample evaluation rows with trained models fixed, so they do not measure training-seed variance. Use several seeds for that.

## Repository layout

- `src/mnarm/core/`: determinism, SHA-256 provenance (`RUN_LOCK.json`), atomic I/O.
- `src/mnarm/data/`: dataset contracts, overlap checks, tensor cache and five multimodal benchmarks (`crisismmd`, `disaster_m3`, `dmd`, `incidents_vqa`, `scienceqa_mm8`).
- `src/mnarm/models/`: LoRA Q/V VLM wrappers (CLIP, SigLIP) and the `RebQ` ViLT model.
- `src/mnarm/methods/`: `CS²` (`streaming_bank`, `reanchor`, `spherical_stats`, `bayes_transport`, `closed_loop_v6`), baselines (`gda_clip_baseline`, `author_analytic_cl`, `mg_clip_verbatim`, `rebq_*`, `vlm_cl_sota`), task-vector mergers (`merging`, `iterative_merging`, `subspace_merging`, `val_scaled_merging`) and `PGM` (`pgm`, `pgm_shared`).
- `src/mnarm/eval/`: metrics, profiler, figures, `h0_diagnostic`.
- `src/mnarm/runners/`: same-bank evaluation, resume, contrasts, reports, `pgm_arms`, `pgm_ablation`.
- `configs/`: locked experiment configs (`*_v5.yaml`, `*_v6.yaml`) and `pgm_crisismmd_clip_b16.yaml`.
- `scripts/`: suite runner, figure generator, `compare_frozen_v6.py`, `h0_from_results.py`.
- `docs/`: method documentation and proofs.
- `tests/`: CPU test suite including the double-blind anonymity gate.

## Tests

```bash
pytest
pytest tests/test_pgm.py tests/test_pgm_pipeline.py tests/test_h0_diagnostic.py
pytest tests/test_anonymity_and_clean_code.py
```

The anonymity gate rejects identity tokens, the dollar character in markdown and config files, source modules longer than 350 lines, and path hacking in `src`.

## License

See `LICENSE`.
