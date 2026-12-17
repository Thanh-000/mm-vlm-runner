# Canonical Second-Order Sufficiency (`CS²` / `mnarm`)

Official anonymous code repository for **Canonical Second-Order Sufficiency (`CS²-TF`)** — a training-free, exemplar-free, calibration-label-free analytical Bayesian framework for **Continual Multimodal Learning under Zero-Support Structural Missingness (`P_train(m ∈ M | y) = 0`)**.

- **Full Mathematical Proofs:** [docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md](docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md)
- **Baseline Implementation Parity:** [docs/AUTHOR_CODE_PARITY_ICCV.md](docs/AUTHOR_CODE_PARITY_ICCV.md)

## Paper-to-Code Nomenclature Bijection

To preserve exact compatibility with locked evaluation checkpoints, internal JSON/runner keys map 1-to-1 to the paper nomenclature:

| Paper Symbol | Internal Code / Checkpoint Key | Meaning |
|---|---|---|
| **`CS²-TF`** | `theta0_frozen:zero_mnar` (`SelfNormalizedBayesTransportHead`) | Training-Free Canonical Second-Order Sufficiency on frozen `θ₀` (`0` backprop, `0` exemplars, `0` `D_cal` labels) |
| **`OPCM†`** | `opcm:zero_mnar` | Corollary 1 Orthogonal Canonical Alignment `R_{m→0} ∈ O(d)` + `CS²` readout on merged `OPCM` weights |
| **`CS²-CL`** | `cs2_cl:zero_mnar` (`closed_loop_v6.py`) | Closed-Loop `E→M` LoRA + Functional Gram consolidation diagnostic arm |
| **`GDA-CLIP`** | `MultimodalGDACLIPClassifier` (`gda_clip_baseline.py`) | Two-tower GDA-CLIP adaptation (KS estimator or OAS control, fixed or calibrated alpha) |
| **`D-Split` (`D-Txt`, `D-Img`)** | `P1`, `P2` | Delayed-completion multimodal protocols |
| **`Z-Split` (`Z-Txt`, `Z-Img`)** | `P3`, `P4` (`ρ = 1.0`) | Persistent Zero-Support MNAR protocols (`ℋ_obs` disconnected) |

## Core Architecture (`CS²` Pillars)

1. **Canonical `O(|Y|d + d²)` Streaming Bank (`StreamingClassBank`):** Accumulates exact Chan-Golub-LeVeque class centroids, pooled within-class scatter, and `O(d²)` paired cross-moments `(N_TI, s_T, s_I, C_TI)` in `θ₀` (`≈ 6 MB` in `float64` for `d = 512`), with `0` stored exemplars and zero Stage-2 double-counting (`bank_new_mod` / `bank_new_pair`).
2. **Dual-Sensor `Sim(d)` Conjugate Transport & Spectral-Floored Epistemic Precision (`bayes_transport.py`, `spherical_stats.py`):** Synthesizes missing `(m, y)` centroids from cone-aperture-matched Prompt and Cross-Modal Moment sensors with Leave-One-Class-Out reliability weights `w_s = r_s / (1 - r_s²)`, clamps small eigenvalues of `Σ_OAS` at participation-ratio floor `λ_eff = max(Tr(Σ²)/Tr(Σ), Tr(Σ)/d)`, forms tower-shared marginal epistemic covariance `Σ_m^{ep} = (1 - α_m) Σ_floor + α_m λ_eff I_d + σ²_{trans,m} I_d`, equalizes spherical Mahalanobis norms, and calibrates multiplicative nat-scale `τ_m > 0` (`ℓ_paired = τ_T z_T + τ_I z_I`) via all-`|Y|` tangent-projected 5-fold Stat-OOF NLL.
3. **Isometric `O(d)` Frame Re-Anchoring (`reanchor.py`, Corollary 1):** Maps drifted adapted/merged towers back into `θ₀` using unlabeled anchors `P ∪ U_cal` (`0` labels), folding with `0` extra runtime parameters into CLIP text/image projections and SigLIP text heads (plus post-pool `d × d` orthogonal rotation on SigLIP image).
4. **Split checks:** Reject duplicate sample IDs. Preserve official evaluation splits and audit image-content overlap separately. In the checked CrisisMMD v2.0 release, 48 of 2,237 dev rows share image bytes with train (43 distinct SHA-256 values). Report the official score alongside `unseen_image_content` on 2,189 retained rows and check class support. This sensitivity analysis only removes exact duplicates.

## Quickstart (Local Verification)

```bash
pip install --no-build-isolation --no-deps -e .
pytest -v
python scripts/generate_iccv_paper_figures.py --pdf-dir figures
```

## Running Unified Same-Bank Evaluation (`dev`-Only)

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

## Repository Layout

- `src/mnarm/core/` — Determinism, SHA-256 provenance (`RUN_LOCK.json`), atomic I/O.
- `src/mnarm/data/` — Dataset-specific overlap checks and sensitivity reports, GPU tensor cache, and 5 multimodal benchmarks (`crisismmd`, `disaster_m3`, `dmd`, `incidents_vqa`, `scienceqa_mm8`).
- `src/mnarm/models/` — LoRA Q/V VLM wrappers (`CLIP` / `SigLIP`), `PromptedVilt` (`RebQ`), and `blake2b` tower digests.
- `src/mnarm/methods/` — `CS²-TF` (`StreamingClassBank`, `reanchor`, `spherical_stats`, `bayes_transport`), `CS²-CL` (`closed_loop_v6`), adapted `GDA-CLIP` (`gda_clip_baseline`), `RanPAC` / `FeCAM` (`author_analytic_cl`), `MG-CLIP`, `RebQ`, `GR-CLIP`, `14` task-vector mergers, and counterfactual `L_MNAR`.
- `src/mnarm/eval/` & `src/mnarm/runners/` — Macro-F1, `ECE`/`bECE`, Sato Excess Gini, cone drift, paired bootstrap CIs, and unified runners.
- `configs/` — Locked YAML experiment configs across 5 benchmarks × 4 dual-encoder backbones (`*_v5.yaml`) and closed-loop diagnostics (`*_v6.yaml`).
- `scripts/` — Experiment suite runner (`run_v5_author_parity_suite.py`) and vector figure generator (`generate_iccv_paper_figures.py`).
- `docs/` — Formal proofs (`CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md`) and baseline parity specification (`AUTHOR_CODE_PARITY_ICCV.md`).
- `tests/` — Deterministic CPU test suite verifying mathematical invariants, baseline parity, closed-loop diagnostics, and double-blind anonymity.
