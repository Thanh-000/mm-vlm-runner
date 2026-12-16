# Canonical Second-Order Sufficiency (`CS²` / `mnarm`)

Official clean-room research repository for **Canonical Second-Order Sufficiency (`CS²-TF`)** — a training-free, exemplar-free, calibration-label-free analytical Bayesian framework for **Continual Multimodal Learning under Zero-Support Structural Missingness (`P_train(m ∈ M | y) = 0`)**.

- **Manuscript & Overleaf LaTeX Package:** [paper_iccv/main.tex](paper_iccv/main.tex), [paper_iccv/references.bib](paper_iccv/references.bib), [docs/ICCV_MANUSCRIPT_DRAFT.md](docs/ICCV_MANUSCRIPT_DRAFT.md)
- **Full Mathematical Proofs:** [docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md](docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md)
- **Historical Protocol & Baseline Parity Contracts:** [docs/FRAMEWORK_SPECIFICATION.md](docs/FRAMEWORK_SPECIFICATION.md), [docs/METHOD_FREEZE_ICCV.md](docs/METHOD_FREEZE_ICCV.md), [docs/AUTHOR_CODE_PARITY_ICCV.md](docs/AUTHOR_CODE_PARITY_ICCV.md)

## Paper-to-Code Nomenclature Bijection

To preserve bit-exact compatibility with locked V4/V5/V6 evaluation checkpoints, internal JSON/runner keys retain their historical identifiers while mapping 1-to-1 to the unified paper nomenclature:

| Paper Symbol | Internal Code / Checkpoint Key | Meaning |
|---|---|---|
| **`CS²-TF`** | `theta0_frozen:zero_mnar` (`SelfNormalizedBayesTransportHead`) | Training-Free Canonical Second-Order Sufficiency on frozen `θ₀` (`0` backprop, `0` exemplars, `0` `D_cal` labels) |
| **`OPCM†`** | `opcm:zero_mnar` | Corollary 1 Orthogonal Canonical Alignment `R_{m→0} ∈ O(d)` + `CS²` readout on merged `OPCM` weights |
| **`CS²-CL`** | `cs2_cl:zero_mnar` (`closed_loop_v6.py`) | Closed-Loop `E→M` LoRA + Functional Gram consolidation diagnostic arm |
| **`GDA-CLIP`** | `MultimodalGDACLIPClassifier` (`gda_clip_baseline.py`) | Verbatim ICLR'24 `GDA-CLIP` (`ks_verbatim` & `oas_norm`) extended symmetrically to two towers |
| **`D-Split` (`D-Txt`, `D-Img`)** | `P1`, `P2` | Delayed-completion multimodal protocols |
| **`Z-Split` (`Z-Txt`, `Z-Img`)** | `P3`, `P4` (`ρ = 1.0`) | Persistent Zero-Support MNAR protocols (`ℋ_obs` disconnected) |

## Core Architecture (`CS²` Pillars)

1. **Canonical `O(|Y|d + d²)` Streaming Bank (`StreamingClassBank`):** Accumulates exact Chan-Golub-LeVeque class centroids, pooled within-class scatter, and `O(d²)` paired cross-moments `(N_TI, s_T, s_I, C_TI)` in `θ₀` (`≈ 6 MB` in `float64` for `d = 512`), with `0` stored exemplars and zero Stage-2 double-counting (`bank_new_mod` / `bank_new_pair`).
2. **Dual-Sensor `Sim(d)` Conjugate Transport & Spectral-Floored Epistemic Precision (`bayes_transport.py`, `spherical_stats.py`):** Synthesizes missing `(m, y)` centroids from cone-aperture-matched Prompt and Cross-Modal Moment sensors with Leave-One-Class-Out reliability weights `w_s = r_s / (1 - r_s²)`, clamps small eigenvalues of `Σ_OAS` at participation-ratio floor `λ_eff = max(Tr(Σ²)/Tr(Σ), Tr(Σ)/d)`, forms tower-shared marginal epistemic covariance `Σ_m^{ep} = (1 - α_m) Σ_floor + α_m λ_eff I_d + σ²_{trans,m} I_d`, equalizes spherical Mahalanobis norms, and calibrates multiplicative nat-scale `τ_m > 0` (`ℓ_paired = τ_T z_T + τ_I z_I`) via all-`|Y|` tangent-projected 5-fold Stat-OOF NLL.
3. **Isometric `O(d)` Frame Re-Anchoring (`reanchor.py`, Corollary 1):** Maps drifted adapted/merged towers back into `θ₀` using unlabeled anchors `P ∪ U_cal` (`0` labels), folding with `0` extra runtime parameters into CLIP text/image projections and SigLIP text heads (plus post-pool `d × d` orthogonal rotation on SigLIP image).
4. **Cluster-Disjoint Hygiene & Anonymity Gates:** Enforces `0` `uid`/`image_sha256`/`text_sha256` overlap across `{fit, cal, dev, test}`, strict online replay, and full-repo double-blind anonymity (`tests/test_anonymity_and_clean_code.py`).

## Quickstart (Local Verification)

```bash
pip install --no-build-isolation --no-deps -e .
pytest -v
python scripts/generate_iccv_paper_figures.py --pdf-dir paper_iccv/figures
```

## Running Unified Same-Bank ICCV Evaluation (`dev`-Only)

```bash
python -m mnarm.runners.iccv_same_bank \
  --config configs/iccv_crisismmd_clip_v5.yaml \
  --seq-inputs path/to/crisismmd_seq_inputs \
  --images path/to/CrisisMMD_v2.0 \
  --out outputs/iccv_same_bank_clip \
  --protocols P4 P3 P2 P1
```

## Repository Layout

- `paper_iccv/` — Self-contained 2-column ICCV LaTeX package (`main.tex`, `iccv_review.sty`, `references.bib`, vector `figures/*.pdf`).
- `docs/` — Formal proofs (`CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md`), manuscript draft (`ICCV_MANUSCRIPT_DRAFT.md`), and protocol/parity specifications.
- `src/mnarm/core/` — Determinism, SHA-256 provenance (`RUN_LOCK.json`), atomic I/O.
- `src/mnarm/data/` — Strict split-overlap guards (`0` uid/image/text leak), GPU tensor cache, and 5 multimodal benchmarks (`crisismmd`, `disaster_m3`, `dmd`, `incidents_vqa`, `scienceqa_mm8`).
- `src/mnarm/models/` — LoRA Q/V VLM wrappers (`CLIP` / `SigLIP`), `PromptedVilt` (`RebQ`), and `blake2b` tower digests.
- `src/mnarm/methods/` — `CS²-TF` (`StreamingClassBank`, `reanchor`, `spherical_stats`, `bayes_transport`), `CS²-CL` (`closed_loop_v6`), verbatim `GDA-CLIP` (`gda_clip_baseline`), `RanPAC` / `FeCAM` (`author_analytic_cl`), `MG-CLIP`, `RebQ`, `GR-CLIP`, `14` task-vector mergers, and counterfactual `L_MNAR`.
- `src/mnarm/eval/` & `src/mnarm/runners/` — Macro-F1, `ECE`/`bECE`, Sato Excess Gini, cone drift, paired bootstrap CIs, and unified runners.
- `scripts/` & `colab/` — Publication figure generator and anonymized Colab notebook builders (pass repository/dataset URLs via form inputs or environment variables).
- `tests/` — Deterministic CPU test suite (`162` tests covering numerical invariants, data hygiene, author parity, and full-repo double-blind anonymity).
