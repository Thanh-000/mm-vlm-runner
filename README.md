# Canonical Spherical Sufficiency & Conjugate Transport (`CSS-CT` / `mnarm`)

Official clean-room research repository for **`CSS-CT` (Canonical Spherical Sufficiency & Conjugate Transport)** — a zero-exemplar, zero-calibration-label plug-and-play framework for studying **Zero-Support Missing-Not-At-Random (`P_train(M | y) = 0`)** continual multimodal VLM merging and adaptation.

For full mathematical contracts, see [docs/FRAMEWORK_SPECIFICATION.md](docs/FRAMEWORK_SPECIFICATION.md), [docs/METHOD_FREEZE_ICCV.md](docs/METHOD_FREEZE_ICCV.md), and [docs/AUTHOR_CODE_PARITY_ICCV.md](docs/AUTHOR_CODE_PARITY_ICCV.md).

## Core Architecture (`CSS-CT` v4)

1. **Canonical `O(|Y|d + d^2)` Sufficient Bank (`Pillar 1`):** Aligns each stage's newly observed modalities (`bank_new_mod`) and newly paired items (`bank_new_pair`) isometrically (`O(d)`) onto `theta_0` on `S^{d-1}`, maintaining exact Chan-Golub-LeVeque class centroids, pooled scatter, and `O(d^2)` paired cross-moments `(N_TI, s_T, s_I, C_TI)` with **`0` stored exemplars** and zero Stage-2 double-counting.
2. **Single Isometric `O(d)` Frame Re-Anchoring (`Pillar 2`):** Solves one uncentered orthogonal Procrustes map `Q*_{m->0} in O(d)` from unlabeled anchors (`P U U_cal`, `0` labels) to map adapted/merged towers back to `theta_0` with isometric norm preservation, exact weight folding on CLIP text/image and SigLIP text (`0` extra parameters) plus a post-pool `d x d` orthogonal rotation on SigLIP image (`verify_projection_weight_fold`), and partial cross-modal `I->T R@1` recovery.
3. **Conjugate Empirical-Bayes Transport & All-`|Y|` Stat-OOF `tau_m` (`Pillar 3`):** Synthesizes missing `(m, y)` centroids from unbiased cone-adjusted prompt and cross-modal moment bridges, applies spectral-floored (non-trace-preserving) epistemic covariance shrinkage `alpha_m` on partial towers plus unconditional spherical Mahalanobis norm equalization, and calibrates `tau_m` against all `|Y|` centroids purely from canonical bank sufficient statistics.
4. **Cluster-Disjoint Hygiene & Decoupled Causal Controls (`v4`):** Enforces exact `0` `uid`/`image`/`text_sha256` overlap across `{fit, cal, dev, test}`, strict online replay (`UID(B_t) subseteq UID(B_{t-1}) union UID(D_t)`), isolated per-stage RNG, decoupled `seq_tower_ce` & `theta0_frozen` controls, unconfounded `css_raw_frame` ablation, and split-pure supplementary aggregation (`mnarm-iccv-protocol-v4`).

## Quickstart (Local Verification)

```bash
pip install --no-build-isolation --no-deps -e .
pytest -v
```

## Running Unified Same-Bank ICCV Evaluation (`dev`-Only)

```bash
python -m mnarm.runners.iccv_same_bank \
  --config configs/iccv_crisismmd_clip.yaml \
  --seq-inputs path/to/crisismmd_seq_inputs \
  --images path/to/CrisisMMD_v2.0 \
  --out outputs/iccv_same_bank_clip \
  --protocols P4 P3 P2 P1

python -m mnarm.runners.iccv_same_bank \
  --config configs/iccv_crisismmd_siglip.yaml \
  --seq-inputs path/to/crisismmd_seq_inputs \
  --images path/to/CrisisMMD_v2.0 \
  --out outputs/iccv_same_bank_siglip \
  --protocols P4 P3 P2 P1
```

For Colab Web (A100 / G4 / L4), rebuild and open [colab/ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb](colab/ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb) via `python scripts/build_iccv_same_bank_colab.py`. Cross-session resume and multi-shard aggregation enforce matching hardware signatures (`gpu_name`, `amp_dtype`, `svd_device`, `torch_version`), so resumed or sharded runs must stay on the same GPU type.

## Repository Layout

- `src/mnarm/core/` — Determinism, SHA-256 provenance (`RUN_LOCK.json`), atomic I/O.
- `src/mnarm/data/` — Strict split-overlap guards (`0` uid/image/text leak), high-VRAM (`>= 36 GB`) GPU tensor cache, and 4 zero-overlap Multi-Altitude Disaster Benchmarks (`crisismmd`, `dmd`, `incidents_vqa`, `disaster_m3`).
- `src/mnarm/models/` — LoRA Q/V VLM wrappers (`CLIP` / `SigLIP`, fast processors) and collision-free `blake2b` tower digests.
- `src/mnarm/methods/` — Canonical `CSS-CT` (`StreamingClassBank`, `reanchor`, `spherical_stats`, `bayes_transport`), batched GPU/CPU `14` adapted 2023–2026 mergers (`subspace_merging`, `iterative_merging`), `GR-CLIP`, `MG-CLIP`, `PAL-RLS`, and counterfactual `L_MNAR`.
- `src/mnarm/eval/` — Macro-F1, `ECE/NLL/Brier`, Sato `Excess Gini`, cone drift `theta_deg`, paired bootstrap CIs, profiler, and 4 publication diagnostic figures (`PNG` + `PDF`).
- `src/mnarm/runners/` — Unified `iccv_same_bank`, `iccv_eval`, `iccv_report`, `crisismmd_p1_p4`, and `pilot_f1` runners.
- `tests/` — Deterministic CPU test suite verifying numerical invariants, data partition checks, selected operator reference cases, and anonymization checks.
