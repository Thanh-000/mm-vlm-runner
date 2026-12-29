# PGM component ablation

## Goal

Separate the contribution of each PGM component to paired Macro-F1, zero-support unimodal recall (ZS-Uni) and calibration, against the original OPCM and against the full PGM.

## Components

| Component | Switch | Variants that isolate it |
|---|---|---|
| Kernel-selected coefficients (equation 4) | `use_eps` | `pgm_no_eps` against `pgm_full` |
| Exposure weights γ_t | `use_gamma` | `pgm_no_gamma` against `pgm_full` |
| Group granularity | `group_by`: tower, layer, tensor | `pgm_tower`, `pgm_full`, `pgm_tensor` |
| Ridge strength | `lam` | `pgm_lam_low` (0.1), `pgm_full` (1), `pgm_lam_high` (10) |
| Rotation fold | existing reanchor | `encoder_preservation.unseen_prompt_reanchored_f1` against `unseen_prompt_vs_theta0_f1` in every arm |
| Group-Procrustes consensus, shift filling | none | Not part of this ablation: unit-tested only |

Reading rules: `pgm_no_eps` is OPCM with exposure weights, so `pgm_no_eps` against `opcm` isolates γ. `pgm_no_gamma` against `opcm` isolates the kernel coefficients. A variant that differs from `pgm_full` by less than the seed spread is not a component with demonstrated effect.

## Running

```bash
python -m mnarm.runners.pgm_ablation \
  --config configs/pgm_crisismmd_clip_b16.yaml \
  --seq-inputs path/to/crisismmd_seq_inputs \
  --images path/to/CrisisMMD_v2.0 \
  --out outputs/pgm_ablation \
  --protocols P4 P3 P2 P1 \
  --seeds 11 12 13
```

Options: `--variants` (subset of the default variant names), `--resume` (skip seeds whose results exist), `--summarize-only` (rebuild tables only). Each seed runs `run_iccv_same_bank` into `outputs/pgm_ablation/seed11` and so on, with `arms_subset` equal to `theta0_frozen`, `opcm` and the chosen variants. The experts are trained once per seed and shared by all arms.

A single-run alternative that skips the driver is the plain same-bank command from the README with the same config.

## Outputs

- `PGM_ABLATION.csv` (all columns) and `PGM_ABLATION.md` (paired F1, ZS-Uni, bECE and their differences) in the output folder. One row per arm, averaged over the protocol and seed cells available, with columns for paired F1, ZS-Uni, bECE, early and late recall, unseen-prompt F1 before and after reanchoring, the number of cells, and differences against OPCM and against `pgm_full`.
- Per-seed `ICCV_PROTOCOL_RESULTS.json` with, for each PGM arm, `pgm_trace` (stage, γ and selected α per group, per tower) and `pgm_spec`.
- Existing paired contrasts (`pgm_full_minus_opcm`, `pgm_full_minus_pgm_no_eps`, `pgm_full_minus_pgm_no_gamma`, `pgm_full_minus_pgm_tower`, `pgm_full_minus_pgm_tensor`) with bootstrap intervals and Holm-Bonferroni correction.

## Metrics

| Metric | Source field | Role |
|---|---|---|
| Paired Macro-F1 | `regimes.zero_mnar.paired.macro_f1` | Main accuracy |
| Text-only, image-only Macro-F1, three-view mean, worst view | same regime, other views | Missing-modality behaviour |
| ZS-Uni | `summary.zero_support_unimodal_recall` | Zero-support classes, the target of coefficient selection |
| Early, late, missing-modality recall | `paired.early_recall`, `late_recall` | Forgetting and plasticity |
| Worst-class F1, prediction Gini, 7-class F1, accuracy | paired block | Class balance |
| ECE, bECE, NLL, Brier | paired block | Calibration |
| Retrieval R@1 and reanchored retrieval | `encoder_preservation` | Encoder quality |
| Cone drift (angle, top-1 explained variance) | `cone_drift.text`, `cone_drift.image` | Drift geometry, input to H0 |
| Unseen-prompt F1, reanchored | `encoder_preservation` | H0-lite |
| Per-stage trajectory | `iccv_trajectory` | Stage-wise behaviour |
| Compute | profiler record `merge:<arm>` | Cost of the coefficient search |

Metrics available in the repository but not yet aggregated by the ablation driver can be read from the per-seed JSON.

## Interpretation and caveats

- Seed spread: run at least three seeds. Row-resample bootstrap with fixed models does not measure training variance.
- Cost: each coefficient evaluation applies a candidate delta to the model and encodes the anchors, so the cost grows with grid size, number of groups and sweeps. `pgm_tensor` is the most expensive variant.
- If every selected α in `pgm_trace` equals 1, the kernel term had no effect and PGM equals OPCM with exposure weights. This happened in the mock tests and is not informative about real data.
- The mock pipeline test checks that the ablation tables can be built and that `pgm_plain` matches `opcm`. It does not validate any performance claim.
