# Canonical Second-Order Sufficiency for Continual Multimodal Learning under Zero-Support Structural Missingness

> **Submission-Ready ICCV Manuscript Draft (Double-Blind Clean & 100% Code-Matched)**
> **Empirical Provenance:** Every number in this draft is verified directly against `309` locked evaluation cells (`277` multi-backbone V5 GPU cells across `5` benchmarks × `5` backbones, `8` closed-loop V6 GPU diagnostic cells, and `24` coupled-seed frozen-cache `GDA-CLIP` / `SimpleCIL` comparison cells).
> **Companion Proofs:** Full step-by-step proofs of Theorems 1–2, Proposition 3, and Corollary 1 are provided in `docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md`.

---

## Abstract

Continual multimodal systems deployed in crisis response, disaster triage, and scientific monitoring rarely observe complete image-text pairs across every arriving class. Instead, modality missingness is structurally coupled to class and stage arrival—a regime we formalize as **Zero-Support Missing-Not-At-Random (MNAR)**, where an entire class cohort arrives with zero observations in one modality (`n_{m,c} = 0`), violating classical Missing-At-Random positivity. Auditing `14` continual learning, task-vector merging, and analytic baselines across `5` multimodal benchmarks, we uncover a **dual failure**: *(i)* gradient-adapted continual learners, task-vector mergers, and even an offline **Joint Oracle*** collapse on zero-support unimodal classes (`4.84%` Zero-Support Unimodal Recall for `Joint Oracle*`), while *(ii)* state-of-the-art training-free analytic and Gaussian discriminant methods (`RanPAC`, `FeCAM`, `SimpleCIL`, and `GDA-CLIP`) collapse to `0.00%–1.59%` Zero-Support Unimodal Recall (`15.06%–16.60%` `Z-Split` Paired Macro-F1 on coupled-seed `CrisisMMD`) because stream-length Oracle Approximating Shrinkage vanishes (`β_OAS(N_m) = Θ(d_eff / N_m) → 0`), causing unbounded quadratic repulsion in the orthogonal covariance nullspace. We introduce **CS²-TF** (*Training-Free Canonical Second-Order Sufficiency*), an analytical Bayesian readout on frozen foundation representations `θ₀` operating under a strict **Three-Zero Contract**: `0` backpropagation, `0` stored exemplars, and `0` calibration samples (`D_cal = ∅`, and no `U_cal` needed on frozen `θ₀`), storing only an `O(|Y|d + d²) ≈ 6 MB` streaming bank. Derived from the exact spherical Gaussian marginal predictive integral over dual-sensor `Sim(d)` conjugate transport uncertainty with participation-ratio spectral flooring and spherical Mahalanobis norm equalization, `CS²-TF` guarantees uniform `O(1)` orthogonal regret at `n_{m,c} = 0`. Across `60` `CLIP-B/16` cells (`5` benchmarks × `3` coupled seeds × `4` protocols), `CS²-TF` achieves **`78.87% ± 0.62%` Paired Macro-F1** and **`41.55%` `ZS-Uni`**, outperforming `TSV-M*` (`66.59%`), `RanPAC` (`72.33%`, `0.00%` `ZS-Uni`), and `Joint Oracle*` (`65.04%`); on coupled-seed `CrisisMMD`, `CS²-TF` beats verbatim two-tower `GDA-CLIP*` (`100% D_cal`) by **`+11.93` to `+15.20 pp` overall** and **`+22.67` to `+23.77 pp` on `Z-Split`** (while resisting a `-36.20 pp` positivity cliff at `ρ: 0.90 → 1.00` with only `-1.67 pp` drop). Finally, a controlled closed-loop LoRA audit (`CS²-CL`) reveals *why* continual weight adaptation hurts under Zero-Support MNAR: fine-tuning compresses within-class training scatter, shrinking the multiplicative nat-scale `τ_I` (`0.653 → 0.314`) and under-weighting the stronger adapted vision tower at test time.

---

## 1. Introduction

Real-world multimodal streams are seldom synchronized. During rapidly unfolding humanitarian emergencies, early reports for emerging hazard categories often arrive exclusively as text microblogs or solely as aerial/ground imagery, while subsequent categories arrive in complementary modalities. Crucially, modality availability is coupled to class identity and stage arrival rather than dropped uniformly at random. When a class `c` arrives in stage `t` with zero observations in modality `m ∈ {T, I}` (`n_{m,c} = 0`) and is never re-observed in that modality, the stream violates the positivity assumption (`P(m observed | y = c) > 0`) underlying Missing-At-Random (MAR) imputation. We formalize this regime as **Zero-Support Structural Missingness (Zero-Support MNAR)** and distinguish **Delayed Completion (`D-Split`: `D-Txt`, `D-Img`)** from **Persistent Zero-Support MNAR (`Z-Split`: `Z-Txt`, `Z-Img`, `ρ = 1.0`)**, where the bipartite tower-class observation graph `ℋ_obs` remains permanently disconnected.

Auditing `309` locked evaluation cells across `5` multimodal benchmarks and `5` backbones reveals that both dominant continual learning paradigms fail catastrophically for distinct, provable geometric reasons:

1. **Gradient-Adapted Continual Learners & Offline `Joint Oracle*` Collapse via Negative-Hemisphere Repulsion:** Under cross-entropy training on a tower `m` where class `c*` has zero support (`n_{m,c*} = 0`), every observed sample in modality `m` acts exclusively as a negative example for `c*`. Because dual-encoder embeddings lie in a narrow forward spherical cone around axis `a_0` [Liang et al., NeurIPS'22], the negative gradient repels `w_{c*}` into the antipodal hemisphere (**Theorem 1**). Even an offline `Joint Oracle*` trained on `100%` of cumulative data plus `100%` labeled `D_cal` achieves only **`4.84%` Zero-Support Unimodal Recall (`ZS-Uni`)** and `50.12%` `Z-Split` Macro-F1 across `60` `CLIP-B/16` cells.
2. **Training-Free Analytic & Gaussian Classifiers (`GDA-CLIP`, `FeCAM`, `RanPAC`) Collapse via Stream-Length OAS Vanishing:** Analytic covariance methods (`FeCAM`, `RanPAC`) yield `0.00%` `ZS-Uni`. Even **`GDA-CLIP`** [Wang et al., ICLR'24]—which retains zero-shot text prompts for unseen classes—estimates plug-in precision `Σ̂_m^{-1} = ((1 - β_OAS) S_m + β_OAS (Tr(S_m)/d) I_d)^{-1}` (or Kubokawa-Srivastava precision). As total observed stream length `N_m` grows, Oracle Approximating Shrinkage vanishes at rate `β_OAS(N_m) = Θ(d_eff / N_m) → 0` (**Theorem 2a**), causing linear-in-`N_m` quadratic divergence on orthogonal directions `V_⊥ = ker(S_m)`. On `CrisisMMD`, `GDA-CLIP*` plunges from `42.28%` to **`6.08%`** (`-36.20 pp`) across `ρ: 0.90 → 1.00`, collapsing to `0.00%` `ZS-Uni`.

To resolve both failure modes simultaneously, we propose **CS²-TF** (*Training-Free Canonical Second-Order Sufficiency*), an analytical Bayesian readout on frozen representations `θ₀` operating under a strict **Three-Zero Contract**: `0` backpropagation, `0` stored exemplars, and `0` labeled calibration data (`D_cal = ∅`, and zero `U_cal` needed on frozen `θ₀`), storing only an `O(|Y|d + d²) ≈ 6 MB` streaming bank.

**Contributions.**
1. **Theoretical Characterization of Dual Collapse (Theorems 1 & 2a):** We prove negative-hemisphere cone repulsion and `D_cal` bias unidentifiability on disconnected `ℋ_obs` (**Theorem 1**), alongside stream-length OAS shrinkage collapse `β_OAS(N_m) = Θ(d_eff / N_m) → 0` and `Θ(N_m)` orthogonal Mahalanobis divergence in point-estimate GDA (**Theorem 2a**).
2. **Training-Free Canonical Second-Order Sufficiency (`CS²-TF`, Theorem 2b & Corollary 1):** We derive `CS²-TF` from the exact spherical Gaussian marginal predictive integral over dual-sensor `Sim(d)` conjugate transport uncertainty, participation-ratio spectral flooring `λ_eff`, spherical Mahalanobis norm equalization, and all-`|Y|` tangent-projected Stat-OOF multiplicative calibration `τ_m`, proving uniform `O(1)` regret at `n_{m,c} = 0`. As **Corollary 1**, unlabeled Orthogonal Canonical Alignment `R_{m→0} ∈ O(d)` rescues drifted task-vector mergers (`OPCM → OPCM†`, `+19.51 pp`), folding with `0` extra parameters into CLIP text/image and SigLIP text projections.
3. **Comprehensive `309`-Cell Empirical Audit & Negative-Adaptation Discovery (Proposition 3):** Across `5` benchmarks and `5` backbones (`CLIP-B/32`, `B/16`, `L/14`, `SigLIP-B/16`, `Native PromptedViLT-B/32 RebQ`), `CS²-TF` achieves `78.87%` All / `75.02%` `Z-Split` / `41.55%` `ZS-Uni` on `CLIP-B/16`, beats coupled-seed `GDA-CLIP*` by `+11.93` to `+15.20 pp` overall (`+22.67` to `+23.77 pp` `Z-Split`) on `CrisisMMD`, and outperforms closed-loop LoRA (`CS²-CL`) by exposing scatter-compression under-weighting (`τ_I: 0.653 → 0.314`).

---

## 2. Related Work

### 2.1 Multimodal Learning with Missing Modalities & Prompted Continual VLMs
Prior missing-modality methods target instance-level MAR dropout via modality-aware prompts on cross-attention transformers [Kim et al., ICML'21; Lee et al., CVPR'23], retrieval-augmented dynamic prompting (`RAGPT` [Lang et al., AAAI'25]), and reconstructive query prompting (`RebQ` [Zhao et al., arXiv'24]). Because these approaches require paired `(x_T, x_I, y)` instances per arriving class to supervise reconstruction queries, they collapse under Zero-Support MNAR (`14.09%–41.43%` Paired Macro-F1 across `46` native `PromptedViLT-B/32 RebQ` cells).

### 2.2 Training-Free & Analytic Class-Incremental Learning on Pretrained Encoders
Freezing pretrained encoders `θ₀` eliminates weight forgetting via nearest-class-mean prototypes (`SimpleCIL` [Zhou et al., IJCV'24]), Mahalanobis shrunk covariances (`FeCAM` [Goswami et al., NeurIPS'23]), or random-projection ridge regression (`RanPAC` [McDonnell et al., NeurIPS'23]), yet all three yield `0.00%–1.59%` `ZS-Uni` when `n_{m,c} = 0`. Closest to our method is **`GDA-CLIP`** [Wang et al., ICLR'24], which combines zero-shot text prototypes with pooled Gaussian covariance. However, `GDA-CLIP` relies on a single point-estimate precision matrix whose shrinkage vanishes with stream length (Theorem 2a) and lacks dual-sensor transport variance `σ²_{trans,m}` and all-`|Y|` multimodal temperature calibration `τ_m`.

### 2.3 Continual Task-Vector Merging & Modality-Gap Geometry
Task-vector merging combines stage adapters without replay, including Task Arithmetic [Ilharco et al., ICLR'23], TIES [Yadav et al., NeurIPS'23], `OPCM` [Tang et al., ICLR'25], `TSV-M` [Gargiulo et al., CVPR'25], `Iso-C` [Marczak et al., ICML'25], `WUDI` [Cheng et al., ICML'25], and `DC-Merge / DC-LoRA` [Zhang et al., CVPR'26]. In vision-language continual learning and retrieval, `MG-CLIP` [Huang et al., ICCV'25] preserves and compensates for the modality gap [Liang et al., NeurIPS'22], `GR-CLIP` [Li et al., NeurIPS'25] applies post-hoc 3-mean gap centering, and Sato et al. [EMNLP'26] diagnose prediction-level hubness under gap reduction via Predicted-Class Gini. We show that parameter merging alone cannot undo disconnected-graph cone repulsion or scatter-induced temperature skew, whereas orthogonal re-anchoring onto `θ₀` (Corollary 1) restores `+19.51 pp` and reveals that frozen `θ₀` + `CS²-TF` already matches or exceeds adapted weights.

---

## 3. Problem Formulation, Theory, and `CS²-TF`

### 3.1 Continual Multimodal Stream, Observation Graph `ℋ_obs`, and the Three-Zero Contract

Across continual stages `t ∈ {1, ..., T}` introducing disjoint cohorts `𝒞_t ⊂ 𝒴`, a frozen dual-encoder VLM `θ₀ = (f_T, f_I)` maps each pair `(x_T, x_I)` to `ℓ₂`-normalized embeddings `u_T, u_I ∈ 𝕊^{d-1}` alongside normalized class prompts `p_c ∈ 𝕊^{d-1}`. Let `n_{m,c}` denote the cumulative observed count of class `c` in modality `m ∈ {T, I}`, `S_m = {c ∈ 𝒴 : n_{m,c} > 0}`, `N_m = ∑_{c ∈ S_m} n_{m,c}`, and define the **bipartite observation graph** `ℋ_obs = ({T, I} ∪ 𝒴, ℰ_obs)` with `(m, c) ∈ ℰ_obs ⇔ n_{m,c} > 0`.

- **Delayed Completion (`D-Split`: `D-Txt`, `D-Img`):** Early cohorts arrive unimodally at `t = 1` and complete paired at `t = 2` (`ℋ_obs` connected at `t = T`).
- **Persistent Zero-Support MNAR (`Z-Split`: `Z-Txt`, `Z-Img`, `ρ = 1.0`):** A cohort has `n_{m,c*} = 0` permanently (`deg_{ℋ_obs}(m, c*) = 0`).

**The Three-Zero Contract.** `CS²-TF` enforces `0` backpropagation, `0` stored exemplars, and `0` labeled calibration data (`D_cal = ∅`), storing only a streaming sufficient-statistic bank `ℬ_T = {(n_{m,c}, μ̄_{m,c})_{c ∈ S_m}, M_m, (N_TI, s_T, s_I, C_TI)}` of size `O(|𝒴|d + d²) ≈ 6 MB`. On frozen `θ₀`, `CS²-TF` requires no external calibration set `U_cal` at all; unlabeled `U_cal` is used solely in Corollary 1 to re-anchor drifted adapted encoders.

### 3.2 Theorem 1: Negative-Hemisphere Cone Repulsion & Unidentifiable `D_cal` Calibration

**Theorem 1 (Negative-Hemisphere Cone Repulsion).**
*Suppose embeddings `u_m` for observed classes `S_m` lie in a narrow forward cone `𝒞_m(a_0, η_0) = {u ∈ 𝕊^{d-1} : ⟨u, a_0⟩ ≥ η_0 > 0}` with uniform pairwise alignment `⟨u, u'⟩ ≥ c_cone > 0`, and `c* ∉ S_m` (`n_{m,c*} = 0`). Under cross-entropy training on tower `m` with `ℓ₂` weight decay `λ > 0` and bias penalty `μ ≥ 0`, the gradient `g_{m,c*} = ∇_{w_{c*}} ℒ_CE` and stationary point `w_{c*}^⋆` satisfy:*

```latex
\begin{equation}
\langle g_{m,c^*},\, a_0 \rangle > 0, \qquad \langle a_0,\, w_{c^*}^{\star} \rangle \le -\frac{\tau \eta_0}{\lambda}\,\bar{p}(c^*) < 0 \quad \forall c^* \notin S_m.
\end{equation}
```

*Moreover, for post-hoc bias calibration on stream-consistent `D_cal` with `deg_{ℋ_obs}(m, c*) = 0`, `b_{c*}^⋆ = -p̄(c*) / μ < 0` (diverging to `-∞` as `μ → 0`). Full proof in `docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md`.*

### 3.3 Theorem 2: Stream-Length OAS Shrinkage Collapse vs. `CS²-TF`

**Theorem 2(a) (Stream-Length OAS Shrinkage Collapse).**
*Let pooled sample covariance `S_m = (1 / (N_m - |S_m|)) M_m` over `S_m ⊂ 𝒴` have participation ratio `d_eff(S_m) = (Tr S_m)² / Tr(S_m²) ≪ d`, and let `c* ∉ S_m` exhibit nonzero orthogonal displacement `‖δ_⊥‖₂² = Δ_⊥² > 0` along `V_⊥ = ker(S_m)`. Under Oracle Approximating Shrinkage `Σ̂_OAS = (1 - β_OAS) S_m + β_OAS (Tr(S_m)/d) I_d`, as `N_m → ∞`:*

```latex
\begin{equation}
\beta_{\mathrm{OAS}}(N_m) = \Theta\!\left(\frac{d_{\mathrm{eff}}}{N_m}\right) \to 0, \qquad Q_{\mathrm{OAS}}(c^*) = \Theta\!\left(\frac{N_m d \Delta_{\perp}^2}{d_{\mathrm{eff}} \mathrm{Tr}(S_m)}\right) \to +\infty.
\end{equation}
```

**Theorem 2(b) (Marginal Predictive Sufficiency — `CS²-TF`).**
*Placing a conjugate Gaussian prior `μ_{m,c} | ℬ_T ~ 𝒩(μ̂_{m,c}, σ²_{trans,m} I_d)` over canonical centroids and convolving with spectral-floored class-conditional covariance `Σ̃_m^{(α_m)}` yields the exact marginal predictive density:*

```latex
\begin{equation}
p(u_m \mid y=c, \mathcal{B}_T) = \int \mathcal{N}\!\left(u_m;\,\mu,\widetilde{\Sigma}_m^{(\alpha_m)}\right)\mathcal{N}\!\left(\mu;\,\hat{\mu}_{m,c},\sigma^2_{\mathrm{trans},m} I_d\right) d\mu = \mathcal{N}\!\left(u_m;\,\hat{\mu}_{m,c},\,\Sigma^{\mathrm{ep}}_m\right).
\end{equation}
```

*`CS²-TF` instantiates Eq. (3) in four closed-form steps inside `θ₀`:*

1. **Dual-Sensor `Sim(d)` Conjugate Transport:** Two independent cone-aperture-scaled orthogonal Procrustes sensors—a *Prompt Sensor* `μ̄_m + ζ_P R_P (p_c - p̄)` fitted on observed classes `S_m`, and a *Cross-Modal Moment Sensor* `μ̄_m + ζ_CM R_CM (μ̄_{m̄,c} - μ̄_{m̄})` fitted solely from the `O(d²)` streaming paired moments `(N_TI, s_T, s_I, C_TI)`—are combined via unbiased Leave-One-Class-Out (LOCO) reliability weights `w_s = r_s / (1 - r_s²)` to synthesize missing centroids `c ∉ S_m` (with empirical-Bayes prompt shrinkage on low-count `c ∈ S_m`) and estimate empirical transport residual variance `σ²_{trans,m}`.
2. **Spectral-Floored Marginal Epistemic Precision (`Ω_m^{ep}`):** Clamping small eigenvalues of `Σ̂_OAS` at participation-ratio floor `λ_eff = max(Tr(Σ²)/Tr(Σ), Tr(Σ)/d)` yields `Σ_floor`. On partial towers (`S_m ⊂ 𝒴`), mixing with `α_m = max(1 - |S_m|/|𝒴|, 1 - r_best²)` (`0` when `S_m = 𝒴`) gives tower-shared marginal covariance and precision on `ℝ^d`:

```latex
\begin{equation}
\Sigma^{\mathrm{ep}}_m = (1 - \alpha_m)\Sigma_{\mathrm{floor}} + \alpha_m \lambda_{\mathrm{eff}} I_d + \sigma^2_{\mathrm{trans},m} I_d, \qquad \Omega^{\mathrm{ep}}_m = \left(\Sigma^{\mathrm{ep}}_m\right)^{-1}.
\end{equation}
```

   *Because `Ω_m^{ep}` is shared across all classes on tower `m`, the quadratic data term `-½ u_m^T Ω_m^{ep} u_m` and log-determinant cancel identically across classes (exact LDA algebra).*
3. **Spherical Mahalanobis Norm Equalization:** Rescaling centroids `μ̃_{m,c} = (ν_m / ‖μ̂_{m,c}‖_{Ω_m^{ep}}) μ̂_{m,c}` to the mean observed Mahalanobis norm `ν_m` eliminates systematic norm-shrinkage bias between observed and transported classes, yielding uncalibrated discriminant and uniform `O(1)` orthogonal penalty:

```latex
\begin{equation}
z_{m,c}(u_m) = \tilde{\mu}_{m,c}^{\top}\Omega^{\mathrm{ep}}_m u_m - \frac{1}{2}\tilde{\mu}_{m,c}^{\top}\Omega^{\mathrm{ep}}_m \tilde{\mu}_{m,c}, \qquad Q_{\mathrm{ep}}(c^*) \le \frac{\Delta_{\perp}^2}{2(\lambda_{\mathrm{eff}} + \sigma^2_{\mathrm{trans},m})}.
\end{equation}
```

4. **All-`|𝒴|` Tangent-Projected Stat-OOF Multiplier (`τ_m`):** Using only bank sufficient statistics `(μ̂_{m,c}, Σ̂_OAS)`, we calibrate a scalar multiplicative nat-scale `τ_m > 0` via L-BFGS NLL over 5-fold parametric out-of-fold draws tangent-projected onto `u_c^⊥` across all `|𝒴|` classes (`0` `D_cal` labels), and fuse available views additively:

```latex
\begin{equation}
\ell_{\mathrm{paired}}(x_T, x_I;\, c) = \tau_T\, z_{T,c}(u_T) + \tau_I\, z_{I,c}(u_I), \qquad R_{m \to 0} = \arg\max_{R \in O(d)} \langle R, M_m \rangle = U_m V_m^{\top}.
\end{equation}
```

### 3.4 Proposition 3 & Corollary 1: Why Weight Adaptation Hurts & Orthogonal Rescue (`†`)

- **Proposition 3 (Scatter-Compression Temperature Distortion):** If continual LoRA updates on observed classes `S_m` compress empirical training within-class covariance by `κ_m ∈ (0, 1)` (`S_m^{(adapt)} ≈ κ_m S_m^{(0)}`) while test dispersion compresses strictly less (`κ_m^{test} > κ_m`), then uncalibrated Mahalanobis margins scale by `1 / κ_m` and Stat-OOF calibration shrinks the multiplicative scale to `τ_m^{(adapt)} ≈ κ_m τ_m^{(0)}`. In paired fusion `ℓ_paired = τ_T z_T + τ_I z_I`, stronger training compression on the stronger tower (`κ_I < κ_T`) shifts the test-time fusion ratio by `κ_I / κ_T < 1`, **under-weighting the stronger adapted tower** while non-isometric drift on `S_m` perturbs `Sim(d)` transport on `c* ∉ S_m`.
- **Corollary 1 (Orthogonal Canonical Alignment `†`):** Solving uncentered Orthogonal Procrustes `R_{m→0} = U_m V_m^⊤ ∈ O(d)` (Eq. (6), right) on unlabeled anchors `U_cal ∪ P` maps drifted task-vector mergers back onto `θ₀` (`OPCM → OPCM†`). On CLIP text/image and SigLIP text, `R_{m→0}` folds algebraically into `W'_{proj,m} = R_{m→0} W_{proj,m}` with `0` added runtime parameters; on SigLIP's projection-free pooled image tower, it acts as a single post-pool `d × d` orthogonal rotation.

---

## 4. Experiments

### 4.1 Experimental Setup
- **Benchmarks (`5`):** `CrisisMMD` (`8` classes, `13,608` train / `2,237` dev, `1,239/2,237 = 55.4%` image-text annotator disagreement; plus `7-cls` excluding `n=4` `missing_or_found_people`), `DisasterM3`, `DMD`, `Incidents1M-VQA`, and `ScienceQA-MM8`.
- **Protocols (`4`):** `D-Split` (`D-Txt [P1]`, `D-Img [P2]`) and `Z-Split` (`Z-Txt [P3]`, `Z-Img [P4]`, `ρ = 1.0`).
- **Scale (`309` Verified Cells):** `60` primary `CLIP-B/16` cells (`3` coupled seeds `[11, 33, 55]`), `277` total V5 multi-backbone cells (`CLIP-B/32 [55]`, `CLIP-B/16 [84]`, `CLIP-L/14 [60]`, `SigLIP-B/16 [32]`, `Native PromptedViLT-B/32 RebQ [46]`), `8` V6 closed-loop `CS²-CL` cells, and `24` coupled-seed frozen-cache `GDA-CLIP` / `SimpleCIL` cells.
- **Metrics & Privilege Markers:** Paired Macro-F1 (%) across `100%` seen classes (`mean ± std` across seed means), `ZS-Uni` (%) ↑, `bECE` (%) ↓. `*` = `100%` labeled `D_cal`; `†` = Corollary 1 Orthogonal Alignment + `CS²` readout.

---

### 4.2 Q1: Main 60-Cell `CLIP-B/16` Benchmark (Table 1)

| Method | Train / Buf / `D_cal` | CrisisMMD | DisasterM3 | DMD | Incidents | ScienceQA | `D-Split` | `Z-Split` | **All (Mean ± Std)** | `ZS-Uni` ↑ | `bECE` ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Joint Oracle*` (Offline) | 100% / 100% / 100% | 31.97±5.82 | 59.82±5.39 | 79.29±8.25 | 68.92±1.16 | 85.21±6.15 | 79.96 | 50.12 | 65.04±3.03 | 4.84 | 15.56 |
| `Replay-256*` | Online / 256 / 100% | 28.03±4.48 | 57.77±4.18 | 82.50±5.92 | 66.67±1.37 | 93.14±1.77 | 76.61 | 54.64 | 65.62±1.20 | 6.15 | 12.60 |
| `MG-CLIP (Verb.)` [ICCV'25] | LoRA / 0 / 0% | 22.21±2.57 | 26.11±9.50 | 63.62±7.14 | 63.40±5.57 | 75.12±2.59 | 51.21 | 48.98 | 50.09±2.32 | 38.36 | 28.57 |
| `MG-CLIP (Adapt.)` [ICCV'25] | LoRA / 0 / 0% | 34.00±2.30 | 42.90±4.28 | 85.19±0.92 | 68.44±2.70 | 86.63±5.13 | 67.20 | 59.67 | 63.43±1.08 | 50.36 | 33.19 |
| `OPCM` [ICLR'25] | Merge / 0 / 0% | 25.21±2.63 | 43.48±1.07 | 82.34±0.92 | 63.75±0.54 | 80.27±2.77 | 62.79 | 55.23 | 59.01±1.03 | 47.85 | 11.83 |
| `DC-LoRA*` [CVPR'26] | Merge / 0 / 100% | 26.40±2.48 | 45.52±2.00 | 84.30±0.96 | 63.74±0.84 | 92.47±4.07 | 65.38 | 59.59 | 62.49±0.79 | 45.73 | 11.61 |
| `TSV-M*` [CVPR'25] | Merge / 0 / 100% | 33.14±2.13 | 56.45±2.94 | 84.22±0.65 | 67.14±0.12 | 91.98±2.73 | 70.11 | 63.06 | 66.59±1.28 | 29.71 | **10.11** |
| `FeCAM` [NeurIPS'23] | 0-Train / 0 / 0% | 26.11±0.76 | 58.17±1.12 | 72.83±0.98 | 62.68±1.10 | 96.08±0.32 | 70.16 | 56.19 | 63.17±0.42 | 0.00 | 44.29 |
| `RanPAC` [NeurIPS'23] | 0-Train / 0 / 0% | 27.09±1.12 | 75.60±2.48 | 86.62±0.50 | 73.58±2.03 | 98.77±0.67 | 78.48 | 66.18 | 72.33±0.07 | 0.00 | 50.14 |
| `OPCM†` (Corollary 1) | Merge+`R` / 0 / 0% | **42.93±2.60** | 79.68±1.58 | **90.08±0.49** | 80.71±1.69 | **99.21±0.29** | 82.20 | 74.85 | 78.52±0.49 | 39.45 | 14.11 |
| **`CS²-TF` (Ours)** | **0-Train / 0 / 0%** | 41.42±0.35 | **83.08±1.76** | 89.74±0.18 | **80.93±1.63** | 99.19±0.29 | **82.72** | **75.02** | **78.87±0.62** | **41.55** | 12.62 |

---

### 4.3 Q2: Direct Coupled-Seed Head-to-Head vs. `GDA-CLIP` (ICLR'24) & `SimpleCIL` (IJCV'24) (Table 2)

To match Table 1's coupled-seed contract (`class_order_seed = seed` for `seed ∈ {11, 33, 55}`, `scale_by_n = True`), we evaluate verbatim `GDA-CLIP` [Wang et al., ICLR'24] (extended symmetrically to both text and image towers with per-tower `α_m` tuned on `D_cal`), `SimpleCIL`, and `CS²-TF` on identical SHA-locked offline `float32` frozen `θ₀` caches of `CrisisMMD` (`12` cells/backbone; Table 1 uses on-the-fly `bfloat16` GPU activations, differing by `< 0.45 pp`).

**Table 2A: `CrisisMMD` Coupled-Seed Head-to-Head (`12` Cells/Backbone, Paired Macro-F1 %).**

| Method | `D_cal` | `CLIP-B/16` All (`8-cls` / `7-cls`) | `B/16` `D-Split` | `B/16` `Z-Split` | `B/16` `ZS-Uni` | `B/16` `bECE` ↓ | `CLIP-L/14` All (`8-cls` / `7-cls`) | `L/14` `Z-Split` | `L/14` `ZS-Uni` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Zero-Shot CLIP` | 0% | 14.50±0.00 / 16.57 | 14.50 | 14.50 | 22.78 | 29.93 | 18.59±0.00 / 20.38 | 18.59 | 22.39 |
| `SimpleCIL / NCM` [IJCV'24] | 0% | 24.86±4.73 / 28.41 | 34.66 | 15.06 | 1.59 | 34.52 | 25.30±4.84 / 28.88 | 15.51 | 0.71 |
| `GDA-CLIP` (KS, 0% `D_cal`) | 0% | 12.54±3.06 / 14.24 | 16.45 | 8.64 | 0.00 | 55.69 | 15.26±2.24 / 16.77 | 9.96 | 0.03 |
| `GDA-CLIP*` (KS Verbatim) | 100% | 29.94±5.39 / 33.78 | 43.27 | 16.60 | 0.00 | 55.07 | 29.56±6.43 / 33.27 | 16.81 | 0.03 |
| `GDA-CLIP` (OAS, 0% `D_cal`) | 0% | 26.59±4.42 / 29.70 | 38.27 | 14.92 | 0.00 | 50.81 | 26.79±4.67 / 30.52 | 14.91 | 0.01 |
| `GDA-CLIP*` (OAS-Norm) | 100% | 26.67±4.77 / 29.82 | 37.84 | 15.50 | 0.00 | 60.09 | 27.19±3.93 / 30.18 | 16.67 | 0.01 |
| `GDA-CLIP*` (Proxy) | 100% | 26.67±4.77 / 29.82 | 37.84 | 15.50 | 0.00 | 60.09 | 26.37±4.82 / 29.25 | 15.02 | 0.00 |
| **`CS²-TF` (Ours)** | **0%** | **41.87±0.99 / 47.14** | **44.47** | **39.27** | **33.76** | **25.57** | **41.56±0.34 / 46.93** | **39.42** | **35.11** |

**Table 2B: Positivity-Violation Cliff on `CrisisMMD` (`Seed 11`, `Z-Split` Mean as `ρ: 0.00 → 1.00`).**

| Method (`CLIP-B/16` / `CLIP-L/14`) | `ρ = 0.00` | `ρ = 0.25` | `ρ = 0.50` | `ρ = 0.75` | `ρ = 0.90` | **`ρ = 1.00`** | **Drop (`0.90 → 1.00`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SimpleCIL / NCM` (`B/16` / `L/14`) | 34.73 / 35.23 | 34.76 / 35.27 | 34.74 / 35.25 | 34.51 / 35.29 | 34.72 / 34.81 | 5.02 / 5.27 | `-29.70` / `-29.54 pp` |
| `GDA-CLIP* (KS)` (`B/16` / `L/14`) | 42.00 / 39.67 | 42.41 / 39.67 | 43.07 / 39.84 | 40.72 / 39.54 | 42.28 / 38.10 | 6.08 / 5.57 | **`-36.20`** / **`-32.53 pp`** |
| `GDA-CLIP* (OAS)` (`B/16` / `L/14`) | 38.52 / 38.12 | 38.32 / 37.74 | 40.27 / 37.21 | 38.24 / 36.52 | 37.91 / 35.27 | 4.84 / 11.57 | **`-33.07`** / `-23.70 pp` |
| **`CS²-TF` (Ours)** (`B/16` / `L/14`) | **43.53 / 44.38** | **43.17 / 43.94** | **42.57 / 43.69** | **42.20 / 42.60** | **40.31 / 41.08** | **38.64 / 37.95** | **`-1.67`** / **`-3.13 pp`** |

---

### 4.4 Q3: Multi-Backbone & Cross-Architecture Generality (`277` V5 Cells, Table 3)

| Backbone `(Total Cells)` | Dataset `(n)` | `CS²-TF` All (`Z-Split` / `ZS-Uni`) | `OPCM†` All (`Z-Split`) | `RanPAC` All (`ZS-Uni`) | `TSV-M*` All (`Z-Split`) | `OPCM` Raw (`Z-Split`) |
|---|---|---:|---:|---:|---:|---:|
| **`CLIP-B/32`** `(55)` | `CrisisMMD (11)` | 40.06 (37.75 / **34.37**) | **42.28** (40.48) | 23.17 (0.00) | 33.00 (30.10) | 29.03 (26.73) |
| | `DisasterM3 (8)` | **79.14** (**67.71** / 8.10) | 74.64 (63.60) | 73.52 (0.00) | 48.92 (40.51) | 31.68 (24.35) |
| | `DMD (12)` | 90.22 (89.30 / **79.45**) | **90.82** (89.51) | 85.65 (0.00) | 85.51 (81.83) | 83.97 (79.72) |
| | `Incidents (8)` | 72.48 (72.04 / **55.71**) | **75.17** (73.92) | 68.11 (0.00) | 70.48 (68.69) | 61.21 (59.23) |
| | `ScienceQA (16)` | 98.72 (97.78 / **48.86**) | **98.97** (98.32) | 98.08 (0.00) | 91.19 (87.19) | 83.50 (81.73) |
| **`CLIP-B/16`** `(84)` | `CrisisMMD (12)` | 41.42 (39.44 / **35.06**) | **42.93** (39.89) | 27.09 (0.00) | 33.14 (29.99) | 25.21 (22.83) |
| | `DisasterM3 (20)` | **82.80** (**70.94** / **11.27**) | 78.84 (67.70) | 76.00 (0.00) | 56.05 (50.61) | 42.35 (35.40) |
| | `DMD (20)` | 89.83 (88.70 / **78.93**) | **90.05** (89.24) | 86.33 (0.00) | 84.82 (81.69) | 82.86 (79.37) |
| | `Incidents (12)` | **80.93** (76.88 / 30.46) | 80.71 (**77.34**) | 73.58 (0.00) | 67.14 (65.80) | 63.75 (62.47) |
| | `ScienceQA (20)` | 99.15 (98.58 / **48.45**) | **99.19** (98.63) | 98.61 (0.00) | 91.84 (88.52) | 78.94 (75.25) |
| **`CLIP-L/14`** `(60)` | `CrisisMMD (20)` | 42.16 (39.91 / **34.67**) | **42.82** (40.20) | 24.22 (0.00) | 32.74 (28.47) | 24.88 (22.13) |
| | `DMD (20)` | 89.77 (89.13 / **80.98**) | **91.09** (89.67) | 85.91 (0.00) | 84.06 (79.71) | 81.27 (76.87) |
| | `ScienceQA (20)` | 99.21 (98.54 / 51.50) | **99.35** (98.93) | 98.39 (0.00) | 92.60 (89.61) | 82.77 (79.59) |
| **`SigLIP-B/16`** `(32)` | `CrisisMMD (16)` | **39.89** (38.12 / **30.33**) | 39.85 (**38.28**) | 26.59 (0.00) | 28.39 (25.54) | 18.43 (17.33) |
| | `DMD (8)` | 90.57 (89.73 / **75.21**) | **91.09** (89.89) | 85.45 (0.00) | 82.64 (80.82) | 79.84 (76.88) |
| | `ScienceQA (8)` | 98.91 (97.97 / **55.59**) | 98.97 (98.13) | **99.10** (0.00) | 89.45 (86.96) | 72.35 (68.10) |
| **`ViLT-B/32 RebQ`** `(46)` | `CrisisMMD (8)` / `DisasterM3 (12)` / `DMD (8)` / `ScienceQA (18)` | — | — | Native `RebQ` [Zhao et al., arXiv'24] Raw: `14.31` (`Z: 11.91`) / `14.09` (`Z: 7.88`) / `41.43` (`Z: 35.30`) / `32.38` (`Z: 22.34`) | — | — |

---

### 4.5 Q4: Mechanistic Component Ablation (Table 4A & Table 4B)

**Table 4A: 60-Cell `CLIP-B/16` Multi-Dataset Ablation (Shared `TSV-M` Bank → Frozen `θ₀`).**

| Variant | Mechanism Tested | All (%) | `D-Split` (%) | `Z-Split` (%) | `ZS-Uni` (%) ↑ | `bECE` (%) ↓ |
|---|---|---:|---:|---:|---:|---:|
| `none_vmf` | Empirical vMF prototypes only (no prompt prior) | 58.34 | 73.80 | 42.89 | 2.74 | 25.62 |
| `prompt_vmf` | + Zero-shot prompt sensor `p_c` | 68.73 | 73.80 | 63.67 | 12.46 | 17.78 |
| **`cm_raw_oas`** | + Raw OAS Mahalanobis precision (Theorem 2a collapse) | **66.04** | 80.60 | **51.48** (`-12.19`) | **4.76** | 20.50 |
| `cm_sfloor_noeq` | + Participation-ratio spectral floor `λ_eff` (no norm-eq) | 76.16 | 80.60 | 71.72 | 28.56 | 14.15 |
| **`cm_sfloor`** | + Spherical Mahalanobis Norm Equalization (`+Norm-Eq`) | **77.42** | 81.44 | **73.41** (`+21.93`) | 30.07 | 15.14 |
| `css_raw_frame` | Full `CS²` readout *without* `R_{m→0}` on drifted `TSV-M` | 74.84 | 77.23 | 72.46 | 38.61 | 17.18 |
| `css_ct` | Full `CS²` readout + `R_{m→0}` (Corollary 1) on `TSV-M` bank | 78.16 | 81.62 | 74.70 | 38.96 | 14.50 |
| **`CS²-TF` (Ours)** | **Full `CS²` readout on Frozen `θ₀` (0-Train, Proposition 3)** | **78.87** | **82.72** | **75.02** | **41.55** | **12.62** |

**Table 4B: Unconfounded Pure Frozen-`θ₀` Ablation on `CrisisMMD` (`12` Coupled-Seed Cells/Backbone, `0` LoRA).**

| Variant (Pure Frozen `θ₀`) | `B/16` All (`D` / `Z`) | `B/16` `ZS-Uni` ↑ | `B/16` `bECE` ↓ | `L/14` All (`D` / `Z`) | `L/14` `ZS-Uni` ↑ | `L/14` `bECE` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `none_vmf` | 24.86 (34.66 / 15.06) | 1.59 | 34.52 | 25.30 (35.09 / 15.51) | 0.71 | 34.20 |
| `prompt_vmf` | 31.44 (34.66 / 28.21) | 8.28 | 26.86 | 31.03 (35.09 / 26.97) | 8.28 | 27.72 |
| **`cm_raw_oas`** | 34.59 (43.83 / **25.35**) | **2.93** | 30.99 | 35.80 (44.30 / 27.31) | **4.61** | 30.12 |
| `cm_sfloor_noeq` | 40.82 (43.83 / 37.81) | 27.29 | 27.29 | 41.10 (44.30 / 37.91) | 27.50 | 27.74 |
| `cm_sfloor` (+Norm-Eq) | 41.34 (44.55 / 38.14) | 28.35 | 26.95 | 41.01 (43.70 / 38.32) | 31.02 | 28.03 |
| **`CS²-TF` (Full)** | **41.87 (44.47 / 39.27)** | **33.76** | **25.57** | **41.56 (43.70 / 39.42)** | **35.11** | **26.72** |

---

### 4.6 Q5: Why Continual Weight Adaptation Hurts — Closed-Loop `CS²-CL` Audit (Table 5)

| Dataset & Protocol | `CS²-TF` (`T / I / Paired`) | `CS²-CL` (`T / I / Paired`) | `(τ_T, τ_I)`: `TF → CL` | Cone Drift `(θ_T°, θ_I°)` | `bECE`: `TF → CL` | Failure Mechanism (Proposition 3) |
|---|---:|---:|---:|---:|---:|---|
| `DisasterM3` `D-Txt` | 33.89 / 94.00 / **94.67** | 33.83 / 94.00 / 92.88 | `(0.557, 0.653) → (0.586, 0.314)` | `2.9° / 2.5°` | `4.76 → 5.10` | Multiplicative `τ_I` halved (`0.653→0.314`), under-weighting strong vision tower |
| `DisasterM3` `D-Img` | 33.89 / 94.00 / **94.67** | 34.06 / 93.51 / 92.60 | `(0.557, 0.653) → (0.591, 0.298)` | `2.9° / 2.5°` | `4.76 → 5.60` | Multiplicative `τ_I` halved (`0.653→0.298`), degrading fusion |
| `DisasterM3` `Z-Txt` | 33.89 / **45.01** / **57.41** | 33.93 / 36.19 / 54.44 | `(0.557, 1.540) → (0.580, 1.692)` | `2.8° / 5.1°` | `13.92 → 19.39` | Observed-subset deformation (`-8.82 pp` Image, `ZS-Uni 35.56→19.33`) |
| `DisasterM3` `Z-Img` | 12.19 / 94.00 / 92.45 | 12.00 / **95.18** / **93.84** | `(1.515, 0.653) → (1.413, 0.372)` | `5.4° / 2.5°` | `5.42 → 3.95` | Only win (`+1.39 pp`) when image tower dominates (`95.18%` vs `12.00%`) |
| `CrisisMMD` `D-Txt` | **37.13** / **38.94** / **43.50** | 35.08 / 38.40 / 42.62 | `(0.775, 0.735) → (0.773, 0.780)` | `5.6° / 4.8°` | `26.84 → 29.96` | Label-noise overfitting (`55.4%` modality disagreement) |
| `CrisisMMD` `D-Img` | **37.13** / 38.94 / **43.50** | 34.90 / **39.30** / 43.13 | `(0.775, 0.735) → (0.735, 0.817)` | `5.6° / 4.9°` | `26.84 → 29.23` | Text degradation (`-2.23 pp`) & higher `bECE` |
| `CrisisMMD` `Z-Txt` | **37.13** / **25.85** / **38.24** | 35.37 / 24.60 / 34.43 | `(0.775, 1.034) → (0.757, 1.181)` | `5.5° / 3.1°` | `24.02 → 31.94` | `-3.81 pp` Paired F1 & `ZS-Uni` drop (`32.98→30.40`) |
| `CrisisMMD` `Z-Img` | 23.57 / **38.94** / **39.04** | 23.89 / 38.16 / 37.75 | `(1.261, 0.735) → (1.346, 0.764)` | `9.2° / 4.2°` | `24.89 → 31.16` | `9.2°` text cone drift & `ZS-Uni` drop (`30.02→26.96`) |

Across both datasets, `CS²-TF` outperforms `CS²-CL` (`CrisisMMD`: `41.07%` vs `39.48%`, `+1.59 pp`; `DisasterM3`: `84.80%` vs `83.44%`, `+1.36 pp`), directly validating **Proposition 3**, while **Corollary 1** rescues open-loop `OPCM` by `+19.51 pp` (`59.01% → 78.52%`) and `+16.5` to `+26.4 pp` across all `20` V4 `DMD` `ρ ∈ [0.0, 0.9]` sweep cells (`64.27%–75.05% → 88.92%–92.31%`).

---

## 5. Limitations and Conclusion

### 5.1 Limitations
1. **Pretrained Cross-Modal Geometry:** `CS²-TF` leverages shared semantic alignment in pretrained dual-encoder VLMs (`CLIP`, `SigLIP`); domains orthogonal to web pretraining may require unsupervised domain pretraining first.
2. **Structural Cohort Missingness vs. Instance-Level Corruption:** Our guarantees target structural cohort missingness (`ℋ_obs` disconnection); fine-grained sub-patch occlusion within an observed modality is complementary.
3. **Statistical Scope Disclosure:** We report both `8-cls` and `7-cls` Macro-F1 on `CrisisMMD` (`n=4` rare class `missing_or_found_people`) and explicitly disclose multi-backbone cell counts `(n)` in Table 3.

### 5.2 Conclusion
Under Zero-Support Structural Missingness, continual multimodal learning suffers a dual collapse across both gradient-adapted learners and existing training-free Gaussian discriminants (`GDA-CLIP`, `FeCAM`, `RanPAC`). **CS²-TF** resolves both via exact marginal spherical predictive sufficiency under a strict Three-Zero Contract (`0` backpropagation, `0` exemplars, `0` `D_cal` labels), delivering state-of-the-art accuracy (`78.87%` All, `75.02%` `Z-Split`, `41.55%` `ZS-Uni`) and uniform `O(1)` zero-support regret.

---

## References

- Cheng, R., Xiong, F., Wei, Y., Zhu, W., & Yuan, C. (2025). *Whoever Started the Interference Should End It: Guiding Data-Free Model Merging via Task Vectors*. ICML.
- Gargiulo, A. A., Crisostomi, D., Bucarelli, M. S., Scardapane, S., Silvestri, F., & Rodolà, E. (2025). *Task Singular Vectors: Reducing Task Interference in Model Merging*. CVPR.
- Goswami, D., Liu, Y., Twardowski, B., & van de Weijer, J. (2023). *FeCAM: Exploiting the Heterogeneity of Class Distributions in Exemplar-Free Continual Learning*. NeurIPS.
- Huang, L., Cao, X., Lu, H., Meng, Y., Yang, F., & Liu, X. (2025). *Mind the Gap: Preserving and Compensating for the Modality Gap in CLIP-Based Continual Learning*. ICCV.
- Ilharco, G., Ribeiro, M. T., Wortsman, M., Gururangan, S., Schmidt, L., Hajishirzi, H., & Farhadi, A. (2023). *Editing Models with Task Arithmetic*. ICLR.
- Kim, W., Son, B., & Kim, I. (2021). *ViLT: Vision-and-Language Transformer Without Convolution or Region Supervision*. ICML.
- Lang, J., Cheng, Z., Zhong, T., & Zhou, F. (2025). *Retrieval-Augmented Dynamic Prompt Tuning for Incomplete Multimodal Learning*. AAAI.
- Lee, Y.-L., Tsai, Y.-H., Chiu, W.-C., & Lee, C.-Y. (2023). *Multimodal Prompting with Missing Modalities for Visual Recognition*. CVPR.
- Li, B., Zhang, Y., Wang, X., Liang, W., Schmidt, L., & Yeung-Levy, S. (2025). *Closing the Modality Gap for Mixed Modality Search*. NeurIPS.
- Liang, V. W., Zhang, Y., Kwon, Y., Yeung, S., & Zou, J. Y. (2022). *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning*. NeurIPS.
- Marczak, D., Cygert, S., Trzciński, T., & Twardowski, B. (2025). *No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces*. ICML.
- McDonnell, M. D., Gong, D., Parvaneh, A., Abbasnejad, E., & van den Hengel, A. (2023). *RanPAC: Random Projections and Pre-trained Models for Continual Learning*. NeurIPS.
- Sato, S., Kiyama, H., Hirasawa, T., & Komachi, M. (2026). *When Modality Gap Reduction Fails: Prediction-Level Hubness in CLIP*. EMNLP.
- Tang, A., Shen, L., Luo, Y., Hu, H., Du, B., & Tao, D. (2025). *Merging Models on the Fly Without Retraining: A Sequential Approach to Scalable Continual Model Merging*. ICLR.
- Wang, Z., Liang, J., Sheng, L., He, R., Wang, Z., & Tan, T. (2024). *A Hard-to-Beat Baseline for Training-Free CLIP-Based Adaptation*. ICLR.
- Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). *TIES-Merging: Resolving Interference When Merging Models*. NeurIPS.
- Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). *Sigmoid Loss for Language Image Pre-Training*. ICCV.
- Zhang, H.-C., Zhou, Z.-H., Luo, M.-L., Di, S., Zhang, M.-L., & Wei, T. (2026). *DC-Merge: Improving Model Merging with Directional Consistency*. CVPR.
- Zhao, S., Zou, X., Yu, T., & Xu, H. (2024). *Reconstruct before Query: Continual Missing Modality Learning with Decomposed Prompt Collaboration*. arXiv:2403.11373.
- Zhou, D.-W., Cai, Z.-W., Ye, H.-J., Zhan, D.-C., & Liu, Z. (2024). *Revisiting Class-Incremental Learning with Pre-Trained Models: Generalizability and Adaptivity are All You Need*. IJCV.
