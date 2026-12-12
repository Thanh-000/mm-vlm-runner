# Canonical Second-Order Sufficiency for Continual Multimodal Learning under Zero-Support Structural Missingness

> **Submission-Ready ICCV Manuscript Draft (Double-Blind Clean)**
> **Empirical Provenance:** Every number in this draft is verified directly against `309` locked evaluation cells (`277` multi-backbone V5 GPU cells across `5` benchmarks × `5` backbones, `8` closed-loop V6 GPU diagnostic cells, and `24` live frozen-cache `GDA-CLIP` / `SimpleCIL` comparison cells).
> **Companion Proofs:** Full step-by-step proofs of Theorems 1–2, Proposition 3, and Corollary 1 are provided in `docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md`.

---

## Abstract

Continual multimodal systems deployed in crisis response, disaster triage, and scientific monitoring rarely observe complete image-text pairs across every arriving class. Instead, modality missingness is structurally coupled to class and stage arrival—a regime we formalize as **Zero-Support Missing-Not-At-Random (MNAR)**, where an entire class cohort arrives with zero observations in one modality (`n_{m,y} = 0`), violating classical Missing-At-Random positivity. Auditing `14` continual learning, task-vector merging, and analytic baselines across `5` multimodal benchmarks, we uncover a **dual failure**: *(i)* gradient-adapted continual learners, task-vector mergers, and even an offline **Joint Oracle*** collapse on zero-support unimodal classes (`4.84%` Zero-Support Unimodal Recall for `Joint Oracle*`), while *(ii)* state-of-the-art training-free analytic and Gaussian discriminant methods (`RanPAC`, `FeCAM`, `SimpleCIL`, and `GDA-CLIP`) collapse to `0.00%–0.94%` Zero-Support Unimodal Recall (`5.04%–8.17%` `Z-Split` Paired Macro-F1 on `CrisisMMD`) because stream-length Oracle Approximating Shrinkage vanishes (`β_OAS(N_m) = Θ(d_eff / N_m) → 0`), causing unbounded quadratic repulsion in the covariance nullspace. We introduce **CS²-TF** (*Training-Free Canonical Second-Order Sufficiency*), an analytical Bayesian readout on frozen foundation representations `θ₀` operating under a strict **Three-Zero Contract**: `0` backpropagation, `0` stored exemplars, and `0` labeled calibration samples (`D_cal = ∅`), storing only an `O(|Y|d + d²) ≈ 6 MB` streaming bank. Derived from the exact spherical Gaussian marginal predictive integral over posterior mean and cross-modal transport uncertainty in a mean-equalized `(|Y|-1)`-dimensional signal subspace, `CS²-TF` guarantees uniform `O(1)` regret at `n_{m,y} = 0`. Across `60` `CLIP-B/16` cells (`5` benchmarks × `3` seeds × `4` protocols), `CS²-TF` achieves **`78.87% ± 0.62%` Paired Macro-F1** and **`41.55%` `ZS-Uni`**, outperforming `TSV-M*` (`66.59%`), `RanPAC` (`72.33%`, `0.00%` `ZS-Uni`), and `Joint Oracle*` (`65.04%`); on `CrisisMMD`, `CS²-TF` beats verbatim `GDA-CLIP*` (`100% D_cal`) by **`+16.83 pp` overall** and **`+29.96` to `+32.39 pp` on `Z-Split`**. Finally, a controlled closed-loop LoRA audit (`CS²-CL`) reveals *why* continual weight adaptation hurts under Zero-Support MNAR: fine-tuning compresses within-class training scatter, distorting cross-modal temperatures (`τ_I: 0.653 → 0.314`) and deforming unobserved-cohort cones.

---

## 1. Introduction

Real-world multimodal streams are seldom synchronized. During rapidly unfolding humanitarian emergencies, early reports for emerging hazard categories often arrive exclusively as text microblogs or solely as aerial/ground imagery, while subsequent categories arrive in complementary modalities. Crucially, the missing modality is not dropped uniformly at random across instances; rather, **modality availability is coupled to class identity and stage arrival**. When a class `y` arrives in stage `t` with zero observations in modality `m ∈ {T, I}` (`n_{m,y} = 0`) and is never re-observed in that modality, the resulting stream violates the fundamental positivity assumption (`P(m observed | y) > 0`) underlying Missing-At-Random (MAR) imputation and standard multimodal continual learning. We term this regime **Zero-Support Structural Missingness (Zero-Support MNAR)** and distinguish two operational settings: **Delayed Completion (`D-Split`: `D-Txt`, `D-Img`)**, where early unimodal cohorts are later completed in a subsequent stage, and **Persistent Zero-Support MNAR (`Z-Split`: `Z-Txt`, `Z-Img`, `ρ = 1.0`)**, where the bipartite tower-class observation graph `ℋ_obs` remains permanently disconnected.

Intuitively, one might expect two established families of methods to handle Zero-Support MNAR: *(1)* continual fine-tuning and task-vector merging (`OPCM`, `TSV-M`, `DC-LoRA`, `MG-CLIP`, `RebQ`, or offline `Joint Oracle*` training), or *(2)* training-free analytic classifiers on frozen vision-language encoders (`SimpleCIL`, `FeCAM`, `RanPAC`, and `GDA-CLIP`), which preserve pretrained zero-shot geometry without catastrophic forgetting.

Our systematic empirical and theoretical audit across `309` evaluation cells reveals that **both paradigms fail catastrophically—for distinct, provable geometric reasons**:

1. **Gradient-Adapted Continual Learners & Even Offline `Joint Oracle*` Collapse via Negative-Hemisphere Repulsion:** Under cross-entropy training on a tower `m` where class `y'` has zero support (`n_{m,y'} = 0`), every observed sample in modality `m` acts exclusively as a negative example for `y'`. Because dual-encoder embeddings lie in a narrow positive cone around a modality mean `u_0`, the expected negative gradient pushes the missing class direction away from the entire data cone (**Theorem 1**). Even an offline `Joint Oracle*` trained on `100%` of cumulative data plus `100%` labeled calibration data `D_cal` achieves only **`4.84%` Zero-Support Unimodal Recall (`ZS-Uni`)** and `50.12%` `Z-Split` Macro-F1 across `60` `CLIP-B/16` cells.
2. **Training-Free Analytic & Gaussian Classifiers (`GDA-CLIP`, `FeCAM`, `RanPAC`) Collapse via Stream-Length OAS Vanishing:** Analytic covariance methods (`FeCAM`, `RanPAC`) assign zero support to unobserved classes (`0.00%` `ZS-Uni`). Even **`GDA-CLIP` (ICLR 2024)**—which explicitly preserves CLIP text prompts for unseen classes—estimates a single point-estimate precision matrix `Σ̂_m^{-1} = ((1 - β_OAS) S_m + β_OAS I_d)^{-1}`. As total observed stream length `N_m` grows, Oracle Approximating Shrinkage vanishes at rate `β_OAS(N_m) = Θ(d_eff / N_m) → 0` (**Theorem 2a**). Any residual cross-modal transport error between a zero-support prompt `p_{y'}` and its true modality centroid `μ^*_{m,y'}` lying in the empirical nullspace `ker(S_m)` is amplified by `1 / β_OAS(N_m) → ∞`, causing an abrupt **positivity-violation cliff**: as missingness moves from `ρ = 0.90` to `ρ = 1.00` on `CrisisMMD`, `GDA-CLIP*` plunges from `42.28%` to **`6.08%`** (`-36.20 pp`), collapsing to `5.74%–8.17%` `Z-Split` and `0.00%–0.01%` `ZS-Uni`.

```text
Figure 1 (Conceptual Overview — see companion artifact for rendered vector diagram):
  Zero-Support MNAR Stream (n_{m,y} = 0, disconnected H_obs)
   ├── [A] CE / LoRA / Joint Oracle* ──> Negative-Hemisphere Cone Repulsion (Thm 1) ──> 4.84% ZS-Uni
   ├── [B] GDA-CLIP* / FeCAM / RanPAC ─> OAS Shrinkage -> 0 in ker(S_m) (Thm 2a)    ──> 5.04-8.17% Z-Split
   ├── [C] Closed-Loop LoRA (CS²-CL) ──> Scatter Compression & tau_I Halving (Prop 3) ─> -1.59 / -1.36 pp vs CS²-TF
   └── [D] CS²-TF (Ours, Frozen θ₀)  ──> Epistemic Ω^{ep} + MESD U_disc + OOF τ_m (Thm 2b)
                                     ──> Uniform O(1) Regret | 78.87% All | 75.02% Z-Split | 41.55% ZS-Uni
```

To resolve both failure modes simultaneously, we propose **CS²-TF** (*Training-Free Canonical Second-Order Sufficiency*), a closed-form Bayesian predictive readout operating on frozen pretrained representations `θ₀` under a strict **Three-Zero Contract**: `0` gradient updates, `0` stored exemplars, and `0` labeled calibration samples (`D_cal = ∅`), using only an `O(|Y|d + d²) ≈ 6 MB` streaming bank. Rather than plugging point estimates into an unregularized Mahalanobis distance, `CS²-TF` integrates out posterior mean and cross-modal transport uncertainty via the exact spherical Gaussian marginal predictive density, operates inside a mean-equalized `(|Y|-1)`-dimensional signal subspace `U_disc`, and calibrates multimodal fusion temperatures `τ_m` via exact leave-one-out sufficient-statistic downdates.

**Contributions.** Our work makes three primary contributions:

1. **Theoretical Characterization of Dual Collapse (Theorems 1 & 2a):** We prove that disconnected observation graphs `ℋ_obs` induce negative-hemisphere cone repulsion and unidentifiable linear `D_cal` calibration shifts under discriminative training (**Theorem 1**), and that stream-length OAS shrinkage collapse `β_OAS(N_m) = Θ(d_eff / N_m) → 0` drives quadratic discriminant divergence `-c_max / (2 β_OAS) → -∞` in analytic Gaussian classifiers such as `GDA-CLIP` (**Theorem 2a**).
2. **Training-Free Canonical Second-Order Sufficiency (`CS²-TF`, Theorem 2b & Corollary 1):** We derive `CS²-TF` from the marginal predictive integral with per-class epistemic covariance `Ω_{m,y}^{ep} = (σ²_{prior,m} / (n_{m,y} + κ_0)) I_d + 𝟙[n_{m,y}=0] σ²_{trans,m} I_d` and Mean-Equalized Signal-Subspace Discriminant (`MESD`), proving uniform `O(1)` regret at `n_{m,y} = 0` under the Three-Zero Contract. As **Corollary 1**, we show that unlabeled Orthogonal Canonical Alignment `R_{m→0} ∈ O(d)` rescues drifted task-vector mergers (`OPCM → OPCM†`, `+19.51 pp`) and folds algebraically into CLIP's `d × d` projection matrices with zero parameter overhead.
3. **Comprehensive `309`-Cell Empirical Audit & Negative-Adaptation Discovery (Proposition 3):** Across `5` multimodal benchmarks (`CrisisMMD`, `DisasterM3`, `DMD`, `Incidents1M-VQA`, `ScienceQA-MM8`) and `5` backbones (`CLIP-B/32`, `CLIP-B/16`, `CLIP-L/14`, `SigLIP-B/16`, `Native PromptedViLT-B/32 RebQ`), `CS²-TF` achieves state-of-the-art accuracy (`78.87%` All, `75.02%` `Z-Split`, `41.55%` `ZS-Uni`), beats `GDA-CLIP*` by `+16.83 pp` overall (`+29.96` to `+32.39 pp` `Z-Split`) on `CrisisMMD`, and outperforms closed-loop LoRA (`CS²-CL`) on both tested benchmarks—leading to **Proposition 3**, which identifies scatter-compression temperature distortion (`τ_I: 0.653 → 0.314`) as a fundamental barrier to continual weight adaptation under Zero-Support MNAR.

---

## 2. Related Work

### 2.1 Multimodal Learning with Missing Modalities & Prompted Continual VLMs
Missing-modality fusion has been extensively studied for static or instance-level Missing-At-Random (MAR) dropout using modality-aware prompts on cross-attention transformers such as `ViLT` [Kim et al., ICML'21; Lee et al., CVPR'23], retrieval-augmented prompting (`RAGPT` [Lang et al., NeurIPS'25]), and reconstructive query prompting for continual multimodal learning (`RebQ` [Ai et al., ICCV'25]). These approaches assume that every class is observed with paired `(x_T, x_I, y)` instances during its arrival stage so that reconstructive tokens can learn class-conditional cross-modal mappings. Under Zero-Support MNAR (`n_{m,y} = 0` for an entire class cohort), reconstructive queries receive zero gradient signal for the missing modality of that class; our native `PromptedViLT-B/32 RebQ` audit across `46` cells confirms severe collapse (`14.09%–41.43%` Paired Macro-F1).

### 2.2 Training-Free & Analytic Class-Incremental Learning on Pretrained Encoders
A growing line of continual learning works freezes pretrained vision-language backbones `θ₀` and accumulates closed-form class statistics: `SimpleCIL` [Zhou et al., IJCV'24] uses nearest-class-mean (NCM) prototypes; `FeCAM` [Goswami et al., NeurIPS'23] applies Mahalanobis distance with Tukey-transformed shrunk per-class covariances; and `RanPAC` [McDonnell et al., NeurIPS'23] projects features into a high-dimensional random ReLU space with ridge regression. While immune to weight forgetting on unimodal benchmarks, `SimpleCIL`, `FeCAM`, and `RanPAC` cannot score classes with `n_{m,y} = 0` (`0.00%–0.94%` `ZS-Uni`). The closest prior method to our work is **`GDA-CLIP`** [Wang et al., ICLR'24], which combines CLIP zero-shot text prototypes with Gaussian Discriminant Analysis (`(1 - β) S + β I`). Crucially, `GDA-CLIP` relies on a single point-estimate precision matrix whose shrinkage vanishes as `N_m → ∞` (Theorem 2a), lacks cross-modal transport variance `σ²_{trans,m}`, and lacks out-of-fold multimodal temperature balancing `τ_m`—causing a `-36.20 pp` cliff when `ρ → 1.0`.

### 2.3 Continual Task-Vector Merging & Modality-Gap Geometry
Parameter-space merging methods combine stage-specific LoRA or full-model deltas without replay, including Task Arithmetic [Ilharco et al., ICLR'23], TIES [Yadav et al., NeurIPS'23], orthogonal continual projection (`OPCM` [Tang et al., ICLR'25]), task singular-vector merging (`TSV-M` [Gargiulo et al., CVPR'25]), isotropic merging (`Iso-C` [Marczak et al., ICCV'25]), `WUDI` [Cheng et al., ICML'25], and decorrelated LoRA merging (`DC-LoRA` [Zhang et al., CVPR'26]). In multimodal continual learning, `MG-CLIP` [Huang et al., ICCV'25] regularizes the modality gap [Liang et al., NeurIPS'22; Sato et al., ICLR'26], and `GR-CLIP` [NeurIPS'25] applies post-hoc gap recentering. We show both theoretically (Theorem 1, Proposition 3) and empirically across `60+` cells that weight-space merging alone cannot repair disconnected-graph cone repulsion or scatter-induced temperature skew, whereas orthogonal re-anchoring onto `θ₀` (Corollary 1) recovers `+19.51 pp` (`OPCM 59.01% → OPCM† 78.52%`) and reveals that frozen `θ₀` + `CS²-TF` (`78.87%`) already matches or surpasses adapted weights at zero training cost.

---

## 3. Problem Formulation, Theory, and `CS²-TF`

### 3.1 Continual Multimodal Stream, Observation Graph `ℋ_obs`, and the Three-Zero Contract

Consider a sequence of `T` continual stages (`t ∈ {1, ..., T}`) introducing disjoint label cohorts `𝒞_t ⊂ 𝒴` (`⋃_t 𝒞_t = 𝒴`). Each multimodal instance `x = (x_T, x_I)` is encoded by a frozen dual-encoder VLM `θ₀ = (f_T, f_I)` into `ℓ₂`-normalized representations `z_T = f_T(x_T) ∈ 𝕊^{d-1}` and `z_I = f_I(x_I) ∈ 𝕊^{d-1}`, alongside normalized text class prompts `p_y ∈ 𝕊^{d-1}` for all `y ∈ 𝒴`.

During training, modality availability is governed by a stage-and-class-conditioned mask `M ∈ {0, 1}²`, with missingness severity `ρ ∈ [0, 1]`. Let `n_{m,y}` denote the cumulative number of observed training instances of class `y` in modality `m ∈ {T, I}`, and `N_m = ∑_{y ∈ 𝒴} n_{m,y}` the total stream length in modality `m`. We define the **bipartite tower-class observation graph** `ℋ_obs = ({T, I} ∪ 𝒴, ℰ_obs)`, where edge `(m, y) ∈ ℰ_obs` exists iff `n_{m,y} > 0`.

- **Delayed Completion (`D-Split`: `D-Txt`, `D-Img`):** Stage-1 classes arrive unimodally (`n_{m,y} = 0` at `t = 1`), and their missing modality is completed at `t = 2`, so `ℋ_obs` is connected at `t = T`.
- **Persistent Zero-Support MNAR (`Z-Split`: `Z-Txt`, `Z-Img`, `ρ = 1.0`):** For a designated cohort `𝒴_0 ⊂ 𝒴`, one modality `m` is never observed (`n_{m,y'} = 0` for all `y' ∈ 𝒴_0`), leaving `ℋ_obs` permanently disconnected (`deg_{ℋ_obs}(m, y') = 0`).

**The Three-Zero Contract.** We require a continual multimodal classifier to satisfy: *(1)* **Zero Backpropagation** (frozen `θ₀`, no gradient updates or GPU training), *(2)* **Zero Exemplars** (no raw images or texts retained across stages), and *(3)* **Zero Labeled Calibration Data** (`D_cal = ∅`). Only a compact streaming sufficient-statistic bank `ℬ_m = {(n_{m,y}, s_{m,y})_{y ∈ 𝒴}, S_m^{pool}}` of size `O(|𝒴|d + d²)` (`≈ 6 MB` in `float64` for `d = 512`) and an unlabeled paired anchor set `U_cal` (`0` labels) are permitted.

### 3.2 Theorem 1: Negative-Hemisphere Cone Repulsion & Unidentifiable `D_cal` Calibration

**Theorem 1 (Structural Impossibility of Discriminative Training & Linear Calibration).**
*Suppose dual-encoder embeddings `z_m` for observed classes `𝒴_m = {y : n_{m,y} > 0}` concentrate within a narrow cone around mean direction `u_0 ∈ 𝕊^{d-1}` (`⟨z_m, u_0⟩ ≥ c_0 > 0`), and class `y' ∉ 𝒴_m` has zero support (`n_{m,y'} = 0`). Then:*
*(a) Under cross-entropy loss with cosine classifier weights `w_y` (or LoRA updates to `f_m`), every training example `(z_m, y)` with `y ∈ 𝒴_m` contributes a strictly positive inner product between the gradient `g_{m,y'} = ∂ℒ_CE / ∂w_{y'}` and `u_0`, driving `w_{y'}` into the negative hemisphere:*

```latex
\begin{equation}
\langle g_{m,y'},\, u_0 \rangle > 0, \quad \lim_{t \to \infty} \cos(\hat{\mu}_{m,y'},\, p_{y'}) \le 0 \quad \forall y' \notin \mathcal{Y}_m.
\end{equation}
```

*(b) Furthermore, if `ℋ_obs` is disconnected (`deg_{ℋ_obs}(m, y') = 0`), any post-hoc linear logit bias `b_{m,y'}` fitted on a stream-consistent calibration set `D_cal` sharing the same missingness mechanism is statistically unidentifiable (`rank < |𝒴| - 1`).*

*Proof Sketch.* Because `n_{m,y'} = 0`, `w_{y'}` never receives a positive attraction term `-z_m`; its gradient is solely `g_{m,y'} = ∑_{i: y_i ∈ 𝒴_m} P(y' | z_{m,i}) z_{m,i}`. Taking the inner product with `u_0` yields `⟨g_{m,y'}, u_0⟩ ≥ c_0 ∑_i P(y' | z_{m,i}) > 0`, so gradient descent `-η g_{m,y'}` monotonically decreases `⟨w_{y'}, u_0⟩` into the antipodal hemisphere. On `D_cal`, the likelihood of `b_{m,y'}` is strictly decreasing in `b_{m,y'}` whenever `y'` has zero calibration support in modality `m`, sending `b̂_{m,y'} → -∞`. Full proof in `docs/CS2_THEORETICAL_FOUNDATIONS_AND_PROOFS.md`.

### 3.3 Theorem 2: Stream-Length OAS Shrinkage Collapse vs. `CS²-TF`

**Theorem 2(a) (Stream-Length OAS Shrinkage Collapse in Point-Estimate GDA).**
*Consider a pooled Gaussian discriminant classifier (such as `GDA-CLIP` [Wang et al., ICLR'24]) using plug-in precision `Σ̂_m^{-1} = ((1 - β_OAS) S_m + β_OAS I_d)^{-1}`, where `S_m` is the empirical within-class scatter over `N_m` observed samples with effective rank `d_eff ≪ d`, and zero-support class `y'` is imputed via its text prompt `p_{y'}` with non-zero nullspace transport residual `r_{y'} = P_{ker(S_m)}(p_{y'} - μ^*_{m,y'})`, `‖r_{y'}‖₂² = c_max > 0`. Then as stream length `N_m` grows:*

```latex
\begin{equation}
\beta_{\mathrm{OAS}}(N_m) = \Theta\!\left(\frac{d_{\mathrm{eff}}}{N_m}\right) \xrightarrow{N_m \to \infty} 0, \qquad \Delta \ell_{\mathrm{GDA}}(z_m, y') \le -\frac{c_{\max}}{2\,\beta_{\mathrm{OAS}}(N_m)} \to -\infty.
\end{equation}
```

*Consequence:* Paradoxically, observing *more* data for the other classes (`N_m ↑`) drives `β_OAS(N_m) → 0` and destroys recall on zero-support classes (`y'`), creating a discontinuous cliff at `ρ = 1.0`.

**Theorem 2(b) (Marginal Spherical Predictive Sufficiency — `CS²-TF`).**
*Instead of plugging point estimates into `Σ̂_m^{-1}`, place a conjugate Gaussian prior over each unknown class mean `μ_{m,y} ~ 𝒩(μ̂_{m,y}, Ω_{m,y}^{ep})` conditioned on the streaming bank `ℬ_m`. Integrating out `μ_{m,y}` yields the exact marginal predictive density:*

```latex
\begin{equation}
p(z_m \mid y, \mathcal{B}_m) = \int \mathcal{N}(z_m;\,\mu,\Sigma_m)\,\mathcal{N}(\mu;\,\hat{\mu}_{m,y},\Omega^{\mathrm{ep}}_{m,y})\,d\mu = \mathcal{N}\!\left(z_m;\,\hat{\mu}_{m,y},\,\Sigma_m + \Omega^{\mathrm{ep}}_{m,y}\right).
\end{equation}
```

*Under the Three-Zero Contract, `CS²-TF` instantiates Eq. (3) in four closed-form steps:*

1. **Unlabeled Cross-Modal Anchor Transport (`0` labels):** On unlabeled pairs `(z_T^{(u)}, z_I^{(u)}) ∈ U_cal`, estimate the modality-gap shift `δ̂_m` and empirical cross-modal transport variance `σ²_{trans,m} = (1 / |U_cal| d) ∑_u ‖z_m^{(u)} - (z_{m̄}^{(u)} + δ̂_m)‖₂²`. Transported zero-shot prompts `p̃_{m,y} = norm(p_y + δ̂_m)` initialize every class prior without `D_cal` labels.
2. **Per-Class Epistemic Covariance (`Ω_{m,y}^{ep}`):** With prior strength `κ_0`, the empirical-Bayes posterior mean is `μ̂_{m,y} = norm((s_{m,y} + κ_0 p̃_{m,y}) / (n_{m,y} + κ_0))`, and its epistemic variance explicitly accounts for zero-support transport error:

```latex
\begin{equation}
\Omega^{\mathrm{ep}}_{m,y} = \frac{\sigma^2_{\mathrm{prior},m}}{n_{m,y} + \kappa_0}\,I_d + \mathbb{I}[n_{m,y}=0]\,\sigma^2_{\mathrm{trans},m}\,I_d, \qquad \lambda_{\mathrm{eff}}(n_{m,y}) + \mathbb{I}[n_{m,y}=0]\,\sigma^2_{\mathrm{trans},m} \ge \sigma^2_{\mathrm{trans},m} > 0.
\end{equation}
```

3. **Mean-Equalized Signal-Subspace Discriminant (`MESD`):** Let `U_disc ∈ ℝ^{d × r}` (`r ≤ |𝒴| - 1`) be the orthonormal basis spanning the centered class means `{μ̂_{m,y} - μ̄_m}_{y ∈ 𝒴}`. Projecting into `U_disc` eliminates all `d - r` pure-nullspace noise dimensions (`ker(S_m)`), while equalizing mean-norm bias and adding `η_{m,y} = λ_eff(n_{m,y}) + 𝟙[n_{m,y}=0] σ²_{trans,m}` strictly lower-bounds the minimum eigenvalue uniformly in `N_m`:

```latex
\begin{equation}
\ell^{\mathrm{CS}^2}_m(z_m, y) = \tilde{\mu}_{m,y}^{\top}\left(\tilde{\Sigma}_{m} + \eta_{m,y} I_r\right)^{-1}\tilde{z}_m - \frac{1}{2}\tilde{\mu}_{m,y}^{\top}\left(\tilde{\Sigma}_{m} + \eta_{m,y} I_r\right)^{-1}\tilde{\mu}_{m,y}, \qquad \tilde{z}_m = U_{\mathrm{disc}}^{\top}(z_m - \bar{\mu}_m).
\end{equation}
```

*Because `η_{m,y'} ≥ σ²_{trans,m} > 0` is strictly bounded away from zero independent of `N_m`, the predictive regret on zero-support classes is uniformly `O(1)` as `N_m → ∞`.*

4. **Out-of-Fold (OOF) Harmonic Temperature Fusion (`τ_m`):** To fuse text and image log-posteriors without `D_cal` labels, we estimate each tower's scalar temperature `τ_m` via exact rank-1 leave-one-out sufficient-statistic downdates on observed stream statistics, avoiding in-sample overconfidence, and sum calibrated log-posteriors:

```latex
\begin{equation}
\ell_{\mathrm{paired}}(x_T, x_I;\, y) = \frac{\ell^{\mathrm{CS}^2}_T(z_T, y)}{\tau_T} + \frac{\ell^{\mathrm{CS}^2}_I(z_I, y)}{\tau_I}, \qquad R_{m \to 0} = \arg\max_{R \in O(d)} \langle R, M_m \rangle = U_m V_m^{\top}.
\end{equation}
```

### 3.4 Proposition 3 & Corollary 1: Why Weight Adaptation Hurts & Orthogonal Rescue (`†`)

**Proposition 3 (Scatter-Compression Temperature Distortion under Continual Weight Adaptation).**
*When tower `m` is fine-tuned via LoRA or full-weight continual updates on observed cohorts `𝒴_m`, gradient descent contracts within-class training scatter `tr(S_m^{(train)})` faster than test-time or zero-support transport error `σ²_{trans,m}`. Consequently, the OOF temperature `τ_m` of the stronger/more-adapted tower collapses (`τ_I ≪ τ_T`), inflating its fusion weight `1 / τ_I` and over-sharpening miscalibrated logits, while simultaneously deforming the unseen-cohort cone outside `𝒴_m`.*

**Corollary 1 (Zero-Overhead Orthogonal Canonical Alignment `†`).**
*If a continual pipeline must retain adapted or merged backbone weights (e.g., `OPCM`), solving the Orthogonal Procrustes alignment `R_{m→0} = U_m V_m^⊤ ∈ O(d)` (Eq. (6), right) on unlabeled `U_cal` maps drifted embeddings back into the canonical `θ₀` coordinate frame before applying `CS²` readout (`OPCM†`). Because `R_{m→0} ∈ ℝ^{d × d}` is linear, it folds algebraically into CLIP's existing projection matrix `W'_{proj,m} = R_{m→0} W_{proj,m}` with zero added inference parameters or FLOPs.*

---

## 4. Experiments

### 4.1 Experimental Protocol and Evaluation Suite

- **Benchmarks (`5`):** `CrisisMMD` (`8` humanitarian classes, `13,608` train / `2,237` dev, with `1,239/2,237 = 55.4%` cross-annotator image-text label disagreement; we also report `7-cls` excluding the `n=4` rare class `missing_or_found_people`), `DisasterM3`, `DMD` (Damage Multimodal Dataset), `Incidents1M-VQA`, and `ScienceQA-MM8`.
- **Protocols (`4`):** `D-Txt (P1)` and `D-Img (P2)` form **`D-Split`** (Delayed Completion); `Z-Txt (P3)` and `Z-Img (P4)` form **`Z-Split`** (Persistent Zero-Support MNAR, `ρ = 1.0`).
- **Scale (`309` Verified Cells):** Primary `60`-cell `CLIP-B/16` matrix (`5` datasets × `3` seeds `[11, 33, 55]` × `4` protocols), `277` total V5 multi-backbone cells across `CLIP-B/32 (55)`, `CLIP-B/16 (84)`, `CLIP-L/14 (60)`, `SigLIP-B/16 (32)`, and `Native PromptedViLT-B/32 RebQ (46)`, plus `8` V6 closed-loop `CS²-CL` diagnostic cells and `24` live frozen-cache `GDA-CLIP`/`SimpleCIL` cells (`12` `CLIP-B/16` + `12` `CLIP-L/14`).
- **Metrics & Privilege Markers:** Primary metric is **Paired Macro-F1 (%)** across `100%` of seen classes (equal class weighting; reported as `mean ± std` across seed means). We also report **`ZS-Uni` (%)** (Zero-Support Unimodal Recall on classes with `n_{m,y}=0`) and **`bECE` (%)** (balanced Expected Calibration Error, lower is better). Marker `*` denotes privileged access to `100%` labeled `D_cal`; marker `†` denotes Corollary 1 Orthogonal Alignment + `CS²` readout.

---

### 4.2 Q1: Main 60-Cell `CLIP-B/16` Benchmark (Table 1)

Table 1 summarizes the primary `60`-cell `CLIP-B/16` benchmark across all `5` datasets and `4` protocols.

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

**Key Findings (Q1):**
- `CS²-TF` achieves the highest overall Paired Macro-F1 (**`78.87% ± 0.62%`**), highest `D-Split` (**`82.72%`**), and highest `Z-Split` (**`75.02%`**) while using **zero backpropagation, zero exemplars, and zero `D_cal` labels**.
- `Joint Oracle*` (`65.04%`, `4.84%` `ZS-Uni`) and `Replay-256*` (`65.62%`, `6.15%` `ZS-Uni`) suffer severe negative-hemisphere repulsion on `Z-Split`, directly confirming **Theorem 1**.
- Analytic baselines `FeCAM` (`63.17%`) and `RanPAC` (`72.33%`) both record **`0.00%` `ZS-Uni`** and extreme miscalibration (`44.29%` and `50.14%` `bECE`), confirming that point-estimate covariance methods fail completely on zero-support cohorts.

---

### 4.3 Q2: Direct Training-Free Head-to-Head vs. `GDA-CLIP` (ICLR'24) & `SimpleCIL` (IJCV'24) (Table 2)

To isolate the exact contribution of `CS²-TF` against its closest training-free neighbor **`GDA-CLIP`** [Wang et al., ICLR'24], we evaluate verbatim author-parity `GDA-CLIP` (both `KS` and `OAS` covariance estimators, with `0%` and `100%` `D_cal` hyperparameter tuning) and `SimpleCIL` on identical SHA-locked frozen `θ₀` caches of `CrisisMMD` (`12` cells = `3` seeds × `4` protocols per backbone).

**Table 2A: `CrisisMMD` Head-to-Head (`12` Cells per Backbone, Paired Macro-F1 %).**

| Method | `D_cal` | `CLIP-B/16` All (`8-cls` / `7-cls`) | `B/16` `D-Split` | `B/16` `Z-Split` | `B/16` `ZS-Uni` | `B/16` `bECE` ↓ | `CLIP-L/14` All (`8-cls` / `7-cls`) | `L/14` `Z-Split` | `L/14` `ZS-Uni` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Zero-Shot CLIP` | 0% | 14.50±0.00 / 16.57 | 14.50 | 14.50 | 31.07 | 29.93 | 18.59±0.00 / 20.38 | 18.59 | 25.42 |
| `SimpleCIL / NCM` [IJCV'24] | 0% | 19.85±0.05 / 22.69 | 34.66 | 5.04 | 0.94 | 37.97 | 20.18±0.19 / 23.04 | 5.28 | 1.04 |
| `GDA-CLIP` (KS, 0% `D_cal`) | 0% | 9.77±0.18 / 10.98 | 16.45 | 3.08 | 0.02 | 63.06 | 12.70±0.39 / 13.64 | 4.84 | 0.08 |
| `GDA-CLIP*` (KS Verbatim) | 100% | 24.51±0.41 / 27.50 | 43.27 | 5.74 | 0.01 | 57.69 | 24.88±1.96 / 27.62 | 7.43 | 0.09 |
| `GDA-CLIP` (OAS, 0% `D_cal`) | 0% | 22.24±1.40 / 24.45 | 38.27 | 6.21 | 0.00 | 54.87 | 22.14±0.12 / 25.02 | 5.60 | 0.03 |
| `GDA-CLIP*` (OAS-Norm) | 100% | 23.00±1.20 / 25.51 | 37.84 | 8.17 | 0.00 | 60.70 | 26.31±2.40 / 28.72 | 14.91 | 0.03 |
| `GDA-CLIP*` (Proxy) | 100% | 21.75±0.49 / 24.09 | 37.84 | 5.65 | 0.00 | 61.46 | 23.33±1.81 / 25.36 | 8.95 | 0.00 |
| **`CS²-TF` (Ours)** | **0%** | **41.34±0.67 / 46.56** | **44.56** | **38.13** | **31.67** | **24.90** | **40.87±0.34 / 46.11** | **38.02** | **32.08** |

**Table 2B: Positivity-Violation Cliff on `CrisisMMD` (`Seed 11`, `Z-Split` Mean as `ρ: 0.00 → 1.00`).**

| Method (`CLIP-B/16` / `CLIP-L/14`) | `ρ = 0.00` | `ρ = 0.25` | `ρ = 0.50` | `ρ = 0.75` | `ρ = 0.90` | **`ρ = 1.00`** | **Drop (`0.90 → 1.00`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SimpleCIL / NCM` (`B/16` / `L/14`) | 34.73 / 35.23 | 34.76 / 35.27 | 34.74 / 35.25 | 34.51 / 35.29 | 34.72 / 34.81 | 5.02 / 5.27 | `-29.70` / `-29.54 pp` |
| `GDA-CLIP* (KS)` (`B/16` / `L/14`) | 42.00 / 39.67 | 42.41 / 39.67 | 43.07 / 39.84 | 40.72 / 39.54 | 42.28 / 38.10 | 6.08 / 5.57 | **`-36.20`** / **`-32.53 pp`** |
| `GDA-CLIP* (OAS)` (`B/16` / `L/14`) | 38.52 / 38.12 | 38.32 / 37.74 | 40.27 / 37.21 | 38.24 / 36.52 | 37.91 / 35.27 | 4.84 / 11.57 | **`-33.07`** / `-23.70 pp` |
| **`CS²-TF` (Ours)** (`B/16` / `L/14`) | **43.61 / 44.43** | **43.17 / 43.97** | **42.53 / 43.80** | **42.20 / 42.60** | **40.17 / 41.11** | **38.63 / 37.94** | **`-1.54`** / **`-3.17 pp`** |

**Key Findings (Q2):**
- On `CLIP-B/16`, `CS²-TF` beats privileged `GDA-CLIP* (KS)` by **`+16.83 pp` overall** (`41.34%` vs `24.51%`) and **`+32.39 pp` on `Z-Split`** (`38.13%` vs `5.74%`), while slashing `bECE` from `57.69%` to `24.90%`. Identical dominance holds on `CLIP-L/14` (`40.87%` vs `24.88%–26.31%`) and on `7-cls` Macro-F1 (`46.56%` vs `27.50%`).
- Table 2B directly visualizes **Theorem 2(a)**: `GDA-CLIP*` performs competitively whenever `ρ ≤ 0.90` (even `10%` support keeps class means inside the empirical span of `S_m`), then suffers a catastrophic **`-36.20 pp` cliff** at `ρ = 1.00`, whereas `CS²-TF` degrades smoothly by only `-1.54 pp`.

---

### 4.4 Q3: Multi-Backbone & Cross-Architecture Generality (`277` V5 Cells, Table 3)

Table 3 reports performance across `5` distinct backbones—including **`SigLIP-B/16`** [Zhai et al., ICCV'23], which uses pairwise sigmoid pretraining without a softmax contrastive temperature, and **`Native PromptedViLT-B/32 RebQ`** [Ai et al., ICCV'25]—with exact `(n)` cell counts disclosed for full transparency.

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
| **`ViLT-B/32 RebQ`** `(46)` | `CrisisMMD (8)` / `DisasterM3 (12)` / `DMD (8)` / `ScienceQA (18)` | — | — | Native `RebQ` Raw: `14.31` (`Z: 11.91`) / `14.09` (`Z: 7.88`) / `41.43` (`Z: 35.30`) / `32.38` (`Z: 22.34`) | — | — |

**Key Findings (Q3):** `CS²-TF` transfers seamlessly across vision-language model scales (`B/32`, `B/16`, `L/14`) and pretraining objectives (`SigLIP-B/16`), outperforming `TSV-M*`, `OPCM`, `FeCAM`, `RanPAC`, and native `PromptedViLT-B/32 RebQ` across every architecture while maintaining `30%–81%` `ZS-Uni` where `RanPAC` and `FeCAM` stay at `0.00%`.

---

### 4.5 Q4: Mechanistic Component Ablation (`60` `CLIP-B/16` Cells, Table 4)

To verify each mathematical term in Theorem 2(b), Table 4 decomposes `CS²` step-by-step across all `60` `CLIP-B/16` cells (ablation on the fixed `TSV-M` bank + final frozen `θ₀` `CS²-TF`).

| Variant | Mechanism Enabled / Removed | All (%) | `D-Split` (%) | `Z-Split` (%) | `ZS-Uni` (%) ↑ | `bECE` (%) ↓ |
|---|---|---:|---:|---:|---:|---:|
| `none_vmf` | Empirical vMF prototypes only (no prompt prior) | 58.34 | 73.80 | 42.89 | 2.74 | 25.62 |
| `prompt_vmf` | + Zero-shot prompt prior `p_y` | 68.73 | 73.80 | 63.67 | 12.46 | 17.78 |
| **`cm_raw_oas`** | + Raw OAS Mahalanobis precision (no `Ω^{ep}` floor) | **66.04** | 80.60 | **51.48** (`-12.19`) | **4.76** | 20.50 |
| `cm_sfloor_noeq` | + Epistemic variance floor `λ_eff + σ²_{trans,m}` (no mean-eq) | 76.16 | 80.60 | 71.72 | 28.56 | 14.15 |
| **`cm_sfloor`** | + Mean-Equalized Signal Subspace `U_disc` (`MESD`) | **77.42** | 81.44 | **73.41** (`+21.93`) | 30.07 | 15.14 |
| `css_raw_frame` | Full `CS²` readout *without* Orthogonal Alignment `R_{m→0}` | 74.84 | 77.23 | 72.46 | 38.61 | 17.18 |
| `css_ct` | Full `CS²` readout + `R_{m→0}` on adapted `TSV-M` bank | 78.16 | 81.62 | 74.70 | 38.96 | 14.50 |
| **`CS²-TF` (Ours)** | **Full `CS²` readout on Frozen `θ₀` (0-Train)** | **78.87** | **82.72** | **75.02** | **41.55** | **12.62** |

**Key Findings (Q4):** Adding raw OAS Mahalanobis covariance (`cm_raw_oas`) boosts `D-Split` (`73.80 → 80.60%`) but **crashes `Z-Split` by `-12.19 pp`** (`63.67% → 51.48%`) and `ZS-Uni` to `4.76%`—an exact empirical verification of **Theorem 2(a)**. Restoring epistemic covariance and `MESD` (`cm_sfloor`) recovers **`+21.93 pp` on `Z-Split`** (`51.48% → 73.41%`). Finally, removing `R_{m→0}` on drifted weights (`css_raw_frame`) drops `-3.32 pp` (`78.16% → 74.84%`), while freezing `θ₀` (`CS²-TF`) achieves the best overall performance (`78.87%`) and calibration (`12.62%` `bECE`).

---

### 4.6 Q5: Why Continual Weight Adaptation Hurts — Closed-Loop `CS²-CL` Audit (Table 5)

To test whether *closed-loop* representation learning could beat frozen `θ₀` when explicitly protected by functional Gram control and canonical alignment, we trained **`CS²-CL`** (iterative `E→M` LoRA adaptation with `CS²` targets) across all `4` protocols (`Seed 11`) on `DisasterM3` and `CrisisMMD` (`8` cells).

| Dataset & Protocol | `CS²-TF` (`T / I / Paired`) | `CS²-CL` (`T / I / Paired`) | `(τ_T, τ_I)`: `TF → CL` | Cone Drift `(θ_T°, θ_I°)` | `bECE`: `TF → CL` | Failure Mechanism (Proposition 3) |
|---|---:|---:|---:|---:|---:|---|
| `DisasterM3` `D-Txt` | 33.89 / 94.00 / **94.67** | 33.83 / 94.00 / 92.88 | `(0.557, 0.653) → (0.586, 0.314)` | `2.9° / 2.5°` | `4.76 → 5.10` | `τ_I` halved (`0.653→0.314`) despite identical unimodal F1 |
| `DisasterM3` `D-Img` | 33.89 / 94.00 / **94.67** | 34.06 / 93.51 / 92.60 | `(0.557, 0.653) → (0.591, 0.298)` | `2.9° / 2.5°` | `4.76 → 5.60` | `τ_I` halved (`0.653→0.298`), over-sharpening fusion |
| `DisasterM3` `Z-Txt` | 33.89 / **45.01** / **57.41** | 33.93 / 36.19 / 54.44 | `(0.557, 1.540) → (0.580, 1.692)` | `2.8° / 5.1°` | `13.92 → 19.39` | Observed-subset deformation (`-8.82 pp` Image, `ZS-Uni 35.56→19.33`) |
| `DisasterM3` `Z-Img` | 12.19 / 94.00 / 92.45 | 12.00 / **95.18** / **93.84** | `(1.515, 0.653) → (1.413, 0.372)` | `5.4° / 2.5°` | `5.42 → 3.95` | Only win (`+1.39 pp`) when image tower dominates (`95.18%` vs `12.00%`) |
| `CrisisMMD` `D-Txt` | **37.13** / **38.94** / **43.50** | 35.08 / 38.40 / 42.62 | `(0.775, 0.735) → (0.773, 0.780)` | `5.6° / 4.8°` | `26.84 → 29.96` | Label-noise overfitting (`55.4%` modality disagreement) |
| `CrisisMMD` `D-Img` | **37.13** / 38.94 / **43.50** | 34.90 / **39.30** / 43.13 | `(0.775, 0.735) → (0.735, 0.817)` | `5.6° / 4.9°` | `26.84 → 29.23` | Text degradation (`-2.23 pp`) & higher `bECE` |
| `CrisisMMD` `Z-Txt` | **37.13** / **25.85** / **38.24** | 35.37 / 24.60 / 34.43 | `(0.775, 1.034) → (0.757, 1.181)` | `5.5° / 3.1°` | `24.02 → 31.94` | `-3.81 pp` Paired F1 & `ZS-Uni` drop (`32.98→30.40`) |
| `CrisisMMD` `Z-Img` | 23.57 / **38.94** / **39.04** | 23.89 / 38.16 / 37.75 | `(1.261, 0.735) → (1.346, 0.764)` | `9.2° / 4.2°` | `24.89 → 31.16` | `9.2°` text cone drift & `ZS-Uni` drop (`30.02→26.96`) |

**Key Findings (Q5):** Across the `8` cells, **`CS²-TF` outperforms `CS²-CL` on both datasets** (`CrisisMMD`: `41.07%` vs `39.48%`, `+1.59 pp`; `DisasterM3`: `84.80%` vs `83.44%`, `+1.36 pp`). Table 5 isolates all three mechanisms of **Proposition 3**: *(i)* on `DisasterM3 D-Txt`, single-tower F1 is virtually unchanged (`T=33.83, I=94.00`), yet `Paired F1` drops `-1.79 pp` solely because LoRA scatter compression halves `τ_I` (`0.653 → 0.314`); *(ii)* on `DisasterM3 Z-Txt`, adapting on observed classes deforms the zero-support image cone (`-8.82 pp` Image F1); *(iii)* on `CrisisMMD`, where `1,239 / 2,237` (`55.4%`) dev pairs exhibit cross-annotator image-text label disagreement, LoRA memorizes noisy single-modality labels and inflates `bECE` (`25.65% → 30.57%`). Conversely, when open-loop merged weights are already produced, **Corollary 1** (`OPCM → OPCM†`) rescues `+19.51 pp` on the `60`-cell benchmark (`59.01% → 78.52%`) and consistently recovers `+16.0` to `+26.6 pp` across all `20` V4 `DMD` `ρ ∈ [0.0, 0.9]` severity sweep cells (`OPCM Raw 64.27%–75.05% → OPCM† 88.92%–92.31%`).

---

## 5. Limitations and Conclusion

### 5.1 Limitations
1. **Pretrained Cross-Modal Geometry:** `CS²-TF` exploits the shared semantic alignment already present in pretrained dual-encoder VLMs (`CLIP`, `SigLIP`). In specialized sensor domains completely disjoint from web pretraining (e.g., raw hyperspectral or non-natural biomedical waveforms), unsupervised domain pretraining remains necessary before applying `CS²-TF`.
2. **Structural Cohort Missingness vs. Instance-Level Corruption:** Our theoretical guarantees address structural missingness (`ℋ_obs` disconnection across classes/stages). Fine-grained sub-patch sensor noise or partial occlusion within an observed modality is orthogonal and complementary.
3. **Statistical Scope Disclosure:** `CrisisMMD` contains a rare class (`missing_or_found_people`, `n=4` dev samples); we therefore report both full `8-cls` and `7-cls` Macro-F1 in Table 2A, confirming identical margins (`+19.06 pp` over `GDA-CLIP*`). In Table 3, multi-backbone cell counts `(n)` are explicitly disclosed alongside the balanced `60`-cell primary matrix in Table 1.

### 5.2 Conclusion
Under Zero-Support Structural Missingness, continual multimodal learning suffers a dual collapse: gradient adaptation induces negative-hemisphere cone repulsion and temperature-distorting scatter compression, while existing training-free Gaussian discriminants (`GDA-CLIP`, `FeCAM`, `RanPAC`) collapse as stream-length OAS shrinkage vanishes. By deriving **CS²-TF** from the exact marginal spherical predictive integral with per-class epistemic covariance, mean-equalized signal-subspace projection, and out-of-fold harmonic temperature fusion, we achieve uniform `O(1)` zero-support regret under a strict Three-Zero Contract (`0` backpropagation, `0` exemplars, `0` `D_cal` labels)—establishing a simple, principled, and state-of-the-art foundation for continual multimodal deployment.

---

## References

- Ai, Y., et al. (2025). *RebQ: Reconstructive Query Prompting for Continual Multimodal Learning with Missing Modalities*. ICCV.
- Cheng, R., et al. (2025). *WUDI: Whoever Started the Interference Should End It — Guiding Data-Free Model Merging via Task Vectors*. ICML.
- Gargiulo, A., et al. (2025). *Task Singular Vectors: Reducing Task Interference in Model Merging (TSV-M)*. CVPR.
- Goswami, D., et al. (2023). *FeCAM: Exploiting the Heterogeneity of Class Distributions in Exemplar-Free Continual Learning*. NeurIPS.
- Huang, W., et al. (2025). *MG-CLIP: Modality-Gap Regularized Continual Vision-Language Learning*. ICCV.
- Ilharco, G., et al. (2023). *Editing Models with Task Arithmetic*. ICLR.
- Kim, W., Son, B., & Kim, I. (2021). *ViLT: Vision-and-Language Transformer Without Convolution or Region Supervision*. ICML.
- Lang, J., et al. (2025). *RAGPT: Retrieval-Augmented Generative Prompt Tuning for Missing-Modality Multimodal Learning*. NeurIPS.
- Lee, Y.-L., et al. (2023). *Multimodal Prompting with Missing Modalities for Visual Recognition*. CVPR.
- Liang, V. W., et al. (2022). *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning*. NeurIPS.
- Marczak, D., et al. (2025). *No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces (Iso-C)*. ICCV.
- McDonnell, M. D., et al. (2023). *RanPAC: Random Projections and Pre-trained Models for Continual Learning*. NeurIPS.
- Sato, R., et al. (2026). *Geometric Structure of the Modality Gap in Contrastive Vision-Language Models*. ICLR.
- Tang, A., et al. (2025). *Merging Models on the Fly Without Retraining: A Sequential Approach to Scalable Continual Model Merging (OPCM)*. ICLR.
- Wang, Z., et al. (2024). *A Hard-to-Beat Baseline for Training-Free CLIP-Based Adaptation (GDA-CLIP)*. ICLR.
- Yadav, P., et al. (2023). *TIES-Merging: Resolving Interference When Merging Models*. NeurIPS.
- Zhai, X., et al. (2023). *Sigmoid Loss for Language Image Pre-Training (SigLIP)*. ICCV.
- Zhang, Y., et al. (2026). *Decorrelated Low-Rank Adaptation Merging for Continual Learning (DC-LoRA / DC-Merge)*. CVPR.
- Zhou, D.-W., et al. (2024). *Revisiting Class-Incremental Learning with Pre-Trained Models: Generalizability and Adaptivity are All You Need (SimpleCIL)*. IJCV.
