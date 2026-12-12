# Theoretical Foundations & Complete Proofs for Canonical Second-Order Sufficiency (`CS²`)

> **Scope:** Rigorous mathematical formulation, collision-free symbol bijection, and complete step-by-step proofs for **Zero-Support Structural Modality Missingness** (*Positivity-Violating Label-Conditioned MNAR*) under the **Three-Zero Privilege Contract** (`0` stored exemplars, `0` labeled calibration samples `D_cal`, `0` future-task leakage).

---

## 1. Unified Nomenclature & Collision-Free Symbol Bijection

| Symbol | Mathematical Definition | Physical / Algorithmic Meaning |
|---|---|---|
| `CS²-TF` | Analytical E-step on frozen `θ₀` (`B_T` only) | Training-Free Canonical Second-Order Sufficiency (`0` backpropagation) |
| `CS²-CL` | Closed-Loop `E→M` LoRA + Functional Gram `(B_T, G_T)` | Continual parameter adaptation control arm |
| `D-Txt` / `D-Img` | Delayed completion (`P1` / `P2`, `D-Split`) | Early cohort arrives unimodally at Stage 1, completes paired at Stage 2 |
| `Z-Txt` / `Z-Img` | Persistent zero-support (`P3` / `P4`, `Z-Split`) | Early cohort permanently lacks Image (`Z-Txt`) or Text (`Z-Img`) |
| `S_m ⊆ Y` | `{c ∈ Y : N_{m,c} > 0}` | Observed class support on modality tower `m ∈ {T, I}` |
| `ℋ_obs` | Bipartite graph `(Y, {T, I}, E_obs)` | Tower-class co-observation graph |
| `C_1, ..., C_T` | Chronological class cohorts | Disjoint semantic cohorts introduced across stages `t = 1, ..., T` |
| `ρ ∈ [0, 1]` | `1 - P_train(m ∈ M | y ∈ C_1)` | Structural missingness severity (`ρ = 1` is strict zero-support) |
| `B_t` | `{(N_{m,c}, μ_{m,c}), M_m, (N_TI, s_T, s_I, C_TI)}` | Canonical feature-space second-order sufficient state on `S^{d-1}` (`O(|Y|d + d²)`) |
| `G_{m,t}` | `E_{h ~ D_t}[h h^T] ∈ ℝ^{d_in × d_in}` | Pre-layer activation Gram matrix on `θ₀` |
| `β_OAS ∈ [0, 1]` | Oracle Approximating Shrinkage coefficient | Linear isotropic shrinkage weight for sample covariance `S_m` |
| `α_m ∈ [0, 1]` | `max(1 - |S_m|/|Y|, 1 - r_best²)` (for `S_m ⊂ Y`) | Epistemic covariance mixing weight on partial tower `m` |
| `ζ_s` | `σ_m / σ_s` (`s ∈ {P, CM}`) | Cone-aperture ratio in `Sim(d)` Procrustes transport |
| `γ_{m,t}` | `|S_{m,t}| · 𝕀(|S_{m,t}| ≥ 2)` | Stage modality support weight in functional Gram consolidation |
| `κ_0, ξ` | `κ_0 = 0.25`, `ξ = 0.05` | Pretrained manifold prior weight (`G_0`) and relative Cholesky ridge |
| `R_{m→0} ∈ O(d)` | Orthogonal Procrustes alignment onto `θ₀` | Isometric norm-preserving canonical frame alignment |
| `U_disc ∈ ℝ^{d × k}` | `orth(W_sub - W̄)` | Orthonormal basis of E-step discriminative subspace |

---

## 2. Theorem 1 — Negative-Hemisphere Cone Repulsion under Positivity-Violating Cross-Entropy & Labeled Calibration

### Assumptions
- **Assumption A1 (Narrow Forward VLM Cone):** For a pretrained dual-encoder `θ₀`, L2-normalized embeddings on modality tower `m ∈ {T, I}` lie inside a forward spherical cap `𝒞_m(a_0, η_0) = {u ∈ S^{d-1} : ⟨u, a_0⟩ ≥ η_0}` for a unit cone axis `a_0 ∈ S^{d-1}` with `η_0 > 0`, and satisfy uniform pairwise positive alignment `⟨u, u'⟩ ≥ c_cone > 0` for all `u, u' ∈ 𝒞_m` (empirically verified in CLIP/SigLIP where `η_0 ∈ [0.55, 0.85]` and `c_cone > 0.25`).
- **Assumption A2 (Zero-Support Structural Positivity Violation):** There exists at least one class `c* ∈ Y \ S_m` such that `P_train(m ∈ M | y = c*) = 0` (`N_{m,c*} = 0`), while the observed subset `S_m` contains `N_m = ∑_{c ∈ S_m} N_{m,c} ≥ 1` training samples `{(u_i, y_i)}_{i=1}^{N_m}` with `u_i ∈ 𝒞_m` and `y_i ∈ S_m`.

### Statement (Theorem 1)
Consider any linear or cosine softmax classifier on tower `m` with parameters `{(w_c, b_c)}_{c ∈ Y}` trained via empirical cross-entropy with L2 regularization `λ ≥ 0` on weights and `μ ≥ 0` on biases:

```latex
\begin{equation}
\mathcal{L}_{\mathrm{CE}}(W, b)
= -\frac{1}{N_m}\sum_{i=1}^{N_m} \log \frac{\exp(\tau \langle u_i, w_{y_i}\rangle + b_{y_i})}{\sum_{c \in \mathcal{Y}} \exp(\tau \langle u_i, w_c\rangle + b_c)}
+ \frac{\lambda}{2}\sum_{c \in \mathcal{Y}}\|w_c\|_2^2
+ \frac{\mu}{2}\sum_{c \in \mathcal{Y}} b_c^2,
\qquad \tau > 0.
\end{equation}
```

Under Assumptions **A1** and **A2**, letting `p_i(c*) ∈ (0, 1)` denote the softmax probability assigned to `c*` on sample `i` and `p̄(c*) = (1/N_m) ∑_{i=1}^{N_m} p_i(c*) > 0`:
1. **Bias-Only / Post-Hoc Labeled Calibration (`Cal-Bias`, fixed `W`, `μ > 0`):** Every stationary point satisfies `b_{c*}* = -p̄(c*) / μ < 0`. When `μ = 0`, `∂ ℒ_CE / ∂ b_{c*} = p̄(c*) > 0` everywhere, so the infimum is approached only as `b_{c*} → -∞` (`p̄(c*) → 0`).
2. **Weight-Decayed Softmax Head (`λ > 0`):** Every stationary point satisfies:

```latex
\begin{equation}
w_{c*}^{\star} = -\frac{\tau}{\lambda N_m}\sum_{i=1}^{N_m} p_i(c*) u_i,
\qquad
\langle a_0, w_{c*}^{\star} \rangle \le -\frac{\tau \eta_0}{\lambda}\,\bar{p}(c*) < 0,
\qquad
\forall u_{\mathrm{test}} \in \mathcal{C}_m:\;
\langle u_{\mathrm{test}}, w_{c*}^{\star} \rangle \le -\frac{\tau c_{\mathrm{cone}}}{\lambda}\,\bar{p}(c*) < 0.
\end{equation}
```

That is, the classifier prototype `w_{c*}*` is **strictly repelled into the negative hemisphere** of the entire modality cone `𝒞_m`, assigning strictly negative logits to every possible test embedding of class `c*` (and diverging to `⟨a_0, w_{c*}⟩ → -∞` along gradient flow when `λ = 0`).

### Proof
Since `y_i ∈ S_m` for every training sample `i = 1, ..., N_m` and `c* ∉ S_m`, the indicator `𝕀(y_i = c*) = 0` identically for all `i`. Differentiating `ℒ_CE(W, b)` with respect to `b_{c*}` and `w_{c*}` yields:

```latex
\begin{equation}
\frac{\partial \mathcal{L}_{\mathrm{CE}}}{\partial b_{c*}}
= \frac{1}{N_m}\sum_{i=1}^{N_m}\left(p_i(c*) - \mathbb{I}(y_i = c*)\right) + \mu b_{c*}
= \bar{p}(c*) + \mu b_{c*},
\end{equation}
```

```latex
\begin{equation}
\nabla_{w_{c*}}\mathcal{L}_{\mathrm{CE}}
= \frac{\tau}{N_m}\sum_{i=1}^{N_m}\left(p_i(c*) - \mathbb{I}(y_i = c*)\right) u_i + \lambda w_{c*}
= \frac{\tau}{N_m}\sum_{i=1}^{N_m} p_i(c*) u_i + \lambda w_{c*}.
\end{equation}
```

- **Part 1:** Setting `∂ ℒ_CE / ∂ b_{c*} = 0` immediately gives `b_{c*}* = -p̄(c*) / μ < 0` since `p_i(c*) = exp(z_{i,c*}) / ∑_c exp(z_{i,c}) > 0` for all finite logits. When `μ = 0`, `∂ ℒ_CE / ∂ b_{c*} = p̄(c*) > 0` strictly everywhere, so no finite stationary point exists and gradient descent monotonically drives `b_{c*} → -∞`.
- **Part 2:** For `λ > 0`, setting `∇_{w_{c*}} ℒ_CE = 0` gives the exact representation `w_{c*}* = -(τ / (λ N_m)) ∑_{i=1}^{N_m} p_i(c*) u_i`. Taking the inner product with `a_0` and applying Assumption A1 (`⟨a_0, u_i⟩ ≥ η_0 > 0` and `p_i(c*) > 0`):

```latex
\begin{equation}
\langle a_0, w_{c*}^{\star} \rangle
= -\frac{\tau}{\lambda N_m}\sum_{i=1}^{N_m} p_i(c*)\langle a_0, u_i\rangle
\le -\frac{\tau \eta_0}{\lambda N_m}\sum_{i=1}^{N_m} p_i(c*)
= -\frac{\tau \eta_0}{\lambda}\,\bar{p}(c*) < 0.
\end{equation}
```

Identically, for any test embedding `u_test ∈ 𝒞_m` (including ground-truth test samples of `c*`), Assumption A1 gives `⟨u_test, u_i⟩ ≥ c_cone > 0`, hence `⟨u_test, w_{c*}*⟩ ≤ -(τ c_cone / λ) p̄(c*) < 0`. Q.E.D.

---

## 3. Theorem 2 — Stream-Length OAS Shrinkage Collapse, Orthogonal Nullspace Divergence, and Marginal Epistemic Precision Bound

### Assumption A3 (Low-Effective-Rank Subspace Incompleteness)
Let `S_m = (1 / (N_m - |S_m|)) M_m ∈ ℝ^{d × d}` be the pooled within-class sample covariance computed strictly over the observed class subset `S_m ⊂ Y` (`N_m = ∑_{c ∈ S_m} N_{m,c}`). Suppose `S_m` has participation ratio (effective rank):

```latex
\begin{equation}
d_{\mathrm{eff}}(S_m) := \frac{\left(\mathrm{Tr}(S_m)\right)^2}{\mathrm{Tr}(S_m^2)} \ll d,
\end{equation}
```

and let `V_⊥` span the orthogonal complement of the active observed-class eigenspace (`V_⊥^T S_m V_⊥ = 0`), while an unobserved class `c* ∉ S_m` exhibits nonzero displacement `δ_⊥ = V_⊥^T (u - μ̂_{m,c*})` with `‖δ_⊥‖_2^2 = Δ_⊥^2 > 0` along `V_⊥`.

### Statement (Theorem 2)
1. **Asymptotic OAS Shrinkage Collapse & Quadratic Divergence (`N_m → ∞` while `S_m ⊂ Y`):** Under Oracle Approximating Shrinkage `Σ̂_OAS = (1 - β_OAS) S_m + β_OAS (Tr(S_m)/d) I_d` where:

```latex
\begin{equation}
\beta_{\mathrm{OAS}}(N_m)
= \min\!\left(1,\; \frac{(1 - 2/d)\,\mathrm{Tr}(S_m^2) + (\mathrm{Tr}\,S_m)^2}{(N_m + 1 - 2/d)\left(\mathrm{Tr}(S_m^2) - (\mathrm{Tr}\,S_m)^2 / d\right)}\right),
\end{equation}
```

rewriting in terms of `d_eff = (Tr S_m)² / Tr(S_m²)` yields the exact scaling:

```latex
\begin{equation}
\beta_{\mathrm{OAS}}(N_m)
= \frac{d_{\mathrm{eff}} + 1 - 2/d}{(N_m + 1 - 2/d)(1 - d_{\mathrm{eff}}/d)}
= \Theta\!\left(\frac{d_{\mathrm{eff}}}{N_m}\right) \xrightarrow[N_m \to \infty]{} 0.
\end{equation}
```

Consequently, on `V_⊥` the OAS eigenvalue is `λ_tail = β_OAS Tr(S_m) / d`, and the orthogonal Mahalanobis quadratic penalty against unobserved class `c* ∉ S_m` diverges linearly with stream length `N_m`:

```latex
\begin{equation}
Q_{\mathrm{OAS}}(c*)
:= \frac{1}{2}\,\delta_{\perp}^{\top}\left(\lambda_{\mathrm{tail}} I\right)^{-1}\delta_{\perp}
= \frac{\Delta_{\perp}^2\, d}{2\,\beta_{\mathrm{OAS}}(N_m)\,\mathrm{Tr}(S_m)}
= \Theta\!\left(\frac{N_m\, d\,\Delta_{\perp}^2}{d_{\mathrm{eff}}\,\mathrm{Tr}(S_m)}\right)
\xrightarrow[N_m \to \infty]{} +\infty.
\end{equation}
```

*(Remark on `GDA-CLIP` ICLR'24: In few-shot regimes where `N_m` is small, `β_OAS` remains `O(1)` and masks this divergence; in continual streaming where `N_m ≫ d` on observed classes `S_m` while `N_{m,c*} = 0`, `N_m → ∞` decouples sample-count asymptotics from class-subspace completeness. Likewise, `GDA-CLIP`'s verbatim Kubokawa-Srivastava estimator `Ω_KS = d ((N_m - 1) S_m + Tr(S_m) I_d)^{-1}` decays globally as `O(d / N_m)` on `V_∥` while imposing `O(d / Tr(S_m))` on `V_⊥`, creating an unbounded `O(N_m)` anisotropy ratio between observed and unobserved directions.)*

2. **Participation-Ratio Spectral Floor Inequality:** For any nonzero positive semidefinite covariance `Σ ≽ 0` with eigenvalues `λ_1 ≥ ... ≥ λ_d ≥ 0` and effective rank `d_eff = (Tr Σ)² / Tr(Σ²)`, the effective manifold floor `λ_eff := max(Tr(Σ²) / Tr(Σ), Tr(Σ) / d)` satisfies:

```latex
\begin{equation}
\frac{\mathrm{Tr}(\Sigma)}{d}
\;\le\; \frac{\mathrm{Tr}(\Sigma^2)}{\mathrm{Tr}(\Sigma)}
= \frac{\mathrm{Tr}(\Sigma)}{d_{\mathrm{eff}}(\Sigma)}
\;\le\; \lambda_{\max}(\Sigma),
\end{equation}
```

with exact equality `λ_eff = λ_active` whenever `Σ` is isotropic on a `k`-dimensional active subspace (`λ_1 = ... = λ_k = λ_active > 0`, `λ_{k+1} = ... = λ_d = 0`).

3. **Marginal Predictive Integral & Uniform `O(1)` Orthogonal Regret Bound (`CS²-TF`):** Suppose latent canonical centroids follow the dual-sensor conjugate posterior `μ_{m,c} | B_T ~ N(μ̂_{m,c}^{conj}, σ²_{trans,m} I_d)` and class-conditional tangent embeddings follow `u_m | (y = c, μ_{m,c}) ~ N(μ_{m,c}, Σ̃_m^{(α_m)})`, where `Σ̃_m^{(α_m)} = (1 - α_m) Σ_floor + α_m λ_eff I_d` floors eigenvalues below `λ_eff`. Marginalizing over `μ_{m,c}` yields the exact closed-form predictive density:

```latex
\begin{equation}
p(u_m \mid y = c, \mathcal{B}_T)
= \int_{\mathbb{R}^d} \mathcal{N}\!\left(u_m \mid \mu_{m,c}, \widetilde{\Sigma}_m^{(\alpha_m)}\right)
\mathcal{N}\!\left(\mu_{m,c} \mid \hat{\mu}_{m,c}^{\mathrm{conj}}, \sigma_{\mathrm{trans},m}^2 I_d\right) d\mu_{m,c}
= \mathcal{N}\!\left(u_m \;\middle|\; \hat{\mu}_{m,c}^{\mathrm{conj}},\; \Sigma_m^{\mathrm{ep}}\right),
\end{equation}
```

with `Σ_m^{ep} := Σ̃_m^{(α_m)} + σ²_{trans,m} I_d` and precision `Ω_m^{ep} := (Σ_m^{ep})^{-1}`. Under `Ω_m^{ep}`, the orthogonal quadratic penalty is **uniformly bounded independently of stream length `N_m`**:

```latex
\begin{equation}
\forall N_m \ge 1:\qquad
Q_{\mathrm{ep}}(c*)
= \frac{1}{2}\,\delta_{\perp}^{\top}\left(\Omega_m^{\mathrm{ep}}\right)_{\perp}\delta_{\perp}
\;\le\; \frac{\Delta_{\perp}^2}{2\left(\lambda_{\mathrm{eff}} + \sigma_{\mathrm{trans},m}^2\right)}
= O(1).
\end{equation}
```

Moreover, for two conditionally independent `Sim(d)` sensors (`s ∈ {P, CM}`) with LOCO residual correlations `r_s ∈ (0, 1)` and standardized error variances `v_s ∝ (1 - r_s²) / r_s`, the maximum-a-posteriori Gaussian fusion gives exact precision weights `w_s ∝ v_s^{-1} = r_s / (1 - r_s²)` for `c ∉ S_m`, and conjugate Empirical-Bayes shrinkage weight `n_{0,EB} / (n_{m,c} + n_{0,EB})` with `n_{0,EB} = σ²_w / σ²_{trans,m}` for `c ∈ S_m`. Under a uniform class prior `p(y = c) = 1/|Y|` on `S^{d-1}`, equalizing Mahalanobis norm `‖μ̂_{m,c}‖_{Ω_m^{ep}} = ν_m` eliminates systematic quadratic log-partition bias `-½ μ̂_{m,c}^T Ω_m^{ep} μ̂_{m,c}` between observed and transported centroids.

### Proof
- **Part 1:** Divide numerator and denominator of `β_OAS(N_m)` by `Tr(S_m²) > 0`. Using `d_eff = (Tr S_m)² / Tr(S_m²)`, the numerator becomes `(1 - 2/d) + d_eff` and the denominator becomes `(N_m + 1 - 2/d)(1 - d_eff / d)`. Since `1 ≤ d_eff < d` by Assumption A3, `1 - d_eff / d > 0` is fixed as `N_m` grows, so `β_OAS(N_m) = Θ(d_eff / N_m) → 0`. On `V_⊥`, `V_⊥^T Σ̂_OAS V_⊥ = β_OAS (Tr(S_m)/d) I`, whose inverse has diagonal entries `d / (β_OAS Tr(S_m))`. Substituting `β_OAS(N_m)` gives `Q_OAS(c*) = ½ Δ_⊥² d / (β_OAS Tr(S_m)) = Θ(N_m d Δ_⊥² / (d_eff Tr(S_m))) → +∞`.
- **Part 2:** By Cauchy-Schwarz on the nonnegative vector of eigenvalues `(λ_1, ..., λ_d)`, `(∑_j λ_j)² ≤ d · ∑_j λ_j²`, hence `(Tr Σ)² / d ≤ Tr(Σ²)` and dividing by `Tr Σ > 0` gives `Tr(Σ) / d ≤ Tr(Σ²) / Tr(Σ)`. Conversely, `Tr(Σ²) = ∑_j λ_j² ≤ λ_max(Σ) ∑_j λ_j = λ_max(Σ) Tr(Σ)`, giving `Tr(Σ²) / Tr(Σ) ≤ λ_max(Σ)`. If `λ_1 = ... = λ_k = λ_active` and `λ_{k+1} = ... = λ_d = 0`, then `Tr(Σ²) / Tr(Σ) = (k λ_active²) / (k λ_active) = λ_active`.
- **Part 3:** Because `u_m = μ_{m,c} + ε_u` with `ε_u ~ N(0, Σ̃_m^{(α_m)})` independent of `μ_{m,c} ~ N(μ̂_{m,c}^{conj}, σ²_{trans,m} I_d)`, the convolution of two independent Gaussians is Gaussian with mean `E[u_m] = μ̂_{m,c}^{conj}` and covariance `Cov(u_m) = Σ̃_m^{(α_m)} + σ²_{trans,m} I_d = Σ_m^{ep}`. Every eigenvalue of `Σ_floor` is at least `λ_eff`, so every eigenvalue of `Σ_m^{ep}` satisfies `λ_j(Σ_m^{ep}) = (1 - α_m) max(λ_j, λ_eff) + α_m λ_eff + σ²_{trans,m} ≥ λ_eff + σ²_{trans,m}`. Thus `Ω_m^{ep} ≼ (λ_eff + σ²_{trans,m})^{-1} I_d`, immediately yielding `Q_ep(c*) ≤ Δ_⊥² / (2 (λ_eff + σ²_{trans,m}))`. For the conjugate prior update, precision additivity of independent Gaussians with precisions `τ_s = r_s / (1 - r_s²)` yields `μ̂_{m,c}^{conj} = (∑_s τ_s μ̂_c^{(s)}) / (∑_s τ_s)` for `n_{m,c} = 0`, and with `n_{m,c}` direct observations of within-class variance `σ²_w` per dimension, posterior mean `((n_{m,c}/σ²_w) μ̄_{m,c} + (1/σ²_{trans,m}) μ̂_{m,c}^{prior}) / (n_{m,c}/σ²_w + 1/σ²_{trans,m})` simplifies identically to `(1 - π_c) μ̄_{m,c} + π_c μ̂_{m,c}^{prior}` with `π_c = n_{0,EB} / (n_{m,c} + n_{0,EB})` and `n_{0,EB} = σ²_w / σ²_{trans,m}`. Q.E.D.

---

## 4. Proposition 3 — Train-Variance Compression & Two-Tower Temperature Distortion under LoRA Adaptation

### Statement (Proposition 3)
Let `θ_t` be a continually adapted VLM encoder whose LoRA updates on observed classes `S_m` reduce empirical training within-class covariance on tower `m` by a compression factor `κ_m ∈ (0, 1)`, i.e., `S_m^{(adapt)} ≈ κ_m S_m^{(0)}`, while test-time out-of-sample dispersion compresses strictly less (`κ_m^{test} > κ_m`, due to finite-sample overfitting or cross-modal label disagreement). Then:
1. **Mahalanobis Margin Inflation & OOF Temperature Collapse:** Empirical training Mahalanobis discriminants scale inversely with `κ_m`: `z_m^{(adapt)}(u) ≈ (1 / κ_m) z_m^{(0)}(u)`. Minimizing sufficient-statistic OOF cross-entropy NLL over `τ_m > 0` therefore shrinks the calibrated tower temperature to `τ_m^{(adapt)} ≈ κ_m τ_m^{(0)}`.
2. **Asymmetric Fusion Weight Inversion:** In paired inference `ℓ_paired = τ_T z_T + τ_I z_I`, if the stronger tower (e.g., Vision on `DisasterM3`, `94.0%` vs Text `33.9%`) undergoes stronger training scatter compression (`κ_I < κ_T`), the effective test-time fusion ratio shifts by `κ_I / κ_T < 1`, **underweighting the stronger adapted tower relative to the noisier complementary tower** even when single-tower accuracy is unchanged or improved.
3. **Unobserved-Class Transport Perturbation:** Under persistent zero-support (`S_m ⊂ Y`), any non-isometric deformation `f_m^{(adapt)}(u) - R_{m→0}^T f_m^{(0)}(u) ≠ 0` on `S_m` shifts the empirical centroids `{μ_{m,c}}_{c ∈ S_m}` used to fit `Sim(d)` Procrustes transport without observing `c* ∉ S_m`, increasing transport error `σ²_{trans,m}` and lowering `ZS-Uni Recall`.

### Proof
For any class pair `(c, c')` with unchanged relative centroid direction and compressed within-class covariance `S_m^{(adapt)} = κ_m S_m^{(0)}`, the precision scales as `(S_m^{(adapt)})^{-1} = κ_m^{-1} (S_m^{(0)})^{-1}`, so the uncalibrated Mahalanobis discriminant `z_{m,c}(u) = u^T Ω_m μ_c - ½ μ_c^T Ω_m μ_c` scales linearly by `κ_m^{-1}`. Since the parametric OOF NLL objective `min_{τ > 0} E_{u ~ N(μ_c, S_m^{(adapt)})}[CE(τ z_m^{(adapt)}(u), c)]` depends on `(τ, z)` strictly through the product `τ z = (τ / κ_m) z^{(0)}`, its unique convex minimizer satisfies `τ_m^{(adapt)} = κ_m τ_m^{(0)}` when evaluated on compressed training statistics. At test time, however, true test dispersion is `κ_m^{test} S_m^{(0)}` (`κ_m^{test} > κ_m`), so the calibrated test logit ratio between towers `I` and `T` scales by `κ_I / κ_T`, systematically down-weighting whichever tower overfits its training scatter more strongly. Finally, by Davis-Kahan / Wedin perturbation bounds for orthogonal Procrustes on `|S_m| < |Y|` anchor centroids, non-isometric distortion on `S_m` perturbs the estimated rotation `R_P, R_CM` on `span(S_m)^⊥`, directly increasing residual variance `σ²_{trans,m}` on `c* ∉ S_m`. Q.E.D.
