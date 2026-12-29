# BÁO CÁO NGHIỆM THU NGHIÊN CỨU — `<baseline-repo>` / `mnarm-pgm`

- **Ngày báo cáo:** `2026-12-26` (cập nhật hậu `R01c`: `2026-12-27` UTC)
- **Phạm vi kiểm tra:**
  - GitHub baseline: `<baseline-repo>` @ `4972933ba99d4394620289ea2d986bff7fc2220d` (2026-12-17)
  - Gói Google Drive (giữ nguyên bản 100%, **125/125** file khớp SHA-256 trước và sau mọi thực nghiệm): [mnarm_pgm_project.zip](../downloads/mnarm_pgm_project.zip) (`sha256: eb6cb68de116ce2a1f73f34505bf05dbc1bff1a92566bc43ec1f00265787b2f6`) → giải nén tại [mnarm-pgm](../mnarm-pgm)
  - Bài báo tham chiếu: `arXiv:2610.39302` (*Proving and Improving the Platonic Representation Hypothesis with JEPAs*) & `arXiv:2610.00929` (*Platonic Task Arithmetic*, NeurIPS 2026)
  - Chế độ đánh giá: **CrisisMMD v2.0 thật** (`15,845/15,845` ảnh train+dev verified `missing=0, corrupt=0`), `allow_test: false` (`test = 2,237` tuyệt đối không chạm), toàn bộ chạy trên **Colab Tesla T4** (`FP16`, `torch 2.14.1+cu130`, `transformers 4.57.6`).
  - Trạng thái billing sau khi chạy: **`0` phiên active / `0.00 CU/hr`** trên cả 3 tài khoản (`<colab-account-1>`: `358.40 CU`, `<colab-account-2>`: `189.89 CU`, `<colab-account-3>`: `182.78 CU`). *(Ghi chú `R01c`: số dư CU và mốc ngắt `13:26Z` không lưu thành log riêng trên đĩa.)*
  - Kiểm chứng độc lập (đa họ model: **`Claude Opus 5.6 xhigh`** ×3 + **`GPT-6.3 Astra default`** ×1): [R01a](../reviews/R01a-code-math-theory-audit-opus56-xhigh.md) (`933ecb02...`), [R01b](../reviews/R01b-empirical-acceptance-audit-opus56-xhigh.md) (`e0828bc8...`), [R01c](../reviews/R01c-final-signoff-audit-opus56-xhigh.md) (`9ac4bcc4...`), & [R02](../reviews/R02-cross-model-check-gpt63-astra-default.md) (`6210f2eb...`).

---

## 1. Kết luận điều hành (hiệu chỉnh sau `R01b` + `R01c` Opus 5.6 xhigh & `R02` GPT-6.3 Astra)

> **"Trên CrisisMMD dev, PGM hiện tại không mang lại cải thiện đo được nào so với OPCM (`−0.33 pp`, CI 95% `[−1.09, +0.39]`, chưa chứng minh tương đương nhưng không đáng tiếp tục đầu tư). Bước search hệ số `α` chưa từng kích hoạt (`α = 1.0` ở cả 7/7 biến thể). Trên P3/P4, PGM kém hệ thống đóng băng `θ₀` `-1.52 pp` (`200,000` draws: `p_holm_14 = 0.026`, `p_holm_42 = 0.079`; 7-class `p_holm_42 = 0.006` — không tuyên bố ý nghĩa vô điều kiện cho 8-class). Với đặc trưng `θ₀`, thay `b0_bank` bằng `expert bank` làm GIẢM F1 đi `0.970 pp` (`b0_bank − expert_bank = +0.970 pp`, t-test `df = 2` `p = 0.012`; sign-test 3 seed tối thiểu `p = 0.25`). Trên cùng `expert bank`, việc merge tạo hiệu ứng ngược chiều nhất quán 3/3 seed ở `ZS-Uni`: giảm trên P4 (`PGM −2.97 pp`, `OPCM −2.04 pp`) và tăng trên P3 (`PGM +2.09 pp`, `OPCM +2.275 pp`; tương tác `Δ_P3 − Δ_P4`: `PGM +5.062 pp`, `OPCM +4.313 pp`)."**

| Quyết định kiểm chứng (`R01c` Opus 5.6 xhigh + `R02` GPT-6.3 Astra default) | Kết luận | Ghi chú |
|---|---|---|
| **(a) Báo cáo nghiệm thu (đã sửa `F1–F18`, `F22`, `M1–M4`, `m1–m12`, & `R02-M1/m1`)** | **ĐÃ KHẮC PHỤC TOÀN BỘ OFFLINE** (`R02` gốc: `CHANGES_REQUESTED`, `0` blocker, `1` major chiều dấu bank + `1` minor ledger) | Không cần chạy lại GPU cho nghiệm thu; `SHA256SUMS.txt` `238/238`, `mnarm-pgm/` `125/125`, `allow_test: false`. Đã sửa chiều diễn đạt bank (`R02-M1`) và câu precision disclosure ở `EXPERIMENTS.md` (`R02-m1`). Chờ User-Accept Gate. |
| **(b) Nộp `mnarm-pgm` hiện tại vào hội thảo Rank A*** | **`REJECT`** (xác nhận chéo cả `Opus 5.6` & `GPT-6.3 Astra`) | Chỉnh `λ` không cứu được (P3 tại `λ = 0` vẫn chọn `α = 1.0`). Không khái quát hóa phủ định toàn bộ gauge merging — nhưng ngừng đầu tư vào phương pháp hiện tại. |
| **(c) Hướng phát triển tiếp theo** | **Benchmark & Diagnostic (*modality-asymmetric zero-support transfer*) mặc định; pilot gọn `K0b + K1` (`APPROVED`)** | Cắt bỏ sweep `λ` & mở rộng PTA suy đoán (`R02`). Siết `K3`: không đạt ngưỡng so với **bất kỳ 1 trong 2** chuẩn (`OPCM` **hoặc** `θ₀`) đều dừng. |

---

## 2. Bảng trạng thái nghiệm thu (`AC-1`..`AC-6`)

| ID | Hạng mục | Bằng chứng & SHA-256 | Trạng thái |
|---|---|---|---|
| `AC-1` | Kiểm tra code/diff GH vs Drive + pytest CPU/GPU | [diff_gh_vs_drive_pgm.patch](../artifacts/diff_gh_vs_drive_pgm.patch) (87 giống, 13 chỉ có ở zip, 25 sửa — AST 20/24 file `.py` giống hệt GH `4972933`); [pytest_cpu.log](../artifacts/pytest_cpu.log) (`51 passed`, `536e5c46...`); [pytest_gpu.log](../artifacts/pytest_gpu.log) (`1 failed, 20 passed`, lỗi thiết bị `cuda:0` vs `cpu` ở `tests/test_pgm.py:63`, `a2396423...`) | **`CAVEAT`** |
| `AC-2` | Gate `H0` (`H0-full` + `H0-lite`) | [h0_h1_h2_clip_b16.json](../artifacts/diagnostics/h0_h1_h2_clip_b16.json) (`3b501590...`) + S12 (`61a75d0f...`) + S13 (`56f4f0ba...`) + SigLIP (`73a4b767...`); [h0_lite_all_seeds.csv](../artifacts/diagnostics/h0_lite_all_seeds.csv) (`721c58cd...`). Dedup H0-lite (`F15`): `107/108` âm trên CLIP, `3/10` âm trên SigLIP (`F14`). `H0-full` PCA-32 `ρ ≈ 0.07–0.27` trên dev, fail `5/6` run cal nhỏ CLIP (`R01c m4`). Rank đầy chỉ trên `dev`/cal lớn; **trên cal nhỏ 98–105 anchor (`R01c M3`) rank chỉ `88–103/512` (CLIP) & `89–97/768` (SigLIP)**. | **`MISMATCH`** |
| `AC-3` | Gates `H1` & `H2` trên đặc trưng thật | [r01b_remediated_stats.json](../artifacts/diagnostics/r01b_remediated_stats.json) (`bd6e764f...`). `repo_gpa_consensus` trả `cost=inf` (`56/56`). CLIP `H1` raw gap âm `10/12` cells; SigLIP P3 residual `p=0.0308` (`Holm4=0.123`, `cal=0.105`); SigLIP P4 `both_obs` (`m3`): `gap=+0.048`, `p=0.0417`. `H2` LOCO (`M2`): `vis→txt` `0/6` P3/P4 (`2/12` CLIP); `txt→vis` kết quả trái chiều tùy metric lỗi co β vs chuẩn spec. Cross-proto oracle thắng `mean_fill` `5/6`, thắng `negative_sum` `2/6` (`cos=0.0782`); SigLIP `identity_copy=0.6987` > Procrustes (`0.5229 / 0.3864`). | **`MISMATCH`** |
| `AC-4` | Gate `H3` 3 seed CLIP (`P1–P4`, 15 arms) | [PGM_ABLATION.csv](../artifacts/pgm_ablation/PGM_ABLATION.csv) (`da358aa0...`), [h3_paired_contrasts_holm.csv](../artifacts/diagnostics/h3_paired_contrasts_holm.csv) (`a07129bf...`). 12-cell `pgm_full` `0.4030` vs `opcm` `0.4063` vs `θ₀` `0.4098`; `ZS-Uni` (**chỉ P3/P4, 6 cells** — `F5`): `0.2954` vs `0.3012` vs `0.3116`. Bootstrap `200,000` draws (`F1`, `m1`): `ALL` `pgm_full − θ₀ = −0.683 pp` (`p_holm_14=1.00`); `P3/P4` `−1.516 pp` (`p_holm_14=0.0262`, `p_holm_42=0.0785`; 7-class `p_holm_42=0.0059`). Bank decomp (`M1`): `bank_f1 = +0.970 pp` (`p=0.0118`), nhưng ZS-Uni trên cùng bank **ngược chiều P4 vs P3 (`3/3` seed)**. Cả **7/7** biến thể PGM đều có `α=1.0` (`F7`). | **`MISMATCH`** |
| `AC-5` | Root-Cause (`λ`/`γ`/`renorm`) + PTA Probe + SigLIP | [lambda_gamma_probe_clip_b16.json](../artifacts/diagnostics/lambda_gamma_probe_clip_b16.json) (`31b917c7...`), [utd_pta_probe_clip_b16.json](../artifacts/diagnostics/utd_pta_probe_clip_b16.json) (`b2304dab...`), [h0_lite_siglip.csv](../artifacts/diagnostics/h0_lite_siglip.csv) (`7a7125b3...`). Đã sửa `F3`, `F6`, `F8/m2`, `F9`, hạ xuống `CAVEAT` (`F22`). | **`CAVEAT`** |
| `AC-6` | Kiểm chứng độc lập đa họ model (`Opus 5.6 xhigh` + `GPT-6.3 Astra`) & User-Accept Gate | `R01a/b/c` (`claude-opus-5-6`) + `R02` (`modelapi/gpt-6.3-astra`, `6210f2eb...`). Cả 2 họ model đều không còn blocker; toàn bộ `M1–M4`, `m1–m12`, & `R02-M1/m1` đã sửa offline. Chờ quyết định của người dùng ở **User-Accept Gate**. | **`CAVEAT`** |

*(Ghi chú `ESC-1` / `A1` / `F18`: Runtime thực tế dùng `legacy_overlap_contract=False` — `P3/P4` zero-support là `[0,1,2,3]` với stage counts ~`[7539, 3737, 587, 141]` ở Seed 11; `P1/P2` zero-support rỗng. `cal_count` thay đổi theo seed: **Seed 11 `1,604` (`P3 cal_img=98`), Seed 12 `1,644` (`101`), Seed 13 `1,639` (`105`), SigLIP Seed 11 `1,604` (`98`)**. Xem §8 [RESEARCH_SPEC.md](../RESEARCH_SPEC.md#L79-L93).)*

---

## 3. Hiện trạng dự án & Độ toàn vẹn

- **GitHub `<baseline-repo>` (`4972933`) vs bản Drive (`mnarm_pgm_project.zip`):** 87 file giống hệt, 0 file chỉ có ở GitHub, 13 file mới trong bản Drive (module `pgm*.py`, `h0_diagnostic.py`, docs, tests), 25 file sửa (kiểm tra AST cho thấy 20/24 file `.py` giống hệt GH; chỉ 4 file khác do móc nối PGM hooks).
- **Unit tests (Block A trên Tesla T4):** CPU `51 passed in 168.28s`; GPU `1 failed, 20 passed in 40.96s` (`tests/test_pgm.py:63` — lỗi closure trên test, không phải bug thuật toán).
- **Toàn vẹn file & provenance:** [SHA256SUMS.txt](../artifacts/SHA256SUMS.txt) hiện băm đầy đủ **238 file** (gồm `artifacts/`, `scripts_diag/`, `reviews/` cả `R01c` & `R02`, `reports/`, `RESEARCH_SPEC.md`, và `EXPERIMENTS.md`). `mnarm-pgm/` khớp **125/125** byte-for-byte.
- **Sàn nhiễu tái chạy (`R01b F17`):** Do T3 `AgentScope.stop` lúc `13:26Z` thu hồi VM Seed 11 ban đầu sau khi đã tải xong full 15-arm JSON, Block C của Seed 11 phải replay `STAGE_EXPERT_DELTAS.pt` (`opcm`-only) rồi ghép với JSON Seed 11 gốc ([seed11_replay_parity.json](../artifacts/seed11_replay_parity.json): `P4: 0.001092`, `P3: 0.000953`, **`P2: 0.004255`**, `P1: 0.000397`). Mức dao động `0.43 pp` trên P2 lớn hơn chênh lệch trung bình `PGM − OPCM` (`0.33 pp`), nên phải xem đó là sàn nhiễu thực nghiệm. *(Seed 12 & 13 chạy Block C trực tiếp trên checkpoint gốc của chính VM đó.)*

---

## 4. Kết quả thực nghiệm chi tiết

### 4.1 Gate `H3` — So sánh 15 arms (3 seed CLIP-B/16) & 9 arms (1 seed SigLIP-B/16)

**Trung bình 12 cells CLIP-B/16 (`PGM_ABLATION.csv`, `mean-of-cells` primary; `ZS-Uni` chỉ tính trên 6 cells `P3/P4` — `F5`):**

| Arm | Paired F1-8 (12 cells) | ZS-Uni (**6 cells P3/P4**) | bECE (12 cells) | Δ F1 vs OPCM | Δ F1 vs `θ₀` | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| `theta0_frozen` (`b0_bank`) | `0.409837` | `0.311555` | `0.248502` | `+0.35 pp` | — | **Khác bank (`F2`)**; thua `opcm`/`magmax` trên `P1/P2` (`F4`) |
| `opcm` | `0.406322` | `0.301174` | `0.323017` | — | `-0.35 pp` | Merge tham chiếu |
| `magmax` | `0.406256` | `0.300935` | `0.322604` | `-0.01 pp` | `-0.36 pp` | Tốt nhất nhóm merge trên `P1` (`0.4414`) & `P4` (`0.3806`) |
| `pgm_no_gamma` (`α=1.0`) | `0.406372` | `0.301103` | `0.323001` | `+0.00 pp` | `-0.35 pp` | Bỏ `γ` → về lại đúng `opcm` |
| `ties20` | `0.403828` | `0.303823` | `0.324339` | `-0.25 pp` | `-0.60 pp` | — |
| `dc_lora` | `0.403626` | `0.301167` | `0.325379` | `-0.27 pp` | `-0.62 pp` | Cao nhất SigLIP P3 (`0.3745`) |
| `iso_c` | `0.403241` | `0.300630` | `0.325930` | `-0.31 pp` | `-0.66 pp` | Cao nhất CLIP P2 (`0.4414`) |
| **`pgm_full` (= 5 clone khác)** | **`0.403005`** | **`0.295384`** | **`0.324409`** | **`-0.33 pp`** | **`-0.68 pp`** | **Cả 7/7 biến thể PGM đều có `α=1.0` (`F7`)** |
| `mean` | `0.402768` | `0.301787` | `0.321377` | `-0.36 pp` | `-0.71 pp` | — |
| `tsvm` | `0.395991` | `0.297198` | `0.336732` | `-1.03 pp` | `-1.38 pp` | — |

**Phân rã theo từng giao thức (`mean ± std` qua 3 seed CLIP-B/16; SigLIP-B/16 1 seed):**

| Giao thức | `theta0_frozen` (F1 / ZS) | `opcm` (F1 / ZS) | `pgm_full` (F1 / ZS) | Arm merge tốt nhất (F1) |
|---|---|---|---|---|
| **CLIP P4** (3 seeds) | `0.3933±0.0078` / `0.3005` | `0.3801±0.0192` / `0.2689` | `0.3766±0.0155` / `0.2594` | `magmax` `0.3806±0.0144` |
| **CLIP P3** (3 seeds) | `0.3757±0.0060` / `0.3226` | `0.3701±0.0024` / `0.3334` | `0.3622±0.0071` / `0.3314` | `opcm` `0.3701±0.0024` |
| **CLIP P2** (3 seeds) | `0.4351±0.0005` / N/A | `0.4369±0.0035` / N/A | `0.4352±0.0049` / N/A | `iso_c` `0.4414±0.0152` |
| **CLIP P1** (3 seeds) | `0.4351±0.0005` / N/A | `0.4381±0.0035` / N/A | `0.4380±0.0043` / N/A | `magmax` `0.4414±0.0016` |
| **SigLIP P4** (seed 11) | `0.3613` / `0.2572` | `0.3609` / `0.2336` | `0.3663` / **`0.2211`** | `pgm_full` `0.3663` (nhưng ZS tệ nhất!) |
| **SigLIP P3** (seed 11) | `0.3659` / `0.2984` | `0.3708` / `0.2817` | `0.3683` / `0.2839` | `dc_lora` `0.3745` |

**Image-Clustered Bootstrap (`200,000` draws theo 2,237 ảnh dev duy nhất, `mean-of-cells`, Holm-Bonferroni cả trong từng stratum `×14` lẫn toàn cục `×42` — đã sửa `R01b F1` + `R01c m1`):**

| Stratum | So sánh (`pgm_full − ref`) | Δ F1-8 (pp) [95% CI] | `p_8` | `p_holm (×14)` | `p_holm (×42)` | Δ F1-7 (pp) | `p7_holm (×14)` | `p7_holm (×42)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ALL_P1_P4`** | `pgm_full − theta0_frozen` | `−0.683 [−1.770, +0.335]` | `0.19446` | **`1.0000`** *(không ý nghĩa)* | `1.0000` | `−0.666` | `1.0000` | `1.0000` |
| **`P3_P4`** | `pgm_full − theta0_frozen` | `−1.516 [−2.590, −0.558]` | `0.00187` | **`0.0262`** *(ý nghĩa)* | `0.0785` | `−1.504` | **`0.0020`** | **`0.0059`** |
| **`ALL_P1_P4`** | `pgm_full − opcm` | `−0.332 [−1.085, +0.394]` | `0.41456` | `1.0000` | `1.0000` | `−0.042` | `1.0000` | `1.0000` |
| **`P3_P4`** | `pgm_full − opcm` | `−0.574 [−1.643, +0.312]` | `0.31493` | `1.0000` | `1.0000` | `+0.018` | `1.0000` | `1.0000` |
| **`P3_P4`** | `pgm_full − magmax` | `−0.444 [−0.945, −0.004]` | `0.04767` | `0.6197` | `1.0000` | `−0.255` | `1.0000` | `1.0000` |
| **`P3_P4`** | `pgm_full − tsvm` | `+0.775 [−0.120, +1.679]` | `0.09234` | `1.0000` | `1.0000` | `+0.569` | `1.0000` | `1.0000` |

*(Cảnh báo thống kê: bootstrap này coi 3 training seed là cố định. `P3/P4` `pgm_full − θ₀` có biến thiên Monte Carlo nhỏ giữa các RNG seed ở mức `200,000` draws: `p_8 ≈ 0.0016–0.0019`, `p_holm_14 ≈ 0.022–0.027`, `p_holm_42 ≈ 0.066–0.081`; 7-class ở `200,000` draws đạt `p_7 = 0.00014` → `p7_holm_42 = 0.0059` — chặt hơn mức sàn `0.021` khi dùng 4,000 draws. SigLIP P3/P4: mọi `p_holm = 1.0`.)*

**Phân tách Encoder vs Classifier Bank — Tách riêng `P4` & `P3` (`R01b F2` + `R01c M1`, 3 seed CLIP, exact paired Student-`t` `df = 2`):**

| Giao thức | `θ₀(b0_bank) − θ₀(expert_bank)` (F1 / ZS) | `PGM(γ) − θ₀(expert_bank)` (F1 / ZS) | `OPCM − θ₀(expert_bank)` (F1 / ZS) | `max bank parity diff` |
|---|---|---|---|---:|
| **`P4`** (3 seeds) | `+1.278 pp` (`p=0.022`) / `+1.123 pp` (`p=0.084`) | `−0.395 pp` (`p=0.268`) / **`−2.968 pp` (`p=0.021`)** | `+0.045 pp` (`p=0.934`) / **`−2.038 pp` (`p=0.069`)** | `0.226 pp` |
| **`P3`** (3 seeds) | `+0.661 pp` (`p=0.230`) / `+1.200 pp` (`p=0.006`) | `−0.665 pp` (`p=0.204`) / **`+2.094 pp` (`p=0.003`)** | `+0.108 pp` (`p=0.823`) / **`+2.275 pp` (`p=0.006`)** | `0.045 pp` |
| **`P3/P4 mean`** | **`+0.970 pp` (`p=0.012`)** / `+1.161 pp` (`p=0.028`) | `−0.530 pp` (`p=0.224`) / `−0.437 pp` (`p=0.197`) *(che dấu)* | `+0.076 pp` (`p=0.881`) / `+0.118 pp` (`p=0.664`) *(che dấu)* | **`0.226 pp`** |

→ **Diễn giải chính xác (`R01c M1` + `R02-M1`):** Với **đặc trưng `θ₀`**, **thay `b0_bank` bằng `expert bank` làm GIẢM F1 đi `0.970 pp`** (`b0_bank − expert_bank = +0.970 pp`: P3 `+0.661 pp`, P4 `+1.278 pp`, t-test `df = 2` `p = 0.012`; lưu ý sai số bank dựng lại tối đa `0.226 pp`, chưa kiểm tra chiều ngược `b0_bank` trên merged encoders → cần **`K0b`**, và **với 3 seed exact two-sided sign-test tối thiểu là `p = 0.25`** nên mọi `p` tham số nhỏ cần tái lập thêm seed). Riêng với **`ZS-Uni`**, trung bình gộp P3/P4 che mất **hai hiệu ứng ngược chiều nhất quán 3/3 seed**: merge làm **giảm `ZS-Uni` trên P4** (`PGM −3.74 / −2.22 / −2.94 pp`, `OPCM −3.03 / −1.09 / −1.99 pp`) nhưng **tăng `ZS-Uni` trên P3** (`PGM +1.98 / +1.97 / +2.34 pp`, `OPCM +2.35 / +1.94 / +2.54 pp`). **Tương tác giao thức bắt cặp `Δ_P3 − Δ_P4` (`R02`):** `PGM` **`+5.062 pp`** (`+5.720 / +4.190 / +5.276`), `OPCM` **`+4.313 pp`** (`+5.381 / +3.025 / +4.532`).

---

### 4.2 Gates `H0`, `H1`, `H2` (Kiểm chứng giả thuyết nền tảng)

- **`H0` (Tỷ lệ xoay cứng & Rank/Conditioning):**
  - `repo_shuffled_null` trong `h0_diagnostic.py` hỏng hoàn toàn (`R01c m8`: `pgm_full` spanning **`−9.3` đến `−169.4`**, riêng `full`-space `−9.3` đến `−106.4`; toàn bộ các arms spanning `−2.2` đến `−1,841`). Dùng `disp_perm_null` đã sửa:
  - Ở `full` space (`pgm_full`): `CLIP P4 dev_img = −0.0262±0.0071` (`beats: [F,F,F]`), `CLIP P4 dev_txt = +0.1298±0.0077` (`[T,T,T]`), `CLIP P3 dev_img = +0.2144±0.0136` (`[T,T,T]`), `CLIP P3 dev_txt = −0.0189±0.0030` (`[F,F,F]`), `CLIP P2/P1 dev_img = −0.0311 / −0.0234` (`[F,F,F]`). *(Lưu ý `F16`: `opcm` pass `dev_txt` ở `5/6` run P1/P2; SigLIP `P4 dev_img = +0.0123` fail, `P3 dev_img = +0.1467` pass.)*
  - Ở `PCA-32`: `ρ_heldout` chỉ đạt **`0.07–0.27`** trên dev (pass trên dev; **fail ở `5/6` run cal nhỏ CLIP** — riêng Seed 12 P4 `cal_txt` 101 anchor pass ở `ρ = 0.0581`, `R01c m4`).
  - **Rank vs Conditioning (`R01c M3`):** Algebraic rank đầy (`512/512` CLIP, `768/768` SigLIP → `gauge_dim_algebraic = 0`) **chỉ đúng trên `dev` và tập `cal` lớn (~1,600 anchor)**, nhưng ill-conditioned (`cond_k = 37,415.7` CLIP txt, **`131,732.2` SigLIP txt**). **Trên chính tập calibration nhỏ của tháp zero-support (`P3 cal_img` & `P4 cal_txt`, `98–105` anchor), algebraic rank chỉ đạt `88–103/512` (CLIP, `gauge_dim = 83,436–89,676`) và `89–97/768` (SigLIP, `gauge_dim = 224,785–230,181`)** — phép xoay không nhận diện được ngay tại nơi cần nhất! **Không được dùng entropy rank để tính `gauge_dim`.**
  - **H0-lite deduplicated (`F15`):** `107/108` dòng CLIP âm (`min −0.0619`, `max +0.0040`), `3/10` dòng SigLIP âm (`min −0.0019`, `max +0.0245`). Per `F14`, `dF1` chủ yếu kéo điểm về mức `θ₀` nên không dùng làm bằng chứng chống lại xoay.
- **`H1` (`GPA` & Exact Permutation `8! = 40,320`):**
  - `repo_gpa_consensus` trả **`cost = inf`** ở **`56/56`** lần kiểm tra (`fixed_gpa` hội tụ bình thường sau **`4–11` vòng lặp**, `R01c m7`).
  - **CLIP-B/16 (12 cells):** `raw_gap` âm ở **`10/12`** cells (`6/6` P3/P4: `−0.0049` đến `−0.2273`, `p = 0.4992..0.9925`); `res_gap` âm cả `6/6` P3/P4 (`−0.1447` đến `−0.4689`). *(Riêng stage 4 CLIP dương ở 2/3 seed.)*
  - **SigLIP-B/16 (1 seed, *khám phá* — `F10`, `F11`, `R01c m3`):** Test `all-8` trên P3/P4 trộn cả 4 lớp một tháp chưa từng thấy (`F11`). `P4 raw=+0.0379 (p=0.0943), res=+0.1757 (p=0.0991)`; `P4 both_obs` (4 lớp cả 2 tháp cùng thấy): **`gap=+0.0482, p=0.0417`** (mức `p` nhỏ nhất có thể với `4! = 24`); `P3 raw=+0.0703 (p=0.0796), res=+0.3822` (uncorr. `p=0.0308` → **Holm4 `p=0.123`, cal `p=0.105`**). Chưa đủ để khẳng định "H1 đảo dấu giữa CLIP và SigLIP".
- **`H2` (LOCO & Cross-Protocol Zero-Support Dev Oracle — `F12`, `F13`, `R01c M2`):**
  - **LOCO `vis→txt` vs `mean_fill` (cosine):** thắng `0/6` trên CLIP P3/P4, **`2/12`** trên toàn bộ 12 cells CLIP (Seed 11 P1, P2), `0/2` SigLIP (bác bỏ).
  - **LOCO `txt→vis` vs `mean_fill` (trái chiều — trình bày cả 2 độ đo lỗi):** thắng cosine ở `4/6` P3/P4 (**`7/12`** toàn bộ CLIP) + SigLIP P3; thắng đồng thời **cả cosine lẫn lỗi**:
    - Theo **lỗi co `β` (`filled_rel_err`, không phải metric spec)**: `1/6` CLIP P3/P4 (`1/12` toàn bộ CLIP) + SigLIP P3 **thắng**.
    - Theo **lỗi chuẩn spec không co `β` (`rel_err_loco` ở `RESEARCH_SPEC.md:50`)**: **`4/6`** CLIP P3/P4 (**`7/12`** toàn bộ CLIP), nhưng SigLIP P3 **THUA**.
    → Kết luận: **trái chiều (mixed), chưa được xác lập.**
  - **Cross-protocol dev oracle (tách từng control riêng lẻ — `F12/F13`):**
    - CLIP (6 cặp): `mean pred_cos = +0.0782`; thắng `mean_fill` **`5/6`**, thắng `negative_sum` **`2/6`**.
    - **SigLIP (2 cặp):** **`identity_copy = 0.6987` thắng cả hai phép ánh xạ Procrustes** (`P3 txt→vis = 0.5229`, `P4 vis→txt = 0.3864`; `mean_fill = 0.5652 / 0.3832`).

---

### 4.3 Root-Cause (`α=1.0` collapse, Tốc độ) & Probe Khám phá `arXiv:2610.00929` (PTA/UTD)

- **Nguyên nhân kép khiến `α=1.0` (`R01b F8` + `R01c m2`):**
  1. Ở `λ=1.0`, phạt rời khỏi `α=1.0` tối thiểu là `0.0625`, trong khi mức giảm `ε_U²` cấp tower lớn nhất là **`0.0605`** (bản không `γ`, không renorm; còn bản chuẩn `γ` + renorm chỉ **`0.0065`**!).
  2. Quan trọng hơn: trên **P3, ngay tại `λ = 0`**, bản thân `ε_U` vẫn chọn **`α = 1.0` ở `3/3` seed** (cả tower lẫn 12/12 layer!). Riêng P4 Seed 13 giữ `α = 1.0` ở `λ = 0` **chỉ ở cấp tower**; ở **cấp layer** (như `pgm_full` dùng, đo không có `γ`), `4/12` text layers chọn `0.0` (Seed 11: `10/12`, Seed 12: `9/12`). Vì vậy **chỉnh `λ` không cứu được P3/PGM**.
- **Chi phí tính toán P4 (3-seed mean trên T4):** `merge:pgm_tensor = 2,455.26s` (~40.9p), `merge:pgm_full = 1,228.45s` (~20.5p), `merge:pgm_no_eps = 0.46s`, `merge:opcm = 0.45s`. Khi cache `fi_fixed` trong Block C, đúng bước đó trên P4 giảm xuống **`2.9s` (`diff = 0.00e+00`, nhanh gấp ~420×)**.
- **Probe `beta = 0` (`F6`):** `opcm_scalar_shrink_0` là **`θ₀` với expert bank** (không phải shrinkage). Ở P4 7-class F1, `gamma_only_no_renorm` (`0.4275`, và `pgm_tower_g1_r0_lam0.01` lên tới `0.4279`) cao hơn `beta=0` (`0.4270`); ở P3 `ZS-Uni`, `beta=0` tệ nhất (`0.3106` vs `opcm` `0.3333`).
- **Probe khám phá `arXiv:2610.00929` PTA/UTD (`paper_ridge`, `α=0.5`, raw zero-shot không có CS² bank — `F9`):**
  - `theta0_zs_ref = 0.1450`; `opcm_raw_zs_ref = 0.2007` (P4) / `0.1899` (P3).
  - **Paper-faithful `pta_sum_vis_only`:** **`0.1800` (P4) / `0.1556` (P3)** (tốt hơn `θ₀` raw, kém `OPCM` raw).
  - **`pta_sum_both_towers_ext`:** `0.1853` (P4) / **`0.1507` (P3)** *(đã sửa nhãn `0.1618` vốn thuộc bản `zsmask`!)*.
  - **Additivity bất biến tỷ lệ (`F3`, đã rút lại diễn giải "156–158% non-additivity"):** `cos(U_opcm, ΣU_stage)` = **`0.919–0.922`** (CLIP P4 vis, 1-scale residual `0.388–0.394`), **`0.905–0.937`** (CLIP P3 txt, res `0.350–0.426`), **`0.982–0.998`** (2-stage towers, res `0.063–0.187`), **`0.996`** (SigLIP P3 txt, res **`0.093`**).

---

## 5. Tổng hợp kiểm chứng độc lập `Claude Opus 5.6 (effort: xhigh)`

- **`R01a` (Code/Math/Theory pre-audit):** [R01a-code-math-theory-audit-opus56-xhigh.md](../reviews/R01a-code-math-theory-audit-opus56-xhigh.md) (`taskId: ...9693cdc6-584d-4af6-b894-875099f15b2d`).
- **`R01b` (Empirical acceptance audit):** [R01b-empirical-acceptance-audit-opus56-xhigh.md](../reviews/R01b-empirical-acceptance-audit-opus56-xhigh.md) — thread: [Act as the review sub-agent for this task. You are the independent a...](t3-thread://v2/43f21e34-3d8c-44b4-8f11-980f9edbcca6/thread:delegated-task:command%3Amcp%3Aff7348b8-92d2-438c-bd50-098869c46b02%3Adelegate-task%3Ar01b-opus56-xhigh-empirical-audit).
- **`R01c` (Final sign-off audit, vòng 3/3):** [R01c-final-signoff-audit-opus56-xhigh.md](../reviews/R01c-final-signoff-audit-opus56-xhigh.md) (`sha256: 9ac4bcc4...`) — thread: [R01c final sign-off audit (Opus 5.6 xhigh)](t3-thread://v2/43f21e34-3d8c-44b4-8f11-980f9edbcca6/thread:delegated-task:command%3Amcp%3Ad0935f20-01ed-4283-b4b5-4d520acba152%3Adelegate-task%3Ar01c-opus56-xhigh-final-signoff-audit). Kết luận: dữ liệu gốc, biểu đồ (158 cột SVG), SHA-256 đều `PASS`; **`0` blocker, `4` major (`M1–M4`), `12` minor (`m1–m12`)** — đã khắc phục toàn bộ offline sau `R01c`.
- **`R02` (Cross-model check — khác họ model `GPT-6.3 Astra` default, `opencode`):** [R02-cross-model-check-gpt63-astra-default.md](../reviews/R02-cross-model-check-gpt63-astra-default.md) (`sha256: 6210f2eb...`) — thread: [R02 cross-model check (GPT-6.3 Astra default, modelapi)](t3-thread://v2/43f21e34-3d8c-44b4-8f11-980f9edbcca6/thread:delegated-task:command%3Amcp%3Ad2b04cc0-f4cd-44a5-9830-84ec6b6a1948%3Adelegate-task%3Ar02-modelapi-gpt63-astra-default-crosscheck). Đồng thuận `REJECT` & `K0b/K1`, `0` blocker, chỉ ra **1 major biên tập chiều dấu bank (`R02-M1`)** + **1 minor làm rõ độ chính xác ledger (`R02-m1`)** (đã sửa cả 2) cùng **2 bổ sung khoa học**: tương tác `Δ_P3 − Δ_P4` (`PGM +5.062 pp`, `OPCM +4.313 pp`) và giới hạn sign-test 3 seed (`p ≥ 0.25`).
- **Trạng thái xử lý `F1`–`F22` + `M1–M4` + `m1–m12`:** Đã khắc phục toàn bộ các điểm báo cáo/thống kê/biểu đồ CPU (`M1–M4`, `m1–m12`, băm đủ `scripts_diag/` + `reports/` + `RESEARCH_SPEC.md` + `EXPERIMENTS.md`). Ghi chú `m5`: `F19` và `F20` nằm trong script chẩn đoán `scripts_diag/run_pgm_gates_and_probes.py` (không phải repo gốc `mnarm-pgm/`); **giữ nguyên trạng sau chạy GPU để khớp SHA-256 với bản đã thực thi**, và sẽ sửa trước khi chạy `K0b`. Các lỗi repo gốc (`A2, A6, A7, A8, A11`) giữ nguyên trạng để không sửa `mnarm-pgm/`.

---

## 6. Danh mục đầy đủ các tồn tại

1. **Kỹ thuật / Code trong `mnarm-pgm/`:**
   - `gpa_consensus` dừng ở iter 1 trả `cost=inf` (`pgm_shared.py:27-34`, `A4`).
   - `h0_diagnostic.py:41-56` pair-shuffled null sai bản chất (`A3`).
   - `make_vlm_eps_fn` FP32 không cache → chậm ~400× trên P4.
   - `tests/test_pgm.py:63` lỗi thiết bị trên CUDA.
   - `ε_U` (`pgm.py:199-243`) chấm ảnh anchor × prompt *adapted*, không có term bảo toàn plasticity và không chuẩn hóa theo `N·|U|` (`A2`, `A7`).
   - `θ₀_frozen` và các arm merge chấm trên hai classifier bank khác nhau (`F2`).
2. **Toán / Lý thuyết & trích dẫn bài báo:**
   - `arXiv:2610.39302` Theorem 2 áp dụng cho world-state graph kernel tại population optima trong JEPA whitened — **không kiểm chứng hay bị bác bỏ** bởi thí nghiệm CLIP merge logits. Công thức `gauge_dim=(k-r)(k-r-1)/2` không có trong Prop 2 của họ.
   - `arXiv:2610.00929` PTA cộng descriptor, chỉ sửa vision encoder và không nghiên cứu continual learning — **chưa bị bác bỏ** bởi probe hiện tại.
   - `AUTHOR_CODE_PARITY_ICCV.md` ghi sai venue của OPCM (**dòng 14**: `ICLR'25` → thực tế NeurIPS 2025, `arXiv:2501.09522`) và MagMax (**dòng 9**: `CVPR'24` → ECCV 2024; dòng 15 là DOP; `R01c m10`).
   - `PGM_METHOD.md:113` lộ ẩn danh (*"the authors' earlier method"*).
3. **Benchmark & Thống kê:**
   - CrisisMMD chỉ có 8 lớp, **lớp 7 chỉ có 4 mẫu dev** (lật 1 mẫu đổi Macro-F1 **`0.9–5.1 pp`** qua 9 arm độc lập × 12 cells CLIP, `R01c m9`), **`unseen_dev_events = []`** (`new_samples_within_seen_events`), không thể nộp hội thảo Rank A* nếu đứng một mình.
   - `legacy_overlap_contract=False` lệch với `PLANS.json` cũ (`A1`); `cal_count` đổi theo seed và P3 chỉ còn `98–105` ảnh cal.
   - `h0_feats_*.npz` không lưu đặc trưng dev của các model merge (chưa thể tự recompute dev H0/H1/H2 độc lập hoàn toàn từ `.npz`).

---

## 7. Lộ trình phát triển nộp Hội thảo Rank A* 2027 (CVPR / ICCV / NeurIPS / ICML)

Bỏ hướng `mnarm-pgm` hiện tại (đã bị `REJECT` chéo bởi `Opus 5.6` & `GPT-6.3 Astra`). **Cắt bỏ hoàn toàn mọi sweep `λ` bổ sung và không mở rộng PTA mang tính suy đoán (`R02`).** Định khung bài *Benchmark & Diagnostic* làm hướng mặc định như **một nghiên cứu có thể kiểm định bác bỏ về *modality-asymmetric zero-support transfer dưới thay đổi classifier bank*** (bổ sung tower-isolated adaptation controls, matched support masks & update budgets, per-class margins, và dataset thứ 2 có unseen events/domains thật), kèm pilot gọn **`K0b + K1`** trước khi quyết định đầu tư tiếp vào phương pháp mới. Các bài gần nhất cần đọc kỹ trước khi khóa novelty: [`DeLo` (`arXiv:2603.01632`)](https://arxiv.org/abs/2603.01632) và [`Cao et al., ICML 2026`](https://proceedings.mlr.press/v306/cao26h.html).

| Cổng | Thí nghiệm / Mục tiêu | Ngưỡng DỪNG (Kill-Switch) |
|---|---|---|
| **`K0a`** | **CPU-only (ĐÃ HOÀN TẤT):** cố định thống kê image-clustered `200,000` draws & đối chiếu `M1–M3` | Xong trước mọi run GPU mới |
| **`K0b`** | **GPU (`R01c M4` — 3 seed CLIP, P3 & P4):** chạy ma trận đủ **2×3 `{b0_bank, expert_bank} × {θ₀, OPCM, PGM}`** (qua wrapper ngoài hoặc sau khi duyệt `ESC-1`), **lưu đủ `.pt` checkpoints, cả hai bank, predictions, và `dev_feats`** *(không có `.pt`/bank nào của vòng trước còn trên đĩa và runner gốc hard-code `b0_bank` cho `θ₀`)* | Bắt buộc xong để xác nhận lại kết quả bank & P3/P4 trước khi làm xương sống bài báo |
| **`K1`** | Chạy thêm **SigLIP seeds 12 & 13**, đăng ký trước **1 chỉ số H1 duy nhất** (residual, chỉ tính các stage cả 2 tháp cùng train) | Không dương ở `3/3` seed hoặc combined `p ≥ 0.05` → **dừng hướng transfer, chuyển về Benchmark paper** |
| **`K2`** | So sánh phương pháp transfer với **`identity_copy`**, `mean_fill`, và `negative_sum` (chọn dấu trên tập calibration) | Không thắng được **`identity_copy`** trên lớp chưa từng thấy (hiện SigLIP `identity_copy = 0.699` đang thắng Procrustes!) |
| **`K3`** | **Siết chặt (`R01c` + `R02`):** End-to-end `ZS-Uni` **tách riêng P3 và P4**, cùng một classifier bank, so với **cả `OPCM` lẫn `θ₀`** *(vì riêng `OPCM` đã đạt `+2.275 pp` trên `θ₀` ở P3!)* | **Không đạt ngưỡng so với BẤT KỲ một trong hai chuẩn (`OPCM` HOẶC `θ₀`)** (`< +2.0 pp` hoặc clustered 95% CI chứa `0`) → **dừng phát triển phương pháp transfer** |
| **`K4`** | Mở rộng chuẩn A*: **`≥ 3` datasets, `≥ 2` backbones, `≥ 5` seeds**, có ít nhất **1 dataset unseen events/domains**, mỗi lớp `≥ 50` mẫu test, luôn lưu `dev_feats` của merged models & băm `scripts_diag/` | Hiệu ứng chỉ xuất hiện ở 1 dataset hoặc 1 backbone |

---

## 8. File tham chiếu chính
- [RESEARCH_SPEC.md](../RESEARCH_SPEC.md) | [EXPERIMENTS.md](../EXPERIMENTS.md) | [SHA256SUMS.txt](../artifacts/SHA256SUMS.txt)
- [chart1_h3_and_bank_decomp.html](../reports/charts/chart1_h3_and_bank_decomp.html) | [chart2_h0_h1_h2_gates.html](../reports/charts/chart2_h0_h1_h2_gates.html) | [chart3_rootcause_and_pta.html](../reports/charts/chart3_rootcause_and_pta.html)
- [R01a](../reviews/R01a-code-math-theory-audit-opus56-xhigh.md) | [R01b](../reviews/R01b-empirical-acceptance-audit-opus56-xhigh.md) | [R01c](../reviews/R01c-final-signoff-audit-opus56-xhigh.md) | [R02](../reviews/R02-cross-model-check-gpt63-astra-default.md)
