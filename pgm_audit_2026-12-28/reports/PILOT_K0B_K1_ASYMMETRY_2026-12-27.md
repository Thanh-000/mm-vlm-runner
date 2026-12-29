# Báo cáo Nghiệm thu Pilot Vòng 2 (`PILOT_R2`): `K0b + K1 + K2 + K3` & Cơ chế Bất đối xứng Zero-Support (`2026-12-27`)

> **Lưu ý độ chính xác (`R02-m1`):** Mọi bảng dưới đây trình bày giá trị hiển thị đã làm tròn để đọc nhanh. Toàn bộ giá trị đủ độ chính xác (`float64`) nằm trong [pilot_master_stats.json](../artifacts_pilot/diagnostics/pilot_master_stats.json) (`sha256: ee4f5e4f...`) và [pilot_bootstrap_contrasts.csv](../artifacts_pilot/diagnostics/pilot_bootstrap_contrasts.csv) (`sha256: 244ec930...`, `499` dòng). Đặc tả tiền đăng ký: [RESEARCH_SPEC_PILOT.md](../RESEARCH_SPEC_PILOT.md).
>
> **Quy ước dấu (`R02-M1`):** Mọi hiệu ứng bank viết rõ theo chiều: *"thay `b0_bank` bằng `expert_bank` làm thay đổi metric một lượng bằng `expert_bank − b0_bank`"* (giá trị **âm** nghĩa là `expert_bank` làm **giảm** hiệu năng).

---

## 1. Kết luận Điều hành (`Executive Verdict`)

- **Đóng hẳn `mnarm-pgm` ở Rank A\* (`REJECT`):** Trên **toàn bộ `42/42` lần chạy giao thức** (`21` seed-runs × `{P4, P3}` thuộc 5 suite, `0` ngoại lệ), `pgm_full` chọn **`α = 1.0` ở mọi tầng, stage, tower và seed**. So với `OPCM`, `pgm_full` không mang lại cải thiện đo được nào (`P3P4_mean` Paired Macro-F1: `S1_all −0.393 pp`, `37.17% vs 37.56%`, `CI95 [−1.45, +0.42]`, `p = 0.566`; `ZS-Uni −0.508 pp`, `CI95 [−0.75, −0.27]`, `p = 2e-5`; `S2 −0.042 pp`; `S3 −0.001 pp`; `S4 −0.033 pp`; `S5 +0.036 pp`).
- **Phán quyết 3 cổng dừng tiền đăng ký (`K1`, `K2`, `K3`):**
  - **`K1` (Shared-Stage Residual H1):** Primary **`S2` (CrisisMMD SigLIP-B/16) `PASS`** (`3/3` seeds `g_s > 0`, `fisher_p = 0.00531`), nhưng Secondary **`S5` (ScienceQA-MM8 SigLIP-B/16) `FAIL`** (`0/3`, `fisher_p = 0.999985`) và **`S1` (CrisisMMD CLIP-B/16) `FAIL`** (`0/3`, `fisher_p = 0.256614`) → *shift alignment mang tính đặc thù dataset, không phải thuộc tính phổ quát của SigLIP*.
  - **`K2` (Cross-Protocol Zero-Support Dev Oracle):** **`FAIL` trên cả `3/3` suite** (`S2`, `S5`, `S1`). Trên `S2` (primary), Procrustes (`+0.3841`) thua cả 3 control tiền đăng ký: `identity_copy` (`+0.6797`, thắng `0/6`), `mean_fill` (`+0.4124`, thắng `1/6`), và `cal_sign_fill` (`+0.4124`, thắng `1/6`). (Riêng secondary `S1` thắng 3 control tiền đăng ký nhưng thua baseline tham chiếu vô điều kiện thứ 4 `negative_sum`, xem §6.2 & [RESEARCH_SPEC_PILOT.md §7](../RESEARCH_SPEC_PILOT.md).) → **DỪNG VĨNH VIỄN hướng thiết kế thuật toán cross-tower shift transfer.**
  - **`K3` (Dual-Baseline Diagnostic Intervention Gate):** **`FAIL` trên toàn bộ `5` suite × `5` biến thể can thiệp** (tất cả `25/25` đều trượt ngay ngưỡng point-estimate `≥ +2.0 pp`; tu chỉnh đối chuẩn `opcm@b0_bank` ghi nhận tại [RESEARCH_SPEC_PILOT.md §7](../RESEARCH_SPEC_PILOT.md), *chờ người dùng phê duyệt*).
- **Đột phá cho hướng bài Rank A\* 2027 (*Benchmark & Mechanistic Diagnostic Paper*):** Thay vì tiếp tục vá thuật toán merge encoder, `PILOT_R2` xác lập **2 bằng chứng phía classifier head / bank có thể bác bỏ và kiểm chứng lặp lại rõ nét**:
  1. **Bank Mismatch (`K0b`):** Trên CrisisMMD CLIP-B/16 (`S1_all`, **`6/6` seeds đồng nhất**, exact two-sided sign test `p = 0.03125`, exact Wilcoxon `p = 0.03125`), **thay `b0_bank` bằng `expert_bank` làm giảm Paired Macro-F1 trên cả 3 encoder** (`θ₀: −1.070 pp`, `OPCM: −0.871 pp`, `PGM: −1.452 pp`) và làm **xấu calibration `bECE` của `θ₀` từ `24.78% → 31.15%`**. Gần như toàn bộ mức giảm `−1.52 pp` của `PGM vs θ₀` ở Vòng 1 đến từ `expert_bank` (trên `b0_bank`, `pgm_full 38.62% ≈ θ₀ 38.58% ≈ opcm 38.43%`).
  2. **Độ nhạy với Procrustes Re-Anchoring (`Q`) (`R03 M1`):** Bác bỏ mọi giả thuyết phổ quát "P3 > P4": `I = Δ_P3 − Δ_P4` dương mạnh trên CrisisMMD CLIP (`S1_all +3.77 pp`, `6/6`, `p_holm_glob = 0.00032`; `S3 +2.19 pp`, `3/3`), suy yếu trên `S2` SigLIP (`+0.41 pp`), triệt tiêu trên `S4` CLIP (`−0.24 pp`), và **đảo chiều hoàn toàn trên `S5` ScienceQA SigLIP (`−4.05 pp`, `0/3`, `p_holm_glob = 0.00032`)**. Quan trọng nhất: **khi bỏ phép quay `Q` (`zero_mnar_no_reanchor`, `Q = I`), re-anchoring làm thay đổi biên độ và đảo chiều `I` trên cả `S1`/`S3`/`S5`** (`S1: +3.774 → −0.471 pp`; **`S3: +2.194 → −3.363 pp`, độ lớn tuyệt đối *tăng***; `S5: −4.051 → +0.776 pp`), và khi chuyển sang đầu **`raw` frozen prompts**, `I` trên `S1` **đảo sang `−3.65 pp`** (`Δ_P4 = +6.15 pp`, `Δ_P3 = +2.50 pp`). *(Lưu ý: phép loại bỏ `Q = I` mới chứng minh độ nhạy mạnh với `Q`, chưa cô lập duy nhất cơ chế nhân quả — cần đối chứng âm trực giao ngẫu nhiên ở §7.)*

Biểu đồ trực quan: [Chart 1 (`K0b` & `H_asym`)](../reports/charts_pilot/chart1_k0b_bank_encoder_and_asymmetry.html) | [Chart 2 (Cơ chế `H_mech` & Margins)](../reports/charts_pilot/chart2_mechanistic_isolation_and_margins.html) | [Chart 3 (`K1/K2/K3`)](../reports/charts_pilot/chart3_k1_k2_k3_killswitches.html).

---

## 2. Provenance, Kiểm chứng Toàn vẹn, `ESC-2` Erratum & Billing Hygiene

- **Quy mô thực nghiệm:** `21` seed-runs (`21` `.tar.gz`), `42` thư mục giao thức (`RUN_SUMMARY.json`, `UID_PREDICTIONS_dev.json`, `STAGE_LORA_STATES.pt`, `BANKS.pt`, `DEV_CAL_FEATS.npz` đầy đủ, `0` file rỗng), `18` `H1_H2_RESULTS.json`, `9` `CROSS_PROTOCOL_H2_ORACLE.json`.
- **Ràng buộc dữ liệu & parity:**
  - `42/42`: `allow_test: false`, `split: "dev"`, GPU `Tesla T4`, `0` `NaN`/`Inf`, `pgm_all_eq_one = 42/42`.
  - Tái tính từ `UID_PREDICTIONS_dev.json` khớp `RUN_SUMMARY.json`: `max_uid_vs_summary_f1_diff = 1.11e-16`; `max_uid_vs_summary_zs_diff = 3.89e-07` (do `mnarm.eval` làm tròn từng recall lớp tới 6 chữ số thập phân trước khi lấy trung bình).
  - **Round 1 Parity (`ESC-4`):** **`PASS`**. So với Vòng 1 (`S1` seeds `11–13`, `S2` seed `11`, 3 cặp `{θ₀@b0, OPCM@exp, PGM@exp}`): `max_abs_diff = 0.005066 <= 0.01` (`crisismmd_siglip/s11/P4/pgm_full@expert_bank/macro_f1_7cls`; xem chi tiết trong `pilot_master_stats.json:round1_parity`).
  - **`S3` (`crisismmd_unseen_event_clip`):** `shared_events = []`, `train = 13,742` (`5` sự kiện), `dev_raw = 2,103` (`mexico_earthquake`, `srilanka_floods`), `dropped_overlap_count = 16`, `dev_clean = 2,087`.
  - **`S4`/`S5` (`ESC-2` ScienceQA-MM8 Erratum — [RESEARCH_SPEC_PILOT.md §6–§7](../RESEARCH_SPEC_PILOT.md), *chờ người dùng phê duyệt tại User-Accept Gate*):** Split rời rạc 100% skill/image không khả thi (lớp `7` chỉ có 1 skill có ảnh; bỏ ảnh trùng trong `dev` chỉ còn `3/114` mẫu lớp `3`). Đã chạy split chính thức của `mnarm-pgm` (`allow_test: false`, `test = None`, `n_train_fit_cal = 6,023`, `dev = 2,028`, `shared_image_uids_dev = 589`) và báo cáo thêm lát cắt **unseen-image (`1,439` mẫu, `1,415` cụm)**. *Lưu ý thận trọng (`R03 M3`):* Trên `S4` `P4`, `θ₀@b0_bank` Paired Macro-F1 là `98.91%` trên `full dev` so với `92.76%` trên `unseen_img` (chênh `6.15 pp`). **Chênh lệch này gộp lẫn hiệu ứng ảnh trùng lặp với thay đổi tỷ lệ lớp, độ khó mẫu và bất ổn ở lớp ít mẫu — nên không thể cô lập hay định lượng mức phồng do rò rỉ dữ liệu.**
- **Toàn vẹn mã gốc & Chi phí Colab ([colab_billing_receipt.txt](../artifacts_pilot/colab_billing_receipt.txt), `2026-12-27T18:56:49Z`):**
  - `mnarm-pgm/`: **`125/125 OK`**, `0 __pycache__`. Round 1 `artifacts/SHA256SUMS.txt`: `238/238 OK` trước khi nối thêm dòng Round 2 vào `EXPERIMENTS.md`.
  - *(Ghi chú vận hành:* 2 worker đầu `pilot-clip-cmmd` và `pilot-siglip-ev` ghi nhận mã thoát `rc=2` ở cuối script do chỉnh `run_pilot_worker.sh` giữa chừng **sau khi** đã tải đủ `6/6` seed mỗi máy và chạy `trap cleanup EXIT`; `pilot-sqa` hoàn tất `Result=success, rc=0`.)
  - **Billing thực tế:** Cả `3/3` tài khoản đều **`Active assignments: 0`, `0.00/hr`**.

| Tài khoản Colab | Số dư đầu (Vòng 1) | Số dư cuối (`18:56Z`) | CU tiêu thụ | Active / Rate |
| :--- | ---: | ---: | ---: | :---: |
| `<colab-account-1>` (`S1`) | `358.40` | `354.97` | `3.43` | `0` / `0.00/hr` |
| `<colab-account-2>` (`S2, S3`) | `189.89` | `186.20` | `3.69` | `0` / `0.00/hr` |
| `<colab-account-3>` (`S4, S5` + `ESC-2` thử) | `182.78` | `178.13` | `4.65` | `0` / `0.00/hr` |
| **Tổng cộng Vòng 2** | `731.07` | `719.30` | **`11.77 CU`** | **`0` / `0.00/hr`** |

---

## 3. `H_bank` (`K0b`) — Ma trận Đầy đủ `2×3` Bank × Encoder (`zero_mnar`)

*(Ghi chú: bootstrap CRN `100,000` lượt theo cụm `group_id` trong `float64` coi training seeds là cố định; xem exact sign & Wilcoxon test trên seeds để kiểm định giữa seeds.)*

### 3.1 `S1_all` (CrisisMMD CLIP-B/16, `6` seeds `11–16`, `2,231` cụm)

| Protocol | Encoder | `b0_bank` F1 (8/7-cls) | `expert_bank` F1 (8/7-cls) | `b0_bank` ZS-Uni | `expert_bank` ZS-Uni | `b0_bank` bECE | `expert_bank` bECE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P4` | `theta0` | `39.28±0.49` / `44.64` | `37.69±1.00` / `42.68` | `30.18±0.23` | `29.10±0.54` | `24.85` | `33.06` |
| `P4` | `opcm` | `38.91±0.65` / `44.18` | `37.70±1.28` / `42.61` | `28.91±0.76` | `27.38±1.11` | `24.22` | `31.72` |
| `P4` | `pgm_full` | `39.01±0.79` / `44.29` | `37.72±1.12` / `42.71` | `27.91±0.87` | `26.39±0.89` | `23.45` | `30.79` |
| `P3` | `theta0` | `37.89±0.53` / `41.88` | `37.34±0.83` / `41.49` | `32.53±0.89` | `31.48±1.19` | `24.72` | `29.24` |
| `P3` | `opcm` | `37.95±0.51` / `41.66` | `37.42±0.53` / `40.95` | `33.90±0.91` | `33.53±1.08` | `26.23` | `30.36` |
| `P3` | `pgm_full` | `38.23±0.77` / `41.94` | `36.62±1.00` / `41.20` | `33.83±0.65` | `33.51±0.97` | `25.19` | `30.92` |
| **`P3/P4`** | **`theta0`** | **`38.58±0.34`** / `43.26` | `37.51±0.31` / `42.08` | `31.35±0.49` | `30.29±0.53` | `24.78` | `31.15` |
| **`P3/P4`** | **`opcm`** | `38.43±0.52` / `42.92` | `37.56±0.52` / `41.78` | `31.41±0.66` | `30.46±0.67` | `25.22` | `31.04` |
| **`P3/P4`** | **`pgm_full`** | **`38.62±0.56`** / `43.11` | `37.17±0.60` / `41.96` | `30.87±0.47` | `29.95±0.58` | `24.32` | `30.86` |

### 3.2 Phân rã Bank Effect (`expert_bank − b0_bank`) & Encoder×Bank DiD trên `S1_all`

- **Hiệu ứng chính của bank (thay `b0_bank` bằng `expert_bank` làm thay đổi F1/ZS như sau):**
  - `P3/P4 mean` (`6/6` seeds **đồng nhất âm**, exact `sign p = 0.03125`, exact `Wilcoxon p = 0.03125`):
    - `theta0`: **`−1.070 pp`** (`CI95 [−1.72, −0.43]`, `p = 0.00104`; 7-cls `−1.18 pp`, `p = 0.00078`; `ZS −1.063 pp`).
    - `opcm`: **`−0.871 pp`** (`CI95 [−1.42, −0.35]`, `p = 0.00160`; 7-cls `−1.14 pp`, `p = 6e-5`; `ZS −0.951 pp`).
    - `pgm_full`: **`−1.452 pp`** (`CI95 [−2.53, −0.57]`, `p = 0.00018`; 7-cls `−1.16 pp`, `p = 8e-5`; `ZS −0.920 pp`).
  - **Tách riêng `P4`:** `theta0 −1.592 pp` (`7-cls −1.97 pp`, `p = 2e-5`), `opcm −1.215 pp` (`7-cls −1.57 pp`), `pgm_full −1.296 pp` (`7-cls −1.58 pp`).
  - **Tách riêng `P3`:** `theta0 −0.549 pp` (`CI95 [−1.51, +0.39]`), `opcm −0.527 pp` (`CI95 [−1.22, +0.16]`), `pgm_full −1.609 pp` (`CI95 [−3.62, −0.08]`, chịu ảnh hưởng mạnh bởi lớp 7 hiếm vì 7-cls chỉ còn `−0.73 pp`, `CI95 [−1.54, +0.08]`).
- **Tương tác `DiD = (m@expert − θ₀@expert) − (m@b0 − θ₀@b0)`:**
  - `P3/P4 mean`: **không đáng kể** trên cả F1 (`opcm +0.199 pp`, `p = 0.559`; `pgm −0.382 pp`, `p = 0.424`) lẫn `ZS-Uni` (`+0.112/+0.143 pp`).
  - Riêng **`P3` `ZS-Uni`** (`R03 M2`): `DiD` dương **mức danh nghĩa / thăm dò** (`opcm +0.6773 pp`, `CI95 [+0.05, +1.32]`, nominal `p = 0.0358`, **`p_holm_family = 0.3940`**; `pgm_full +0.7271 pp`, `CI95 [+0.07, +1.40]`, nominal `p = 0.0312`, **`p_holm_family = 0.3749`**) — **không còn ý nghĩa thống kê sau hiệu chỉnh đa kiểm định Holm trong họ `H_bank_DiD`**; lưu ý hiệu chỉnh Holm toàn cục (`×16`) chỉ áp dụng cho `H_asym`.
- **Tóm tắt cross-suite (`P3/P4 mean`, `expert_bank − b0_bank` của `θ₀` & `pgm_full − opcm` trên `expert_bank`):**
  - `S2` (SigLIP): `θ₀ −0.142 pp` (`CI [−0.76, +0.46]`) | `pgm−opcm` F1 `−0.042 pp`, ZS `−0.322 pp`.
  - `S3` (Unseen Events CLIP): `θ₀ −0.384 pp` (`CI [−1.03, +0.23]`) | `pgm−opcm` F1 `−0.001 pp`, ZS `+0.137 pp`.
  - `S4_full` / `S4_unseen_img` (SQA CLIP): `θ₀ −0.041 pp` (`CI [−0.16, +0.08]`) / `+0.660 pp` (`CI [−0.08, +1.43]`) | `pgm−opcm` F1 `−0.033 / −0.148 pp`, ZS `−0.342 / −0.243 pp`.
  - `S5_full` / `S5_unseen_img` (SQA SigLIP): `θ₀ −0.268 pp` (`CI [−0.45, −0.10]`) / `+0.373 pp` (`CI [−0.40, +1.89]`) | `pgm−opcm` F1 `+0.036 / +0.033 pp`, ZS `−0.122 / −0.113 pp`.

---

## 4. `H_asym` — Tương tác Bất đối xứng Giao thức `I = Δ_P3 − Δ_P4` (`expert_bank`, `zero_mnar`)

| Suite / Slice | Merger | `Δ_P4` (pp) | `Δ_P3` (pp) | `I = Δ_P3 − Δ_P4` (pp) | Seeds `+` | Exact sign / Wilc `p` | 100k Clustered `CI95` | `p_boot` | `p_holm_glob` (`×16`) |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: |
| `S1_orig` (`11–13`) | `opcm` | `−2.14` | `+2.27` | **`+4.40`** | `3/3` | `0.25000` / `0.25000` | `[+3.04, +5.77]` | `2e-5` | *(secondary)* |
| `S1_orig` (`11–13`) | `pgm_full` | `−3.05` | `+2.09` | **`+5.14`** | `3/3` | `0.25000` / `0.25000` | `[+3.71, +6.58]` | `2e-5` | *(secondary)* |
| `S1_heldout` (`14–16`) | `opcm` | `−1.30` | `+1.84` | **`+3.15`** | `3/3` | `0.25000` / `0.25000` | `[+1.84, +4.43]` | `2e-5` | `0.00032` |
| `S1_heldout` (`14–16`) | `pgm_full` | `−2.38` | `+1.97` | **`+4.35`** | `3/3` | `0.25000` / `0.25000` | `[+3.01, +5.68]` | `2e-5` | `0.00032` |
| **`S1_all` (`11–16`)** | **`opcm`** | **`−1.72`** | **`+2.06`** | **`+3.77`** | **`6/6`** | **`0.03125` / `0.03125`** | **`[+2.56, +4.98]`** | **`2e-5`** | **`0.00032`** |
| **`S1_all` (`11–16`)** | **`pgm_full`** | **`−2.71`** | **`+2.03`** | **`+4.75`** | **`6/6`** | **`0.03125` / `0.03125`** | **`[+3.48, +6.01]`** | **`2e-5`** | **`0.00032`** |
| `S2` SigLIP (`11–13`) | `opcm` | `+0.90` | `+1.31` | `+0.41` | `3/3` | `0.25000` / `0.25000` | `[−0.57, +1.42]` | `0.4126` | `1.00000` |
| `S2` SigLIP (`11–13`) | `pgm_full` | `+0.05` | `+1.51` | `+1.45` | `3/3` | `0.25000` / `0.25000` | `[+0.41, +2.51]` | `0.00626` | `0.03756` |
| `S3` Unseen-Ev (`11–13`) | `opcm` | `−1.33` | `+0.86` | **`+2.19`** | `3/3` | `0.25000` / `0.25000` | `[+1.06, +3.35]` | `0.00018` | `0.00144` |
| `S3` Unseen-Ev (`11–13`) | `pgm_full` | `−1.10` | `+0.90` | **`+2.00`** | `3/3` | `0.25000` / `0.25000` | `[+0.81, +3.20]` | `0.00110` | `0.00770` |
| `S4_full` SQA CLIP (`11–16`) | `opcm` | `+0.22` | `−0.03` | `−0.24` | `3/6` | `1.00000` / `1.00000` | `[−1.02, +0.57]` | `0.5428` | `1.00000` |
| `S4_full` SQA CLIP (`11–16`) | `pgm_full` | `−0.07` | `−0.43` | `−0.36` | `2/6` | `0.68750` / `0.56250` | `[−1.22, +0.56]` | `0.4204` | `1.00000` |
| `S4_unseen_img` | `opcm` | `+0.25` | `−0.06` | `−0.31` | `3/6` | `1.00000` / `0.56250` | `[−1.19, +0.53]` | `0.4428` | `1.00000` |
| `S4_unseen_img` | `pgm_full` | `+0.26` | `−0.55` | `−0.81` | `0/6` | `0.03125` / `0.03125` | `[−1.78, +0.05]` | `0.06344` | `0.31720` |
| **`S5_full` SQA SigLIP (`11–13`)** | **`opcm`** | **`+2.80`** | **`−1.25`** | **`−4.05`** | **`0/3`** | `0.25000` / `0.25000` | **`[−5.27, −2.95]`** | **`2e-5`** | **`0.00032`** |
| **`S5_full` SQA SigLIP (`11–13`)** | **`pgm_full`** | **`+2.44`** | **`−1.13`** | **`−3.57`** | **`0/3`** | `0.25000` / `0.25000` | **`[−4.77, −2.50]`** | **`2e-5`** | **`0.00032`** |
| `S5_unseen_img` | `opcm` | `+1.82` | `−1.56` | **`−3.38`** | `0/3` | `0.25000` / `0.25000` | `[−4.99, −2.60]` | `2e-5` | `0.00032` |
| `S5_unseen_img` | `pgm_full` | `+1.48` | `−1.44` | **`−2.92`** | `0/3` | `0.25000` / `0.25000` | `[−4.34, −2.19]` | `2e-5` | `0.00032` |

- **Trên `b0_bank` (`S1_all`, `zero_mnar`):** hiệu ứng vẫn dương và đồng nhất `6/6` seeds nhưng nhỏ hơn: `opcm I = +2.64 pp` (`Δ_P4 −1.27, Δ_P3 +1.38`, `sign p = 0.03125`, `CI95 [+1.50, +3.79]`); `pgm_full I = +3.58 pp` (`Δ_P4 −2.27, Δ_P3 +1.31`, `CI95 [+2.39, +4.76]`).
- **Hàm ý khoa học:** Sự đảo dấu hoàn toàn từ `+3.77 pp` (`S1` CrisisMMD CLIP) sang **`−4.05 pp` (`S5` ScienceQA SigLIP, `S5_unseen_img −3.38 pp`)** bác bỏ mọi tuyên bố đơn giản rằng "image zero-support luôn dễ transfer hơn text zero-support". (Trên `S1_all` từng seed `11–16`: `I(opcm) = [+5.30, +3.14, +4.77, +3.97, +1.37, +4.10] pp`; `S5_full` từng seed `11–13`: `[−3.55, −3.81, −4.79] pp`.)

---

## 5. `H_mech` — Cô lập Cơ chế, Margins & Calibration Metrics

### 5.1 Bảng Phân rã 10 Cấu hình (`I = Δ_P3 − Δ_P4`, `pp`, `opcm` trừ `θ₀` cùng bank/regime)

| Cấu hình can thiệp | `S1_all` (`ΔP4 / ΔP3 / I`) | `S2` SigLIP | `S3` Unseen-Ev | `S4_full` SQA CLIP | `S5_full` SQA SigLIP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `zero_mnar@expert_bank` (chuẩn) | `−1.72 / +2.06 / +3.77` | `+0.90 / +1.31 / +0.41` | `−1.33 / +0.86 / +2.19` | `+0.22 / −0.03 / −0.24` | `+2.80 / −1.25 / −4.05` |
| `zero_mnar@b0_bank` | `−1.27 / +1.38 / +2.64` | `+1.34 / +0.24 / −1.10` | `+0.05 / −0.37 / −0.42` | `+0.54 / −0.12 / −0.66` | `+2.10 / −1.16 / −3.26` |
| `zero_mnar_sym_reanchor@expert` | `−1.87 / +2.06 / +3.92` | `+0.95 / +1.31 / +0.36` | `−1.56 / +0.86 / +2.42` | `+0.19 / −0.03 / −0.22` | `+2.93 / −1.25 / −4.18` |
| **`zero_mnar_no_reanchor@expert` (`Q=I`)** | **`−1.20 / −1.67 / −0.47`** | `+0.71 / +0.41 / −0.29` | **`+0.02 / −3.35 / −3.36`** | `−2.23 / −1.85 / +0.38` | **`−1.74 / −0.96 / +0.78`** |
| `ncm@expert_bank` | `−1.03 / +0.09 / +1.11` | `0.00 / 0.00 / 0.00`* | `−1.89 / +0.07 / +1.96` | `+1.79 / 0.00 / −1.79` | `+0.31 / 0.00 / −0.31` |
| **`raw@expert_bank` (frozen prompts)** | **`+6.15 / +2.50 / −3.65`** | `+1.69 / +1.70 / +0.02` | `+7.57 / +5.83 / −1.74` | `−0.74 / −1.25 / −0.50` | `−0.31 / −1.88 / −1.57` |
| `opcm_vis_only@expert_bank` | `0.00 / +2.06 / +2.06` | `0.00 / +1.31 / +1.31` | `0.00 / +0.86 / +0.86` | `0.00 / −0.03 / −0.03` | `0.00 / −1.25 / −1.25` |
| `opcm_txt_only@expert_bank` | `−1.72 / 0.00 / +1.72` | `+0.90 / 0.00 / −0.90` | `−1.33 / 0.00 / +1.33` | `+0.22 / 0.00 / −0.22` | `+2.80 / 0.00 / −2.80` |
| `opcm_eq_relnorm@expert_bank` | `−1.72 / +2.06 / +3.77` | `+0.90 / +1.31 / +0.41` | `−1.33 / +0.86 / +2.19` | `+0.22 / −0.03 / −0.24` | `+2.80 / −1.25 / −4.05` |
| `opcm_unsupp_drift_matched@expert` | `−1.45 / +2.06 / +3.51` | `+0.81 / +1.31 / +0.49` | `−0.79 / +0.86 / +1.65` | `+0.28 / −0.03 / −0.31` | `+2.20 / −1.25 / −3.45` |

*\*`NCM` trên `S2` (SigLIP) sụp xuống sàn (`ZS = 0.00%`, Paired F1 `3.31%–3.79%`) ở cả `θ₀` lẫn `OPCM`, nên `Δ = 0.00 pp` là do bão hòa sàn, không phải bất biến.*

**Ba phát hiện cơ chế then chốt:**
1. **Độ nhạy mạnh với phép quay Procrustes Re-Anchoring `Q` (`R03 M1`).** Bỏ `Q` (`Q = I`) làm thay đổi mạnh biên độ và **đảo chiều** `I` trên cả 3 suite có tín hiệu: `S1` `+3.774 → −0.471 pp` (`Δ_P3` lật từ `+2.06 → −1.67 pp`, mất `3.73 pp`), **`S3` `+2.194 → −3.363 pp` (`Δ_P3` `+0.86 → −3.35 pp` — độ lớn tuyệt đối *tăng*)**, và `S5` `−4.051 → +0.776 pp` (`Δ_P4` lật từ `+2.80 → −1.74 pp`, mất `4.54 pp`). Trong khi đó `sym_reanchor` (bỏ prompt anchor khỏi `re_t`) hầu như không đổi (`S1 +3.77 → +3.92 pp`, `S5 −4.05 → −4.18 pp`), chứng minh không phải do prompt anchors trong `re_t`. *(Lưu ý: phép loại bỏ `Q = I` mới chứng minh độ nhạy với `Q`, chưa chứng minh cơ chế căn chỉnh duy nhất — cần đối chứng âm trực giao ngẫu nhiên ở §7.)*
2. **Độ lớn cập nhật trọng số (`eq_relnorm` kiểm thử yếu) & calibration drift.** `opcm_eq_relnorm` cho **`0.00 pp`** thay đổi `ZS-Uni` trên cả 5 suite vì **tower thiếu hỗ trợ luôn có `rel_delta_fro` nhỏ hơn trong `42/42` giao thức** (`S1 P4: relT 0.0192 < relV 0.0340`; `P3: relV 0.0151 < relT 0.0409`), nên `eq_relnorm` chỉ co tower *đã quan sát* (làm Paired F1 giảm `−0.38/−0.54 pp` trên `S1_all`) — do đó đây chỉ là **kiểm thử yếu đối với giả thuyết độ lớn cập nhật (`R03`)**. `opcm_unsupp_drift_matched` (`S1 P4 s = 0.6747`, `d_cal = 0.04392 vs 0.02371`) chỉ gỡ được `+0.27 pp` trên `P4` (`−1.72 → −1.45 pp`, `I = +3.51 pp`).
3. **Đầu `raw` (frozen prompts) không hề sụp trên `S1`/`S3`:** `OPCM` tăng mạnh cả `P4` (`+6.15 pp` `S1`, `+7.57 pp` `S3`) lẫn `P3` (`+2.50 pp` `S1`, `+5.83 pp` `S3`), đảo `I` về `−3.65 pp` / `−1.74 pp`. Tuy nhiên trên `raw`, Paired F1 chỉ đạt `19.98–20.11%` (thấp hơn `CSS-CT` ~`17.5 pp`).

### 5.2 Margins, Observed-Class Intrusion (`S1_all`) & Calibration Metrics (`F19`)

| Protocol / Encoder | `zs_mean_margin` | `obs_vs_unsupp_logit_gap` | `u→s \| err` | `u→s` (all `U`) | `s→u` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `P4 text` `theta0` | `−1.272` | `−1.064` | `74.1%` | `50.3%` | `17.4%` |
| `P4 text` `opcm` (`= txt_only`) | `−1.480` | `−0.925` | `74.9%` | `53.5%` | `17.7%` |
| `P4 text` `pgm_full` | `−1.480` | `−0.863` | `75.2%` | `54.7%` | `15.7%` |
| `P4 text` `drift_matched` | `−1.441` | `−0.926` | `75.2%` | `53.2%` | `17.9%` |
| `P3 image` `theta0` | `−1.180` | `−0.937` | `68.4%` | `45.9%` | `16.2%` |
| `P3 image` `opcm` (`= vis_only`) | `−1.032` | `−1.053` | `64.5%` | `42.0%` | `16.7%` |
| `P3 image` `pgm_full` | `−1.012` | `−1.066` | `64.1%` | `41.7%` | `16.8%` |

- **`cal_metrics` (`F19`):** Trên toàn bộ 5 suite, `cal_zm_zs = n/a` do **định nghĩa giao thức MNAR** (`cal` không chứa mẫu thuộc lớp zero-support ở tower bị thiếu). Chỉ số `cal_zm_paired_F1` (lưu ý hệ số `0.5 * (zt + zi)` trong `pilot_metrics.py:compute_cal_masked_metrics`) ghi nhận: `S1_all P4` `t0 25.29% / opcm 26.02% / pgm 25.55%`, `P3` `27.93% / 28.19% / 26.83%`; `S2 P4` `24.96% / 24.25% / 24.45%`, `P3` `25.52% / 24.90% / 24.21%`; `S3 P4` `25.36% / 25.83% / 25.55%`, `P3` `31.61% / 30.24% / 30.13%`; `S4` `49.22–49.72%`; `S5` `49.38–49.73%`.

---

## 6. Kết quả Chính xác 3 Cổng dừng Tiền đăng ký (`K1`, `K2`, `K3`)

### 6.1 `K1` — Shared-Stage Residual H1 Replication (P4 stages 3 & 4, không double-count P3)

| Suite (Vai trò) | Seed 11 `st3 / st4` (`p3 / p4`) → `g_s` (`p_s`) | Seed 12 `st3 / st4` (`p3 / p4`) → `g_s` (`p_s`) | Seed 13 `st3 / st4` (`p3 / p4`) → `g_s` (`p_s`) | `g_s` mean | Fisher `p` | `max \|P3−P4\|` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S2` CrisisMMD SigLIP (PRIMARY)** | `+0.4115/+0.2198` (`0.0352/0.0850`) → `+0.3157` (`0.0703`) | `+0.4531/−0.0251` (`0.0179/0.5487`) → `+0.2140` (`0.0359`) | `+0.4349/+0.3675` (`0.0272/0.0200`) → `+0.4012` (`0.0401`) | `+0.3103` | **`0.00531`** | `3.22e-4` | **`PASS`** |
| `S5` ScienceQA SigLIP (secondary) | `−0.5157/−0.0126` (`0.9953/0.5425`) → `−0.2642` (`1.0000`) | `−0.4238/+0.0093` (`0.9960/0.4781`) → `−0.2073` (`0.9562`) | `−0.4858/−0.0114` (`0.9840/0.5365`) → `−0.2486` (`1.0000`) | `−0.2400` | `0.999985` | `2.32e-3` | **`FAIL`** |
| `S1` CrisisMMD CLIP (secondary) | `−0.5029/+0.1151` (`0.9680/0.0812`) → `−0.1939` (`0.1624`) | `−0.3679/+0.1353` (`0.9483/0.0703`) → `−0.1163` (`0.1406`) | `−0.4848/+0.0107` (`0.9615/0.4533`) → `−0.2371` (`0.9065`) | `−0.1824` | `0.256614` | `3.87e-4` | **`FAIL`** |

*(Lưu ý: cả 3 seeds dùng chung tập đánh giá nên hạn chế giả định độc lập nghiêm ngặt của Fisher `p`. Secondary `opcm_merged_dev_both_obs_residual` trên `S2`: `P3` `+0.5628 / +0.6082 / +0.5849` `p = 0.0833`; `P4` `+0.3450 / +0.2244 / +0.3894` `p = 0.0833 / 0.1667 / 0.0417`. Trên `S5`: `P4` âm ở `3/3` seeds `−0.5099 / −0.3841 / −0.6465`.)*

### 6.2 `K2` — Cross-Protocol Zero-Support Dev Oracle (`6` cặp = `3` seeds × `2` hướng)

*(Phân loại control theo `R03 M4`: **3 control tiền đăng ký** là `identity_copy`, `mean_fill`, và `cal_sign_fill` [chọn dấu bằng `cal`]; `negative_sum` là **baseline tham chiếu vô điều kiện thứ 4**. Lưu ý 6 cặp được bắt cặp trong 3 training seeds.)*

| Suite (Vai trò) | `Procrustes` | `identity_copy` (wins) | `mean_fill` (wins) | `cal_sign_fill` (wins) | `negative_sum`\* (wins) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S2` CrisisMMD SigLIP (PRIMARY)** | `+0.3841` | **`+0.6797` (`0/6`)** | `+0.4124` (`1/6`) | `+0.4124` (`1/6`) | `−0.4124` (`6/6`) | **`FAIL`** |
| `S5` ScienceQA SigLIP (secondary) | `+0.0519` | **`+0.0751` (`2/6`)** | `+0.0471` (`3/6`) | `−0.0411` (`5/6`) | `−0.0471` (`4/6`) | **`FAIL`** |
| `S1` CrisisMMD CLIP (secondary) | `+0.0792` | `−0.0149` (`4/6`) | `−0.1072` (`5/6`) | `−0.1072` (`5/6`) | **`+0.1072` (`2/6`)** | **`FAIL`** |

*\*`S1` thắng cả 3 control tiền đăng ký (`+0.0792 > −0.0149, −0.1072, −0.1072`) và chỉ thua baseline tham chiếu vô điều kiện `negative_sum` (`+0.1072`). Primary `S2` thua cả 3 control tiền đăng ký nên phán quyết dừng `K2` không đổi.*

- **Tách theo hướng (`R03 m2`):**
  - `S2` (primary): `P3 txt→vis` pred `+0.4502` (`id +0.6797 w=0/3, mean +0.4876 w=0/3, cal_sign +0.4876 w=0/3, neg_sum −0.4876 w=3/3`); `P4 vis→txt` pred `+0.3180` (`id +0.6797 w=0/3, mean +0.3371 w=1/3, cal_sign +0.3371 w=1/3, neg_sum −0.3371 w=3/3`).
  - `S5` (secondary): `P3 txt→vis` pred `+0.0840` (`id +0.0751 w=1/3, mean +0.0883 w=1/3, cal_sign −0.0883 w=3/3, neg_sum −0.0883 w=3/3`); `P4 vis→txt` pred `+0.0197` (`id +0.0751 w=1/3, mean +0.0060 w=2/3, cal_sign +0.0060 w=2/3, neg_sum −0.0060 w=1/3`).
  - `S1` (secondary): `P3 txt→vis` pred `+0.0872` (`id −0.0149 w=2/3, mean −0.2617 w=3/3, cal_sign −0.2617 w=3/3, neg_sum +0.2617 w=0/3`); `P4 vis→txt` pred `+0.0712` (`id −0.0149 w=2/3, mean +0.0474 w=2/3, cal_sign +0.0474 w=2/3, neg_sum −0.0474 w=2/3`).

### 6.3 `K3` — Dual-Baseline Diagnostic Intervention Gate (`≥ +2.0 pp` & `CI95 low > 0` cả `P3` lẫn `P4`)

*(Tu chỉnh đối chuẩn đã ghi nhận tại [RESEARCH_SPEC_PILOT.md §7](../RESEARCH_SPEC_PILOT.md) — **chờ phê duyệt tại User-Accept Gate**: `opcm@b0_bank` được đánh giá đúng đối chuẩn chéo `opcm@expert_bank` và `theta0@b0_bank`; phép tự so sánh nguyên văn cũng tất yếu trượt, và cả `25/25` ô đều trượt ngay ngưỡng point-estimate `≥ +2.0 pp`.)*

- **`S1_all` (6 seeds):**
  - `opcm_vis_only@expert`: `P4` vs `OPCM +1.72 pp [+0.80,+2.62]`, vs `θ₀ +0.00 pp` | `P3` vs `OPCM +0.00 pp`, vs `θ₀ +2.06 pp [+1.23,+2.89]` → **`FAIL`**.
  - `opcm_txt_only@expert`: `P4` vs `OPCM +0.00 pp`, vs `θ₀ −1.72 pp` | `P3` vs `OPCM −2.06 pp`, vs `θ₀ +0.00 pp` → **`FAIL`**.
  - `opcm_eq_relnorm@expert`: `P4` vs `OPCM +0.00 pp`, vs `θ₀ −1.72 pp` | `P3` vs `OPCM +0.00 pp`, vs `θ₀ +2.06 pp` (F1 `−0.38/−0.54 pp`) → **`FAIL`**.
  - `opcm_unsupp_drift_matched@expert`: `P4` vs `OPCM +0.27 pp [−0.09,+0.60]`, vs `θ₀ −1.45 pp` | `P3` vs `OPCM +0.00 pp`, vs `θ₀ +2.06 pp` → **`FAIL`**.
  - `opcm@b0_bank`: `P4` vs `OPCM@exp +1.53 pp [+0.66,+2.40]`, vs `θ₀@b0 −1.27 pp [−2.16,−0.36]` | `P3` vs `OPCM@exp +0.37 pp [−0.27,+1.00]`, vs `θ₀@b0 +1.38 pp [+0.57,+2.20]` → **`FAIL`**.
- **`S2`, `S3`, `S4_full`, `S5_full`:** **Tất cả `20/20` cặp `(suite × intervention)` đều `FAIL`** (ví dụ `opcm@b0_bank` trên `S5_full`: `P4 +4.65 / +2.10 pp`, nhưng `P3 +0.21 / −1.16 pp`).

---

## 7. Đe dọa Giá trị (`Threats to Validity`) & Lộ trình Rank A\* 2027

### Giới hạn hiện tại
1. **Số seed:** `S2`, `S3`, `S5` mới có `3` seeds (`min exact two-sided sign test p = 0.25`); chỉ `S1_all` và `S4_full` có `6` seeds (`min p = 0.03125`).
2. **Đặc thù dataset:** ScienceQA-MM8 tiệm cận trần (`98–99%` F1) và có `589/2,028` ảnh trùng giữa `train`/`dev` (đã tách bằng `S4/S5_unseen_img`). CrisisMMD lớp `7` chỉ có `4` mẫu `dev` (đã kiểm chứng chéo bằng 7-class Macro-F1).
3. **Tập `test` được bảo toàn:** Toàn bộ kết quả Vòng 1 & Vòng 2 đều `allow_test: false` (`dev` only) — chỉ mở `test` một lần duy nhất ở bản nộp cuối.
4. **Cấu trúc bootstrap:** CRN clustered bootstrap giữ cố định `3–6` training seeds; không suy diễn tổng quát ra phân phối seed mới ngoài `exact sign/Wilcoxon` và kiểm chứng replication (`S1_heldout`).

### Đề xuất Khung bài Rank A\* 2027 (Khuyến nghị mặc định)
- **Định vị bài báo:** **Benchmark & Mechanistic Diagnostic Paper** (ECCV/CVPR/ICCV/NeurIPS D&B track), tiêu đề dự kiến:
  > *"When Adaptation Fails Without Moving the Encoder: Bank Mismatch and Re-Anchoring Selectivity under MNAR Zero-Support Multimodal Continual Learning"*
- **Ba đóng góp thực chứng vững chắc sẵn có (`21` seed-runs + `12` cells Vòng 1):**
  1. Phát hiện `mnarm-pgm` sụp về `α = 1.0` ở `42/42` lần chạy (cộng thêm `12/12` P1–P4 Vòng 1) và chỉ ra vì sao tìm kiếm `α` thất bại cấu trúc ngay tại `λ = 0`.
  2. Tách nhân quả **Bank Mismatch (`K0b`)**: thay `b0_bank` bằng `expert_bank` gây sụt `−1.07 pp` F1 (`6/6` seeds, `p = 0.03125`) và tăng `bECE` `+6.37 pp`, đảo chiều kết luận đánh giá các thuật toán merge.
  3. Bác bỏ quy luật bất đối xứng phổ quát và ghi nhận **độ nhạy mạnh với Procrustes Re-Anchoring `Q`** (`S1 +3.774 → −0.471 pp`, **`S3 +2.194 → −3.363 pp`**, `S5 −4.051 → +0.776 pp` khi đặt `Q = I`), đồng thời đóng cổng `K1/K2/K3` minh bạch bằng dữ liệu.
- **Lộ trình gọn Vòng 3 (tùy chọn — chỉ mở nếu bạn phê duyệt spec mới):**
  1. **Bước đòn bẩy cao nhất, `0 CU` GPU (`R03` khuyến nghị số 1):** Tiền đăng ký và chạy **1 thí nghiệm đối chứng âm offline cho `Q`** ngay trên `DEV_CAL_FEATS.npz` + `BANKS.pt` đã lưu — so sánh `fitted Q`, `identity I`, và **các phép quay trực giao ngẫu nhiên cùng biên độ dịch chuyển (displacement-matched)** khi giữ cố định encoder/bank/prompts/calibration — nhằm tách hiệu ứng căn chỉnh thực sự khỏi nhiễu tọa độ tổng quát mà không cần train lại.
  2. Chạy thêm **1 dataset thứ hai *không tiệm cận trần* và *có unseen-domain thật*** (ví dụ dataset y khoa / cảm biến / remote sensing không bị gated như DisasterM3), và nâng `S2`/`S3`/`S5` từ `3 → 6` seeds nếu cần `exact sign p = 0.03125` trên SigLIP & Unseen Events.
  3. Giữ cứng `test` niêm phong (`allow_test: false`) cho tới khi chốt tuyên bố, quy tắc quyết định và kế hoạch đánh giá cuối cùng.
