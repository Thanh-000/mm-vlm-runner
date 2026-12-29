# Tổng hợp Kết quả Nghiên cứu (Bản Ngắn Gọn + Dễ Hiểu + Bảng)

> Bản đầy đủ có **3 biểu đồ SVG nhúng sẵn**: [TONG_HOP_KET_QUA_DON_GIAN_2026-12-28.html](../reports/TONG_HOP_KET_QUA_DON_GIAN_2026-12-28.html).
> Số liệu đủ độ chính xác `float64`: [pilot_master_stats.json](../artifacts_pilot/diagnostics/pilot_master_stats.json) & [PGM_ABLATION.csv](../artifacts/pgm_ablation/PGM_ABLATION.csv). Tập `test` chưa chạm (`allow_test: false`), `0` VM Colab đang chạy (`11.77 CU` Vòng 2).

## 1. Giải thích kiểu học sinh 12 tuổi

Hãy tưởng tượng con AI là **2 người bạn học chung**: bạn **Mắt** (nhìn ảnh) và bạn **Miệng** (đọc chữ). Đề thi cố tình che bớt một số chủ đề ở Mắt (`P3`) hoặc Miệng (`P4`):

1. **Cái “phanh tự động” `mnarm-pgm` có chạy không? → KHÔNG.** Trên cả `12/12` bài Vòng 1 và `42/42` bài Vòng 2, nó luôn để ga tối đa (`α = 1.0`), tốn chậm gấp ~2,000× mà không hơn `OPCM` → **BỎ (`REJECT`)**.
2. **Sao tưởng học thêm lại làm AI kém đi? → TẠI ĐỔI SỔ GHI CHÚ.** Đổi từ sổ chuẩn (`b0_bank`) sang sổ chép vội lúc thiếu bài (`expert_bank`) làm tụt **`−1.07 pp` F1** (`6/6` lần) và làm AI tự tin sai nhiều hơn (`bECE`: `24.78% → 31.15%`). Giữ sổ chuẩn `b0_bank`, cả 3 cách ngang nhau (`38.43–38.62%`).
3. **Có phải Mắt luôn thắng Miệng? → KHÔNG.** Ở CrisisMMD CLIP (`S1`), Mắt thắng Miệng (`+3.77 pp`), nhưng ở ScienceQA SigLIP (`S5`) lại đảo ngược (`−4.05 pp`). Khi tháo “kính xoay góc nhìn” `Q` (`Q = I`), hướng thắng–thua lật dấu ở cả `S1`, `S3`, `S5` (riêng `S3` nhảy `+2.19 → −3.36 pp` — *độ lớn tăng*).
4. **Có nên chế tiếp chiêu chép bài Mắt ↔ Miệng không? → DỪNG.** Ở bài thi chính `K2` (`S2`), công thức `Procrustes` (`+0.384`) thua cả cách **copy y nguyên (`+0.680`, thắng `0/6`)**, và `25/25` cách chỉnh ở `K3` đều trượt mốc `+2.0 pp`.

## 2. Bảng 1 — Đổi sổ `b0_bank` sang `expert_bank` (`S1_all`, trung bình P3/P4, 6 seeds)

*(Quy ước dấu: `expert_bank − b0_bank`; số âm = thay `b0_bank` bằng `expert_bank` làm giảm điểm.)*

| Encoder | `b0_bank` F1 | `expert_bank` F1 | `exp − b0` | `bECE` (`b0 → exp`) | Exact sign `p` |
| :--- | ---: | ---: | ---: | :---: | ---: |
| `theta0` | `38.58%` | `37.51%` | **`-1.07 pp`** | `24.78% → 31.15%` | `0.03125` |
| `opcm` | `38.43%` | `37.56%` | **`-0.87 pp`** | `25.22% → 31.04%` | `0.03125` |
| `pgm_full` | `38.62%` | `37.17%` | **`-1.45 pp`** | `24.32% → 30.86%` | `0.03125` |

## 3. Bảng 2 — Mắt vs Miệng (`I = Δ_P3 − Δ_P4`, `OPCM − θ₀`, pp) & tháo `Q`

| Bộ dữ liệu | `Δ_P4` | `Δ_P3` | `I` (có `Q`) | 95% CI (100k) | Seeds `+` | Tháo `Q` (`Q=I`) | `raw` |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| S1 CrisisMMD CLIP (6 seeds) | `-1.72` | `+2.06` | **`+3.77`** | `[+2.56, +4.98]` | `6/6` | `-0.47` | `-3.65` |
| S2 CrisisMMD SigLIP (3 seeds) | `+0.90` | `+1.31` | **`+0.41`** | `[-0.57, +1.42]` | `3/3` | `-0.29` | `+0.02` |
| S3 Unseen-Event CLIP (3 seeds) | `-1.33` | `+0.86` | **`+2.19`** | `[+1.06, +3.35]` | `3/3` | `-3.36` | `-1.74` |
| S4 ScienceQA CLIP (6 seeds) | `+0.22` | `-0.03` | **`-0.24`** | `[-1.02, +0.57]` | `3/6` | `+0.38` | `-0.50` |
| S5 ScienceQA SigLIP (3 seeds) | `+2.80` | `-1.25` | **`-4.05`** | `[-5.27, -2.95]` | `0/3` | `+0.78` | `-1.57` |

## 4. Bảng 3 — 3 Cổng dừng (`K1`, `K2`, `K3`)

| Cổng | Kết quả chính | Kết luận |
| :--- | :--- | :--- |
| **`K1`** | `S2` SigLIP: PASS (`3/3`, `p=0.0053`) • `S5` SQA SigLIP: FAIL (`0/3`, `p=1.00`) • `S1` CLIP: FAIL (`0/3`, `p=0.257`) | Không phổ quát |
| **`K2`** | `S2` chính: Procrustes `+0.384` < `identity_copy` `+0.680` (`0/6`), `mean_fill`/`cal_sign_fill` `+0.412` (`1/6`) • `S5`: FAIL • `S1`: FAIL (thắng 3 control đầu, thua `neg_sum +0.107`) | **FAIL 3/3 → DỪNG** |
| **`K3`** | **`0/25`** cặp vượt `+2.0 pp` so với cả `OPCM` lẫn `θ₀` trên cả `P3` & `P4` | **FAIL 25/25** |

## 5. Tài liệu gốc & Kiểm chứng

- File HTML gộp chart + table: [TONG_HOP_KET_QUA_DON_GIAN_2026-12-28.html](../reports/TONG_HOP_KET_QUA_DON_GIAN_2026-12-28.html)
- Báo cáo kỹ thuật Vòng 2: [PILOT_K0B_K1_ASYMMETRY_2026-12-27.md](../reports/PILOT_K0B_K1_ASYMMETRY_2026-12-27.md)
- Báo cáo kỹ thuật Vòng 1: [NGHIEM_THU_MNARM_PGM_2026-12-26.md](../reports/NGHIEM_THU_MNARM_PGM_2026-12-26.md)
- Kiểm chứng `R03` (`GPT-6.3 Astra`): [R03-pilot-k0b-k1-asymmetry-audit-gpt63-astra-default.md](../reviews/R03-pilot-k0b-k1-asymmetry-audit-gpt63-astra-default.md)
