# Gói Log & Model Weight Kiểm tra Bottleneck (`2026-12-28`)

> **Phân nhánh độc lập (`pgm-audit-2026-12-28`):** Thư mục này chỉ chứa **bổ sung log, probe JSON/CSV và báo cáo** — KHÔNG sửa/xóa bất kỳ file nào trên `main`. Để giữ git history gọn và tuân thủ `.gitignore` (`*.pt`, `*.tar.gz`), toàn bộ gói nén `mentor_logs_and_weights_2026-12-28.tar.gz` (`178.13 MiB`, gồm **16 file weight `.pt` cốt lõi**) và file `.sha256` được đính kèm ở mục **Pre-release `pgm-audit-2026-12-28`** của repo.

## 1. Xác nhận Provenance & Độ toàn vẹn
- **Code gốc `mnarm-pgm` (`mnarm_pgm_project.zip`):** giữ nguyên bản **100% (`125/125` file khớp SHA-256, `0 __pycache__`)**, `code_tree_sha256 = cf3b8bc744c56ecb42593f0010d5962956289fe58f0c08583220648f3bf806a4`. Mọi script chẩn đoán bổ sung ở Vòng 1 & Vòng 2 đều chạy **bên ngoài** package gốc để không làm sai lệch mã nguồn của anh.
- **Môi trường & chế độ đánh giá:** Colab `Tesla T4` (`FP16`, `torch 2.14.1+cu130`, `transformers 4.57.6`), `allow_test: false` (`split: "dev"`, tập `test` chưa từng chạm).
- **Quyền riêng tư & tính di động:** Đã lược bỏ `colab_billing_receipt.txt`, `colab_*.json`, credentials; che 3 địa chỉ email Colab cá nhân (`<colab-account-1..3>`) và chuyển toàn bộ đường dẫn máy cục bộ sang link tương đối (`../`) trong các bản sao báo cáo `reports/`.
- **Làm rõ phạm vi weight `.pt`:**
  - **Vòng 1 (`logs_round1/`):** Lưu đầy đủ log chạy, `PGM_ABLATION.csv`, `14` file `ICCV_PROTOCOL_RESULTS.json` (có `pgm_trace` chi tiết từng tầng/stage), và các JSON probe (`lambda_gamma`, `h0_h1_h2`, `utd_pta`). Vòng 1 không giữ file `.pt` rời trên đĩa local.
  - **Vòng 2 (`weights_core/`):** Chạy đúng cùng `recipe_version = v5` và đúng cùng `code_tree_sha256 = cf3b8bc744c56ecb42593f0010d5962956289fe58f0c08583220648f3bf806a4`, đã kiểm chứng **parity Vòng 1 `PASS`** (`max_abs_diff = 0.005066 <= 0.01`). Gói này đính kèm **`16` file `.pt` cốt lõi**:
    - `CrisisMMD CLIP-B/16` seeds `11, 12, 13` (`P4, P3`): `STAGE_LORA_STATES.pt` + `BANKS.pt` (`12` file).
    - `CrisisMMD SigLIP-B/16` seed `11` (`P4, P3`): `STAGE_LORA_STATES.pt` + `BANKS.pt` (`4` file).
  - Toàn bộ **`84` file `.pt` + `42` file `.npz` feature cache** (cả 5 suite `S1–S5`, seeds `11–16`) được liệt kê đầy đủ trong `ALL_LOCAL_WEIGHTS_INDEX.txt` — cần thêm seed hoặc dataset nào anh báo em gửi ngay.

---

## 2. Tóm tắt 3 Bottleneck Đã Xác minh (Kèm Vị trí File trong Gói)

1. **`PGM` `α`-search chưa từng kích hoạt (`54/54` lần chạy trong tập phân tích chính: `12` CLIP Vòng 1 + `42` pilot Vòng 2 đều chọn `α = 1.0`; ngoài ra cả `2/2` lần chạy SigLIP Vòng 1 trong gói cũng chọn `α = 1.0`, tức `56/56` toàn bộ):**
   - `pgm_full` sụp hoàn toàn về `pgm_no_eps` (thực chất là `OPCM` + trọng số `γ_t`). Trên Vòng 1 (12 cells CLIP-B/16, `logs_round1/summary/PGM_ABLATION.csv`): `theta0_frozen 40.98%` > `opcm 40.63%` > `pgm_full 40.30%`; `ZS-Uni` (6 cells P3/P4): `31.16%` > `30.12%` > `29.54%`.
   - Độ giảm sai số kernel `ε_U²` bản shipped chỉ đạt tối đa `0.006508` (`g1_r1`) so với `0.060521` khi tắt `γ`/renorm (`g0_r0`), và trên `P3` ngay cả khi đặt `λ = 0`, hàm mục tiêu vẫn chọn `α = 1.0` ở `3/3` seeds (`logs_round1/probes/lambda_gamma_probe_clip_b16*.json`). Thời gian merge `P4` trung bình: `pgm_full = 1,228.45s` vs `pgm_no_eps = 0.46s`.
2. **Bank Mismatch (`K0b`, `S1_all` `6/6` seeds đồng nhất, exact sign & Wilcoxon `p = 0.03125`):**
   - Quy ước dấu: `expert_bank − b0_bank` (số âm = thay `b0_bank` bằng `expert_bank` làm **giảm** điểm).
   - Trên `S1_all` (`P3/P4 mean`, `logs_round2_pilot/summary/pilot_master_stats.json`): `theta0 −1.070 pp`, `opcm −0.871 pp`, `pgm_full −1.452 pp` Paired Macro-F1; `bECE` của `theta0` xấu đi từ `24.78% → 31.15%`. Khi dùng chung `b0_bank`, cả 3 encoder gần như ngang nhau (`pgm_full 38.62% ≈ theta0 38.58% ≈ opcm 38.43%`).
3. **Độ nhạy mạnh với `reanchor Q`, thiếu rank ở `cal` nhỏ, và thất bại `K2` cross-tower oracle:**
   - Trên `cal` nhỏ (`98–105` anchors), rank chỉ đạt `88–103/512` (CLIP) và `89–97/768` (SigLIP) (`logs_round1/probes/h0_h1_h2_*.json`).
   - Bỏ `Q` (`Q = I`) làm thay đổi biên độ và đảo chiều `I = Δ_P3 − Δ_P4` trên cả `S1` (`+3.774 → −0.471 pp`), `S3` (`+2.194 → −3.363 pp` — **độ lớn tuyệt đối tăng**), và `S5` (`−4.051 → +0.776 pp`). Đây mới là bằng chứng *độ nhạy với `Q`*, chưa chứng minh `Q` là nguyên nhân duy nhất (cần thêm đối chứng âm trực giao ngẫu nhiên cùng biên độ).
   - Cổng `K2` (`logs_round2_pilot/h1_h2_oracles/`): trên `S2` (SigLIP primary), `Procrustes (+0.3841)` thua cả 3 control tiền đăng ký: `identity_copy (+0.6797, thắng 0/6)`, `mean_fill (+0.4124, 1/6)`, `cal_sign_fill (+0.4124, 1/6)`. Cổng `K1` chỉ `PASS` ở `S2` (`3/3`, `fisher_p = 0.00531`), `FAIL` ở `S5` (`0/3`) & `S1` (`0/3`). Cổng `K3` `FAIL` `25/25`.

---

## 3. Ghi chú kỹ thuật nhỏ quan sát thấy ở code gốc (chưa sửa)
- `tests/test_pgm.py:63`: lỗi device mismatch (`cuda:0` vs `cpu`) bên trong closure test GPU (`logs_round1/exec_logs/pytest_gpu.log`: `1 failed, 20 passed`).
- `repo_gpa_consensus`: trả `cost = inf` ở `56/56` phép đo (`logs_round1/probes/h0_h1_h2_*.json`).
- Runtime thực tế chạy với `legacy_overlap_contract = False`: lớp zero-support `U = [0, 1, 2, 3]` trên `P3/P4` và `U = []` trên `P1/P2`.
- Riêng nhánh **`CS²-CL` (`v6` closed-loop)** chưa được chạy trong Vòng 1 & Vòng 2 (mọi lần chạy dùng `recipe_version = v5`).
- Lưu ý thống kê (`R03 M2`/`M3`): trên `S1_all` `P3 ZS DiD` (`+0.6773 / +0.7271 pp`), `p_holm_family = 0.3940 / 0.3749` (chỉ mang tính danh nghĩa/thăm dò); trên `ScienceQA-MM8`, chênh `6.15 pp` giữa `full dev (98.91%)` và `unseen_img (92.76%)` gộp lẫn ảnh trùng, tỷ lệ lớp và độ khó mẫu.

---

## 4. Hướng dẫn Load Weight `.pt` & Tái dựng Delta

```python
import torch
from mnarm.models import MultimodalVLM
from mnarm.methods import merge_task_deltas

ckpt = torch.load(
    "weights_core/crisismmd_clip/seed11/clip_b16_p4/STAGE_LORA_STATES.pt",
    map_location="cpu",
    weights_only=False,
)
banks = torch.load(
    "weights_core/crisismmd_clip/seed11/clip_b16_p4/BANKS.pt",
    map_location="cpu",
    weights_only=False,
)
print("code_tree_sha256:", ckpt["provenance"]["code_tree_sha256"])
print("n_stages:", len(ckpt["stage_lora_states"]))  # 4 stages, 96 tensors/stage (rank=8, alpha=16)
print("b0 paired_count:", banks["b0_bank"]["paired_count"])
print("expert paired_count:", banks["expert_bank"]["paired_count"])

# Tái dựng dense delta (cần backbone openai/clip-vit-base-patch16 @ 57c216476eefef5ab752ec549e440a49ae4ae5f3):
# vlm = MultimodalVLM("clip_b16", "openai/clip-vit-base-patch16", device="cuda", rank=8, alpha=16,
#                     revision="57c216476eefef5ab752ec549e440a49ae4ae5f3")
# exp_deltas = [vlm.extract_lora_delta(st) for st in ckpt["stage_lora_states"]]
# opcm_delta = merge_task_deltas(exp_deltas, "opcm", rank_per_task=8)
```

---

## 5. Cấu trúc Thư mục Gói Gửi
- `README_FOR_MENTOR.md`: tài liệu này.
- `verify_mentor_bundle.py`: script tự kiểm chứng checksum, load toàn bộ `16` file `.pt`, check `allow_test: false` & quét riêng tư.
- `logs_round1/`:
  - `exec_logs/`: log chạy `pytest_cpu/gpu`, Vòng 1 seeds `11–13`, Block C, SigLIP & replay.
  - `summary/`: `PGM_ABLATION.csv`, `h3_paired_contrasts_holm.csv`, `seed11_replay_parity.json`, `r01b_remediated_stats.json`.
  - `iccv_results/`: toàn bộ `14` file `ICCV_PROTOCOL_RESULTS.json` (`12` CLIP `P1–P4` + `2` SigLIP `P3–P4`).
  - `probes/`: `lambda_gamma_probe`, `h0_h1_h2`, `utd_pta_probe`.
- `logs_round2_pilot/`:
  - `run_logs/`: `21` file `run.log` across `S1–S5`.
  - `summary/`: `pilot_master_stats.json`, `pilot_bootstrap_contrasts.csv`.
  - `core_run_summaries/`: `14` `RUN_SUMMARY.json` cốt lõi (`crisismmd_clip s11–13`, `crisismmd_siglip s11–13`, `crisismmd_unseen_event_clip s11`).
  - `h1_h2_oracles/`: `9` `CROSS_PROTOCOL_H2_ORACLE.json` + `6` `H1_H2_RESULTS.json` của `crisismmd_siglip`.
- `weights_core/`: `16` file `.pt` (`STAGE_LORA_STATES.pt` & `BANKS.pt`).
- `reports/`: 3 báo cáo nghiệm thu/tổng hợp (đã che email Colab cá nhân).
- `ALL_LOCAL_WEIGHTS_INDEX.txt`: danh mục đầy đủ `84` file `.pt` và `42` file `.npz` đang lưu local.
- `SHA256SUMS_BRANCH.txt`: checksum toàn bộ file trong thư mục branch này (riêng `SHA256SUMS_MENTOR.txt` nằm trong tarball Pre-release).
