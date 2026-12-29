"""Standalone CPU verifier for the mentor handoff bundle."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
EXPECTED_CODE_SHA = "cf3b8bc744c56ecb42593f0010d5962956289fe58f0c08583220648f3bf806a4"
BANK_KEYS = {
    "class_centroids", "class_counts", "within_scatter", "scatter_dof",
    "total_samples", "paired_count", "paired_sum_t", "paired_sum_i", "paired_cross_ti",
}
FORBIDDEN = [
    (re.compile(r"gmail\.com", re.I), "gmail.com"),
    (re.compile(r"ya29\.[A-Za-z0-9_\-]+"), "ya29 token"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "AIza key"),
    (re.compile(r"/home/trada"), "local home path"),
    (re.compile(r"accounts/[^\s\"']+\.json"), "accounts json path"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    # 1. SHA-256 manifest
    manifest = ROOT / "SHA256SUMS_MENTOR.txt"
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        exp_h, rel = ln.split("  ", 1)
        fp = ROOT / rel
        assert fp.is_file(), f"Missing file in manifest: {rel}"
        got_h = sha256_file(fp)
        assert got_h == exp_h, f"SHA mismatch for {rel}: {got_h} != {exp_h}"
    print(f"[PASS] SHA256SUMS_MENTOR.txt: {len(lines)}/{len(lines)} OK")

    # 2. Load and validate all 16 .pt files
    lora_files = sorted(ROOT.glob("weights_core/**/STAGE_LORA_STATES.pt"))
    bank_files = sorted(ROOT.glob("weights_core/**/BANKS.pt"))
    assert len(lora_files) == 8, f"Expected 8 STAGE_LORA_STATES.pt, got {len(lora_files)}"
    assert len(bank_files) == 8, f"Expected 8 BANKS.pt, got {len(bank_files)}"

    for lf in lora_files:
        obj = torch.load(lf, map_location="cpu", weights_only=False)
        prov = obj["provenance"]
        assert prov["code_tree_sha256"] == EXPECTED_CODE_SHA, f"Bad code SHA in {lf}"
        assert prov["allow_test"] is False and prov["split"] == "dev", f"Bad split guard in {lf}"
        sts = obj["stage_lora_states"]
        assert len(sts) == 4, f"Expected 4 stages in {lf}, got {len(sts)}"
        for si, st in enumerate(sts, 1):
            assert len(st) == 96, f"Expected 96 tensors in {lf} stage {si}, got {len(st)}"
            tot_sq = 0.0
            for k, t in st.items():
                assert torch.is_tensor(t) and torch.isfinite(t).all(), f"Non-finite tensor {k} in {lf}"
                tot_sq += float(t.double().square().sum().item())
            assert math.sqrt(tot_sq) > 0.0, f"Zero LoRA norm in {lf} stage {si}"
    print("[PASS] All 8 STAGE_LORA_STATES.pt loaded (4 stages x 96 finite tensors, exact SHA, allow_test=False)")

    for bf in bank_files:
        obj = torch.load(bf, map_location="cpu", weights_only=False)
        prov = obj["provenance"]
        assert prov["code_tree_sha256"] == EXPECTED_CODE_SHA, f"Bad code SHA in {bf}"
        assert prov["allow_test"] is False and prov["split"] == "dev", f"Bad split guard in {bf}"
        for bname in ("b0_bank", "expert_bank"):
            b = obj[bname]
            assert BANK_KEYS.issubset(b.keys()), f"Missing keys in {bf}:{bname}"
            assert int(b["paired_count"]) > 0, f"Non-positive paired_count in {bf}:{bname}"
            for tw, cmap in b["class_centroids"].items():
                for c, vec in cmap.items():
                    assert torch.is_tensor(vec) and torch.isfinite(vec).all(), f"Non-finite centroid {tw}/{c} in {bf}:{bname}"
                    assert float(vec.float().norm().item()) > 0.0, f"Zero centroid {tw}/{c} in {bf}:{bname}"
    print("[PASS] All 8 BANKS.pt loaded (b0_bank & expert_bank valid, exact SHA, allow_test=False)")

    # 3. Dev-only guard on JSON results
    n_json_checked = 0
    for jf in sorted(list((ROOT / "logs_round1" / "iccv_results").glob("*.json"))
                     + list((ROOT / "logs_round2_pilot" / "core_run_summaries").glob("*.json"))
                     + list((ROOT / "logs_round2_pilot" / "h1_h2_oracles").glob("*ORACLE.json"))):
        doc = json.loads(jf.read_text(encoding="utf-8"))
        if "allow_test" in doc:
            assert doc["allow_test"] is False, f"allow_test!=False in {jf}"
        elif "provenance" in doc and "allow_test" in doc["provenance"]:
            assert doc["provenance"]["allow_test"] is False, f"provenance.allow_test!=False in {jf}"
        elif "config" in doc and "allow_test" in doc["config"]:
            assert doc["config"]["allow_test"] is False, f"config.allow_test!=False in {jf}"
        n_json_checked += 1
    print(f"[PASS] JSON dev-only guard checked across {n_json_checked} files")

    # 4. Privacy / secret scan across all text files
    n_txt = 0
    for fp in sorted(ROOT.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in (".md", ".txt", ".log", ".csv", ".json", ".py"):
            continue
        if fp.name == "verify_mentor_bundle.py":
            continue
        n_txt += 1
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for pat, desc in FORBIDDEN:
            assert not pat.search(txt), f"PRIVACY LEAK ({desc}) in {fp.relative_to(ROOT)}"
    print(f"[PASS] Privacy scan clean across {n_txt} text/log/JSON/CSV/MD files")
    print("MENTOR_BUNDLE_ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
