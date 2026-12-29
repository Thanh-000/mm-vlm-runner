"""H0-lite: read the JSON the repository runners already wrote; no GPU, no recompute.

For every arm in every ICCV_PROTOCOL_RESULTS.json (also *_TEST_RESULTS.json) under a folder, print
  theta_deg, top1_ev        arms.<arm>.cone_drift.{text,image}        (drift of the adapted tower from theta_0)
  F1(no rot)  F1(rot)  dF1  arms.<arm>.encoder_preservation.unseen_prompt_vs_theta0_f1 / unseen_prompt_reanchored_f1
  retrieval, retrieval_reanchored (flattened numeric leaves)
dF1 > 0 means: rotating the merged tower back to theta_0 with the repo's own Q_{m->0} (reanchor.py) recovers
zero-shot accuracy on unseen prompts. That is H0 at the task level, not the feature-fraction rho_rot.
Usage: python h0_from_results.py OUTPUT_DIR [--csv out.csv]
"""
import json, sys, csv
from pathlib import Path


def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{pre}{k}."))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[pre[:-1]] = float(d)
    return out


def rows(root):
    for f in sorted(Path(root).rglob("ICCV_PROTOCOL*RESULTS.json")):
        try:
            doc = json.loads(f.read_text())
        except Exception as e:
            print("skip", f, e); continue
        proto = f.parent.name
        split = "test" if "TEST" in f.name else "dev"
        for arm, rec in doc.get("arms", {}).items():
            ep, cd = rec.get("encoder_preservation"), rec.get("cone_drift")
            if not ep and not cd:
                continue
            r = {"run": proto, "split": split, "arm": arm}
            for tw in ("text", "image"):
                c = (cd or {}).get(tw) or {}
                r[f"theta_deg_{tw}"] = c.get("theta_deg")
                r[f"top1_ev_{tw}"] = c.get("top1_ev")
            if ep:
                a, b = ep.get("unseen_prompt_vs_theta0_f1"), ep.get("unseen_prompt_reanchored_f1")
                r["f1_norot"], r["f1_rot"] = a, b
                r["dF1"] = (b - a) if (a is not None and b is not None) else None
                fr = flat({"ret": ep.get("retrieval"), "ret_re": ep.get("retrieval_reanchored")})
                r.update(fr)
            zm = ((rec.get("regimes") or {}).get("zero_mnar") or {}).get("reanchor") or {}
            r["cos_after_text"], r["cos_after_image"] = zm.get("text_cos_after"), zm.get("image_cos_after")
            yield r


if __name__ == "__main__":
    root = sys.argv[1]
    rs = list(rows(root))
    if not rs:
        print("no arms with cone_drift/encoder_preservation found under", root); sys.exit(1)
    keys = sorted({k for r in rs for k in r}, key=lambda k: (k not in ("run", "split", "arm"), k))
    fmt = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    show = ["run", "split", "arm", "theta_deg_text", "theta_deg_image", "f1_norot", "f1_rot", "dF1"]
    print("  ".join(f"{k:>14s}" for k in show))
    for r in rs:
        print("  ".join(f"{fmt(r.get(k)):>14s}" for k in show))
    if "--csv" in sys.argv:
        out = sys.argv[sys.argv.index("--csv") + 1]
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rs)
        print("wrote", out, "with all columns")
