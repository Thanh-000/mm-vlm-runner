"""Offline, dev-only, matched P1-P4 controls for the CrisisMMD seed-11 v6 pilot."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from mnarm.data.crisismmd import CRISISMMD_CLASSES, ORIGINAL_PROMPTS, UNSEEN_PROMPTS
from mnarm.data.protocol_builder import build_stages_from_splits
from mnarm.methods import StreamingClassBank, SelfNormalizedBayesTransportHead
from mnarm.models.vlm import MultimodalVLM
from mnarm.runners.iccv_gda import init_gda, score_gda, supported_center

CLASSES = list(range(8))
TOWERS = ("text", "image")
VIEWS = (*TOWERS, "paired")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_inputs(cache, snapshot):
    with zipfile.ZipFile(cache) as z:
        done = json.loads(z.read("COMPLETE.json"))
        require(done["status"] == "EXTRACTION_COMPLETE", "cache incomplete")

        def checked(name):
            data = z.read(name)
            require(hashlib.sha256(data).hexdigest() == done["files"][name], name)
            return data

        lock = json.loads(checked("LOCK.json"))
        require(lock["revision"] == "57c216476eefef5ab752ec549e440a49ae4ae5f3" and
                lock["model"] == "openai/clip-vit-base-patch16" and lock["precision"] == "float32", "backbone")
        for name, digest in lock["snapshot_sha256"].items():
            require(Path(name).name == name and sha(snapshot / name) == digest, name)
        manifest = json.loads(checked("manifest.json"))
        require(manifest["classes"] == CRISISMMD_CLASSES and manifest["primary_target"] == "label_for_all_modes", "labels")
        inventory = json.loads(checked("image_inventory.json"))
        rows = {}
        for sp, records in manifest["rows"].items():
            rows[sp] = [dict(uid=r["sample_id"], sample_id=r["sample_id"], group_id=r["sample_id"],
                             label=r["label"], text="", text_sha256=r["text_sha256"],
                             image=Path(r["image"]), image_rel=r["image"],
                             image_sha256=inventory[sp][r["sample_id"]] if sp != "test" else "") for r in records]
        data = {}
        for sp, keys in (("train", [f"P1/stage{i}" for i in range(1, 5)]), ("dev", ["evaluator/dev"])):
            # The old delayed-completion P1 cache covers all frozen views. Its original stage
            # schedule is NOT used. Index by UID and project to the pilot masks before fitting.
            idx = {r["uid"]: i for i, r in enumerate(rows[sp])}
            x = {tw: torch.full((len(idx), 512), torch.nan) for tw in TOWERS}
            for key in keys:
                meta = json.loads(checked(key + ".json"))["identity"]
                pack = torch.load(io.BytesIO(checked(key + ".pt")), map_location="cpu", weights_only=True)
                require(meta["ids"] == pack["ids"] and meta["split"] == sp, key)
                ix = [idx[u] for u in pack["ids"]]
                require([rows[sp][i]["label"] for i in ix] == pack["labels"].tolist(), key + " labels")
                for tw in meta["modalities"]:
                    x[tw][ix] = pack[tw]
            for tw in TOWERS:
                require(torch.allclose(x[tw].norm(dim=1), torch.ones(len(idx)), atol=1e-5), sp + tw)
            data[sp] = idx, x
    vlm = MultimodalVLM("clip_b16", str(snapshot), device="cpu", local_files_only=True)
    return rows, data, vlm.encode_prompts(ORIGINAL_PROMPTS), vlm.logit_scale, lock


def get_pilot(archive, p, ds, lock):
    prefix = f"crisismmd/seed_11/clip_b16_v6/clip_b16_{p.lower()}/"
    doc, run, pred = [json.loads(archive.read(prefix + n + ".json")) for n in
                      ("ICCV_PROTOCOL_RESULTS", "RUN_LOCK", "UID_PREDICTIONS_dev")]
    cfg = doc["config"]
    require(cfg["revision"] == lock["revision"] and cfg["protocol"] == p and cfg["seed"] == 11
            and not cfg["allow_test"] and doc["split"] == pred["split"] == "dev", p)
    require(run["status"] == "completed" and run["run_id"] == doc["provenance"]["run_id"] ==
            pred["provenance"]["run_id"], "run identity")
    for k in ("dataset_manifest_sha256", "stage_contract_sha256", "observed_schedule_sha256", "exposure_schedule_sha256"):
        require(run["dataset_hashes"][k] == ds["hashes"][k] == doc["provenance"][k], p + " " + k)
    require([a["uid"] for a in ds["dev"]] == pred["uids"] and
            [a["label"] for a in ds["dev"]] == pred["labels"], "dev alignment")
    return doc, pred


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    rows, data, prompts, scale, lock = load_inputs(args.cache, args.snapshot)
    print("Cache and prompt encoder verified", scale)
    with zipfile.ZipFile(args.pilot) as archive:
        for p in ("P1", "P2", "P3", "P4"):
            ds = build_stages_from_splits(
                dataset_name="crisismmd", tr_rows=rows["train"], dev_rows_raw=rows["dev"],
                test_rows_raw=rows["test"], class_names=CRISISMMD_CLASSES,
                orig_prompts=ORIGINAL_PROMPTS, unseen_prompts=UNSEEN_PROMPTS,
                protocol=p, seed=11, official_eval_splits=True, hash_test_image_sha=False)
            doc, pred = get_pilot(archive, p, ds, lock)
            print(p, "UID/target & schedule match", len(pred["uids"]))
            evaluate(args.out, p, ds, data, prompts, scale, doc, pred)
    (args.out / "sources.json").write_text(json.dumps(dict(cache_sha256=sha(args.cache), pilot_sha256=sha(args.pilot),
        revision=lock["revision"], torch=torch.__version__, precision=lock["precision"]), indent=2), encoding="utf8")


def evaluate(out, p, ds, data, prompts, scale, doc, pred):
    idx, features = data["train"]

    def select(records, tw, pair=False):
        rows = [r for r in records if tw in r["mask"] and (not pair or len(r["mask"]) == 2)]
        if not rows:
            return None, None
        ids = [idx[r["uid"]] for r in rows]
        require(len(set(ids)) == len(ids), "duplicate within exposure")
        return features[tw][ids], torch.tensor([r["label"] for r in rows])

    bank, gda = StreamingClassBank(), init_gda(512, None)
    observed = set()
    for stage in ds["stages"]:
        mod, pair = stage["bank_new_mod"], stage["bank_new_pair"]
        for r in mod:
            for tw in r["mask"]:
                obs = r["uid"], tw
                require(obs not in observed, "double count")
                observed.add(obs)
        tx, ty = select(mod, "text")
        ix, iy = select(mod, "image")
        pt, _ = select(pair, "text", True)
        pi, _ = select(pair, "image", True)
        bank.update_stage(u_expert_t=tx, u_base_t=tx, y_t=ty, u_expert_i=ix, u_base_i=ix, y_i=iy,
                          paired_base_t=pt, paired_base_i=pi)
        for model in gda.values():
            model.update_stage(tx, ty, ix, iy)
    cal = ds["stages"][-1]["calibration_latest_views"]
    require(not {r["uid"] for r in cal}.intersection(u for u, _ in observed), "fit/cal overlap")
    cal_fx, cal_y = {}, {}
    for tw in TOWERS:
        require(bank.total_samples[tw] == doc["protocol_stats"][f"bank_{tw}_uids"], tw)
        cal_fx[tw], cal_y[tw] = select(cal, tw)
    require(bank.paired_count == doc["protocol_stats"]["bank_uid_modality_counts"]["paired"], "pairs")
    dev_idx, dev = data["dev"]
    order = [dev_idx[u] for u in pred["uids"]]
    st = dict(e0_t=dev["text"][order], e0_i=dev["image"][order], y=torch.tensor(pred["labels"]),
              arms={}, boot={}, uid_preds={})
    score_gda(dict(gda=gda, cal0_labels=cal_y), lambda _: True, cal_fx, prompts, CLASSES, {"dev": st}, ds)
    meta = {a: rec["gda"] for a, rec in st["arms"].items()}
    predictions = {key.split(":")[0]: views for key, views in st["uid_preds"].items()}
    # Post-hoc diagnostics. Never use these predictions to choose reported alpha.
    for base, model in gda.items():
        for suffix in ("", "_val_a"):
            name = base + suffix
            from copy import copy
            active = copy(model)
            active.towers = {k: copy(v) for k, v in model.towers.items()}
            for tw in TOWERS:
                active.towers[tw].alpha = meta[name]["alpha"][tw]
            raw = active.predict_views(st["e0_t"], st["e0_i"], prompts, CLASSES)
            logits = supported_center(active, raw, st["e0_t"], st["e0_i"], prompts, CLASSES)
            predictions[name + "_center"] = {v: z.argmax(1).tolist() for v, z in logits.items()}
    stats = bank.canonical_stats(CLASSES)
    for mode in ("conjugate_bayes", "conjugate_bayes_v6"):
        for scaled in (False, True):
            name = ("v6" if mode.endswith("v6") else "base") + ("_scaled" if scaled else "_fixed")
            h = SelfNormalizedBayesTransportHead(bridge_mode=mode, partial_cov_mode="marginal_epistemic",
                                                shrinkage=None, scale_by_n=scaled)
            h.fit_from_sufficient_stats(stats["towers"], None, None, prompts, CLASSES, fallback_scale=scale,
                                        paired_moments=stats["paired_moments"])
            scores = h.predict_views(st["e0_t"], st["e0_i"])
            predictions[name] = {v: z.argmax(1).tolist() for v, z in scores.items()}
            meta[name] = {"taus": h.taus}
            if name == "v6_scaled":
                for key in ("theta0_frozen", "cs2_cl"):
                    ref = doc["arms"][key]["regimes"]["zero_mnar"]["diagnostics"]["towers"]
                    new = {v: scores[v] * (ref[v]["tau"] / h.taus[v]) for v in TOWERS}
                    new["paired"] = new["text"] + new["image"]
                    predictions[key + "_tau"] = {v: z.argmax(1).tolist() for v, z in new.items()}
    for arm, key in (("Frozen", "theta0_frozen"), ("CL", "cs2_cl"), ("OPCM", "cs2_cl_em_opcm")):
        for regime in ("raw", "zero_mnar", "oas_lda", "ncm"):
            predictions[arm + "_" + regime] = pred["predictions"][key + ":" + regime]
    y = np.array(pred["labels"])
    shared = set(doc["unseen_image_content"]["excluded_uids"])
    result = dict(protocol=p, run=doc["provenance"], metadata=meta, stats=doc["protocol_stats"],
                  labels=pred["labels"], uids=pred["uids"], predictions=predictions,
                  retained=[uid not in shared for uid in pred["uids"]])
    for key, arm in predictions.items():
        if key.endswith(("_raw", "_ncm", "_oas_lda")):
            continue
        a = np.array(arm["paired"])
        cm = np.bincount(y * 8 + a, minlength=64).reshape(8, 8)
        print(key, round(200 * (cm.diagonal() / (cm.sum(1) + cm.sum(0))).mean(), 3))
    (out / f"{p}.json").write_text(json.dumps(result), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "pilot", "snapshot", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
