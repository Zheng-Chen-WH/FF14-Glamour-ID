"""从 Phase 4 HANDS 全量产物打包生产索引到 data/gear_index/hands。"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = ROOT / "build" / "phase4_hands"
DEFAULT_DST = ROOT / "data" / "gear_index" / "hands"

DEFAULT_CFG = {
    "rerank_mode": "two_stage_18",
    "use_coarse_tags": True,
    "rrf_k": 15,
    "region_weights": {
        "cuff_wrist": 1.2, "back_hand": 1.4, "fingers": 1.4,
        "forearm_guard": 0.8, "knuckles_armor": 1.1, "straps_dangles": 0.7,
    },
    "core_weights": {"cuff_wrist": 1.2, "back_hand": 1.4, "fingers": 1.4, "knuckles_armor": 1.1},
    "weights": {
        "text_full": 1.0, "text_core": 0.5,
        "dinov3_gray_full": 0.55, "dinov3_gray_core": 0.40, "dinov3_rgb_full": 0.30,
    },
}


def pack_hands(src: Path = DEFAULT_SRC, dst: Path = DEFAULT_DST) -> dict:
    """复制全量 HANDS 文本向量、灰度 DINOv3 向量与正面裁剪到生产索引目录。"""
    if not src.exists():
        raise FileNotFoundError(f"找不到 HANDS 基准目录：{src}")
    dst.mkdir(parents=True, exist_ok=True)
    desc_src = src / "full_db_descriptions_v2.jsonl"
    if not desc_src.exists():
        desc_src = src / "full_db_descriptions.jsonl"
    for src_path, dst_name in ((src / "groups_full.json", "groups.json"), (desc_src, "descriptions.jsonl")):
        if not src_path.exists():
            raise FileNotFoundError(f"缺少源文件：{src_path}")
        shutil.copy2(src_path, dst / dst_name)
    desc_keys: set[str] = set()
    for ln in (dst / "descriptions.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            desc_keys.add(rec.get("key") or rec["variant_id"])
    all_variants = json.loads((src / "variants_full.json").read_text(encoding="utf-8"))
    crops_src = src / "front_crops"
    variants = [v for v in all_variants if v["variant_id"] in desc_keys and (crops_src / f"{v['variant_id']}.jpg").exists()]
    (dst / "variants.json").write_text(json.dumps(variants, ensure_ascii=False, indent=1), encoding="utf-8")
    bge_src = src / "emb_bge_m3_full_v2.npz"
    bge = np.load(bge_src if bge_src.exists() else src / "emb_bge_m3_full.npz")
    np.savez_compressed(
        dst / "emb_bge_m3.npz",
        db_plain=bge["db_plain"].astype(np.float16),
        db_coarse=bge["db_coarse"].astype(np.float16),
        db_reg=bge["db_reg"].astype(np.float16),
    )
    vis_src = src / "emb_dinov3_full_v2.npz"
    vis = np.load(vis_src if vis_src.exists() else src / "emb_dinov3_full.npz")
    np.savez_compressed(
        dst / "emb_dinov3.npz",
        db_gray_full=vis["db_gray_full"].astype(np.float16),
        db_gray_core=vis["db_gray_core"].astype(np.float16),
        db_rgb_full=vis["db_rgb_full"].astype(np.float16),
    )
    crops_dst = dst / "front_crops"
    crops_dst.mkdir(parents=True, exist_ok=True)
    n_crops = 0
    for v in variants:
        fn = f"{v['variant_id']}.jpg"
        fp, target = crops_src / fn, crops_dst / fn
        if not target.exists() or target.stat().st_size != fp.stat().st_size:
            shutil.copy2(fp, target)
        n_crops += 1
    cfg_path = src / "full_best_config.json"
    cfg = {**DEFAULT_CFG, **(json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {})}
    rerank_mode = str(cfg.get("winning_rerank_mode") or cfg.get("rerank_mode") or "two_stage_18")
    groups = json.loads((dst / "groups.json").read_text(encoding="utf-8"))
    manifest = {
        "slot": "hands", "groups": len(groups), "variants": len(variants), "front_crops": n_crops,
        "text_model": "BAAI/bge-m3", "visual_model": "facebook--dinov3-vitb16-pretrain-lvd1689m",
        "rerank_mode": rerank_mode, "rrf_k": cfg["rrf_k"],
        "use_coarse_tags": bool(cfg.get("use_coarse_tags", False)),
        "region_weights": cfg["region_weights"], "core_weights": cfg["core_weights"],
        "weights": cfg["weights"], "built_at": int(time.time()),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="打包 HANDS 装备识别生产索引")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="HANDS 建库产物目录")
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    args = ap.parse_args()
    print(json.dumps(pack_hands(Path(args.src), Path(args.dst)), ensure_ascii=False))


if __name__ == "__main__":
    main()
