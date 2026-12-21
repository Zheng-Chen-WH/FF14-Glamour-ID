"""从 HEAD 建库产物打包生产索引到 data/gear_index/head。"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = ROOT / "build" / "phase4_head"
DEFAULT_DST = ROOT / "data" / "gear_index" / "head"

DEFAULT_CFG = {
    "rerank_mode": "two_stage_18",
    "use_coarse_tags": False,
    "rrf_k": 15,
    "region_weights": {
        "crown_top": 1.3,
        "brim_visor": 1.1,
        "forehead_temple": 1.2,
        "eyes_face": 1.3,
        "side_ears": 1.1,
        "back_veil": 0.6,
    },
    "core_weights": {
        "crown_top": 1.3,
        "forehead_temple": 1.2,
        "eyes_face": 1.3,
        "brim_visor": 1.1,
    },
    "weights": {"text_full": 1.2, "text_core": 0.5, "dinov3_gray_core": 0.90},
}


def pack_head(src: Path = DEFAULT_SRC, dst: Path = DEFAULT_DST) -> dict:
    """复制全量 HEAD 文本向量、紧裁灰度 DINOv3 向量与正面裁剪到生产索引目录。"""
    if not src.exists():
        raise FileNotFoundError(f"找不到 HEAD 基准目录：{src}")
    dst.mkdir(parents=True, exist_ok=True)

    for src_name, dst_name in (
        ("groups_full.json", "groups.json"),
        ("full_db_descriptions.jsonl", "descriptions.jsonl"),
    ):
        s = src / src_name
        if not s.exists():
            raise FileNotFoundError(f"缺少源文件：{s}")
        shutil.copy2(s, dst / dst_name)

    desc_keys: set[str] = set()
    for ln in (dst / "descriptions.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            desc_keys.add(rec.get("key") or rec["variant_id"])
    all_variants = json.loads((src / "variants_full.json").read_text(encoding="utf-8"))
    crops_src = src / "front_crops"
    variants = [v for v in all_variants if v["variant_id"] in desc_keys and (crops_src / f"{v['variant_id']}.jpg").exists()]
    (dst / "variants.json").write_text(json.dumps(variants, ensure_ascii=False, indent=1), encoding="utf-8")

    bge = np.load(src / "emb_bge_m3_full.npz")
    np.savez_compressed(
        dst / "emb_bge_m3.npz",
        db_plain=bge["db_plain"].astype(np.float16),
        db_reg=bge["db_reg"].astype(np.float16),
    )

    vis = np.load(src / "emb_dinov3_full.npz")
    np.savez_compressed(dst / "emb_dinov3.npz", db_gray_core=vis["db_gray_core"].astype(np.float16))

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
        "slot": "head",
        "groups": len(groups),
        "variants": len(variants),
        "front_crops": n_crops,
        "text_model": "BAAI/bge-m3",
        "visual_model": "facebook--dinov3-vitb16-pretrain-lvd1689m",
        "rerank_mode": rerank_mode,
        "rrf_k": cfg["rrf_k"],
        "use_coarse_tags": bool(cfg.get("use_coarse_tags", False)),
        "region_weights": cfg["region_weights"],
        "core_weights": cfg["core_weights"],
        "weights": cfg["weights"],
        "built_at": int(time.time()),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="打包 HEAD 装备识别生产索引")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="HEAD 建库产物目录")
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    args = ap.parse_args()
    print(json.dumps(pack_head(Path(args.src), Path(args.dst)), ensure_ascii=False))


if __name__ == "__main__":
    main()
