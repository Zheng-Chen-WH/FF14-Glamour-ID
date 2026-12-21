"""从 LEGS 建库产物打包生产索引到 data/gear_index/legs。"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = ROOT / "build" / "phase4_legs"
DEFAULT_DST = ROOT / "data" / "gear_index" / "legs"

CONFIG_PRESETS = {
    "v21_PlanB_BodyWeights": (False, {"text_full": 0.8, "text_core": 0.4, "dinov3_gray_full": 0.7, "dinov3_gray_core": 0.5, "dinov3_rgb_full": 0.4}),
    "v21_TextDom_Mid": (False, {"text_full": 1.0, "text_core": 0.5, "dinov3_gray_full": 0.55, "dinov3_gray_core": 0.40, "dinov3_rgb_full": 0.30}),
    "v21_TextDom_Mid_CoarseTags": (True, {"text_full": 1.0, "text_core": 0.5, "dinov3_gray_full": 0.55, "dinov3_gray_core": 0.40, "dinov3_rgb_full": 0.30}),
    "v21_TextDom_Strong": (False, {"text_full": 1.2, "text_core": 0.6, "dinov3_gray_full": 0.40, "dinov3_gray_core": 0.30, "dinov3_rgb_full": 0.20}),
    "v21_TextDom_Strong_CoarseTags": (True, {"text_full": 1.2, "text_core": 0.6, "dinov3_gray_full": 0.40, "dinov3_gray_core": 0.30, "dinov3_rgb_full": 0.20}),
}


def _resolve_best_cfg(src: Path) -> str:
    cfg_file = src / "full_best_config.json"
    if cfg_file.is_file():
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        name = str(data.get("best_cfg") or "")
        if name in CONFIG_PRESETS:
            return name
    return "v21_TextDom_Mid"


def pack_legs(src: Path = DEFAULT_SRC, dst: Path = DEFAULT_DST) -> dict:
    """复制全量 LEGS 文本索引、正面裁剪与 Plan B DINOv3 三路向量包。"""
    if not src.exists():
        raise FileNotFoundError(f"找不到 LEGS 基准目录：{src}")
    dst.mkdir(parents=True, exist_ok=True)

    for src_name, dst_name in (
        ("groups_full.json", "groups.json"),
        ("full_db_descriptions.jsonl", "descriptions.jsonl"),
        ("emb_bge_m3_full.npz", "emb_bge_m3.npz"),
    ):
        s, d = src / src_name, dst / dst_name
        if not s.exists():
            raise FileNotFoundError(f"缺少源文件：{s}")
        shutil.copy2(s, d)

    desc_keys = {json.loads(ln)["key"] for ln in (dst / "descriptions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    all_variants = json.loads((src / "variants_full.json").read_text(encoding="utf-8"))
    crops_src = src / "front_crops"
    variants = [v for v in all_variants if v["variant_id"] in desc_keys and (crops_src / f"{v['variant_id']}.jpg").exists()]
    (dst / "variants.json").write_text(json.dumps(variants, ensure_ascii=False, indent=1), encoding="utf-8")

    vis = np.load(src / "emb_dinov3_full.npz")
    np.savez_compressed(
        dst / "emb_dinov3.npz",
        db_gray_full=vis["db_gray_full"].astype(np.float16),
        db_rgb_full=vis["db_rgb_full"].astype(np.float16),
        db_gray_core=vis["db_gray_core"].astype(np.float16),
    )

    crops_dst = dst / "front_crops"
    crops_dst.mkdir(parents=True, exist_ok=True)
    n_crops = 0
    for v in variants:
        fn = f"{v['variant_id']}.jpg"
        fp = crops_src / fn
        target = crops_dst / fn
        if not target.exists() or target.stat().st_size != fp.stat().st_size:
            shutil.copy2(fp, target)
        n_crops += 1

    groups = json.loads((dst / "groups.json").read_text(encoding="utf-8"))
    cfg_name = _resolve_best_cfg(src)
    use_coarse, weights = CONFIG_PRESETS[cfg_name]
    manifest = {
        "slot": "legs",
        "groups": len(groups),
        "variants": len(variants),
        "front_crops": n_crops,
        "text_model": "BAAI/bge-m3",
        "visual_model": "facebook--dinov3-vitb16-pretrain-lvd1689m",
        "rrf_k": 15,
        "preset": cfg_name,
        "use_coarse_tags": use_coarse,
        "weights": weights,
        "built_at": int(time.time()),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="打包 LEGS 装备识别生产索引")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="LEGS 建库产物目录")
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    args = ap.parse_args()
    print(json.dumps(pack_legs(Path(args.src), Path(args.dst)), ensure_ascii=False))


if __name__ == "__main__":
    main()
