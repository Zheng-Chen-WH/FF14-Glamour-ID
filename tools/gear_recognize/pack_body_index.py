"""从 BODY 建库产物打包生产索引到 data/gear_index/body。"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = ROOT / "build" / "phase3_body"
DEFAULT_DST = ROOT / "data" / "gear_index" / "body"


def pack_body(src: Path = DEFAULT_SRC, dst: Path = DEFAULT_DST) -> dict:
    """复制文本索引、正面裁剪图并提炼方案 B 的单模型 DINOv3 三路向量包。"""
    if not src.exists():
        raise FileNotFoundError(f"找不到基准目录：{src}")
    dst.mkdir(parents=True, exist_ok=True)

    for src_name, dst_name in (
        ("groups.json", "groups.json"),
        ("variants.json", "variants.json"),
        ("descriptions.jsonl", "descriptions.jsonl"),
        ("emb_bge_m3_full.npz", "emb_bge_m3.npz"),
    ):
        s, d = src / src_name, dst / dst_name
        if not s.exists():
            raise FileNotFoundError(f"缺少源文件：{s}")
        shutil.copy2(s, d)

    vis = np.load(src / "emb_visual_p3.npz")
    tor = np.load(src / "emb_visual_torso_p3.npz")
    np.savez_compressed(
        dst / "emb_dinov3.npz",
        db_gray_full=vis["db_dinov3_gray"].astype(np.float16),
        db_rgb_full=vis["db_dinov3_rgb"].astype(np.float16),
        db_gray_torso=tor["db_dinov3_gray_torso"].astype(np.float16),
    )

    crops_src = src / "front_crops"
    crops_dst = dst / "front_crops"
    crops_dst.mkdir(parents=True, exist_ok=True)
    n_crops = 0
    for fp in crops_src.glob("*.jpg"):
        target = crops_dst / fp.name
        if not target.exists() or target.stat().st_size != fp.stat().st_size:
            shutil.copy2(fp, target)
        n_crops += 1

    groups = json.loads((dst / "groups.json").read_text(encoding="utf-8"))
    variants = json.loads((dst / "variants.json").read_text(encoding="utf-8"))
    manifest = {
        "slot": "body",
        "groups": len(groups),
        "variants": len(variants),
        "front_crops": n_crops,
        "text_model": "BAAI/bge-m3",
        "visual_model": "facebook--dinov3-vitb16-pretrain-lvd1689m",
        "rrf_k": 15,
        "weights": {
            "text_full": 0.8,
            "text_core": 0.4,
            "dinov3_gray_full": 0.7,
            "dinov3_gray_torso": 0.5,
            "dinov3_rgb_full": 0.4,
        },
        "built_at": int(time.time()),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="打包 BODY 装备识别生产索引")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="BODY 建库产物目录（需含 groups.json、emb_*.npz 等）")
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    args = ap.parse_args()
    info = pack_body(Path(args.src), Path(args.dst))
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
