"""首次启动资源引导纯逻辑：检测缺失运行时/模型/索引，从魔搭拉取清单并原子安装。"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from .updater import apply_index_update, open_url_prefer_direct

ASSET_ORDER = ("runtime", "bge_m3", "vision", "index")
ASSET_LABELS = {
    "runtime": "CPU Python 推理运行时",
    "bge_m3": "BGE-M3 文本向量模型 (fp16)",
    "vision": "DINOv3 + ViTPose 视觉模型",
    "index": "五部位装备特征索引库",
}
_SLOTS = ("head", "body", "hands", "legs", "feet")
_SENTINELS: dict[str, tuple[str, ...]] = {
    "runtime": (
        "runtime/python/python.exe",
        "runtime/python/python312._pth",
        "runtime/site-packages/torch/__init__.py",
    ),
    "bge_m3": (
        "models/BAAI--bge-m3/model.safetensors",
        "models/BAAI--bge-m3/tokenizer.json",
    ),
    "vision": (
        "models/facebook--dinov3-vitb16-pretrain-lvd1689m/config.json",
        "models/usyd-community--vitpose-base-simple/config.json",
    ),
    "index": tuple(f"data/gear_index/{s}/emb_dinov3.npz" for s in _SLOTS),
}


def missing_assets(root: Path) -> list[str]:
    """按哨兵文件检查本地缺失的资源分包（保持固定安装顺序）。"""
    missing: list[str] = []
    for key in ASSET_ORDER:
        if any(not (root / rel).is_file() for rel in _SENTINELS[key]):
            missing.append(key)
    return missing


def ensure_root_writable(root: Path) -> tuple[bool, str]:
    """探测程序目录是否可写，避免解压在 Program Files 等只读目录时下载失败。"""
    cache_dir = root / "cache"
    probe = cache_dir / ".write_probe.tmp"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True, ""
    except OSError as exc:
        return False, f"程序所在目录不可写：{root}\n请将文件夹移动到桌面、D 盘等普通目录后再运行（{exc}）。"


def download_dir(root: Path) -> Path:
    """返回与程序同盘的临时下载目录，避免占满系统 C 盘。"""
    d = root / "cache" / "downloads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch_bootstrap_manifest(update_url: str, timeout: int = 15) -> dict[str, Any]:
    """从更新清单 URL 获取 version.json 并校验包含 bootstrap 分包信息。"""
    url = str(update_url or "").strip()
    if not url or url.lower() in {"off", "none"}:
        raise ValueError("当前自动更新未启用，无法在线拉取离线资源。")
    req = urllib.request.Request(url, headers={"User-Agent": "FF14GlamourID-Bootstrap/1.0"})
    resp, _ = open_url_prefer_direct(req, timeout=timeout)
    with resp:
        data = json.loads(resp.read().decode("utf-8"))
    boot = data.get("bootstrap")
    if not isinstance(boot, dict) or not boot:
        raise ValueError("远端清单缺少 bootstrap 分包节点，请确认发布包已完整上传。")
    return data


def _atomic_swap_dir(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    bak = dst_dir.with_name(f"{dst_dir.name}.bak")
    if bak.exists():
        shutil.rmtree(bak, ignore_errors=True)
    had_old = dst_dir.exists()
    if had_old:
        os.replace(dst_dir, bak)
    try:
        os.replace(src_dir, dst_dir)
    except Exception:
        if had_old and bak.exists() and not dst_dir.exists():
            os.replace(bak, dst_dir)
        raise
    if bak.exists():
        shutil.rmtree(bak, ignore_errors=True)


def _resolve_single_root(extracted: Path, expected_name: str, marker_rel: str) -> Path:
    if (extracted / marker_rel).exists():
        return extracted
    named = extracted / expected_name
    if (named / marker_rel).exists():
        return named
    subs = [p for p in extracted.iterdir() if p.is_dir()]
    if len(subs) == 1 and (subs[0] / marker_rel).exists():
        return subs[0]
    raise ValueError(f"资源包结构无效：未找到 {marker_rel}")


def _install_vision(zip_path: Path, models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="vision_stage_", dir=str(models_dir)))
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(stage)
        src_root = stage
        if len(list(stage.iterdir())) == 1 and next(stage.iterdir()).name == "models":
            src_root = next(stage.iterdir())
        subs = [p for p in src_root.iterdir() if p.is_dir()]
        if not subs:
            raise ValueError("视觉模型包结构无效：未找到模型子目录。")
        for sub in subs:
            _atomic_swap_dir(sub, models_dir / sub.name)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def install_bootstrap_asset(key: str, zip_path: Path, root: Path, index_version: str = "") -> None:
    """将校验通过的分包 zip 解压并原子安装到便携版目录。"""
    if key == "index":
        apply_index_update(zip_path, root / "data" / "gear_index", index_version)
        return
    if key == "vision":
        _install_vision(zip_path, root / "models")
        return
    if key == "runtime":
        parent, dst, expected, marker = root, root / "runtime", "runtime", "python/python.exe"
    elif key == "bge_m3":
        parent, dst, expected, marker = root / "models", root / "models" / "BAAI--bge-m3", "BAAI--bge-m3", "model.safetensors"
    else:
        raise ValueError(f"未知的资源分包标识：{key}")

    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f"{key}_stage_", dir=str(parent)))
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(stage)
        src = _resolve_single_root(stage, expected, marker)
        _atomic_swap_dir(src, dst)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
