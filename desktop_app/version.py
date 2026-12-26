"""应用版本、默认接口常量、数据目录解析与内置引擎同步。"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

APP_NAME = "鉴别吧鲶鱼精"
EXE_NAME = "鉴别吧鲶鱼精.exe"
APP_VERSION = "1.0.2"
INDEX_VERSION_DEFAULT = "7.4-v5"
DEFAULT_API_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
TOPUP_URL = "https://platform.deepseek.com/"
DEFAULT_MODELSCOPE_REPO = "Dendrobiumnobile/ff14-glamour-id-releases"
DEFAULT_UPDATE_URL = f"https://www.modelscope.cn/datasets/{DEFAULT_MODELSCOPE_REPO}/resolve/master/version.json"
CONFIG_DIR_NAME = "FF14GlamourID"
GITHUB_REPO_URL = "https://github.com/Zheng-Chen-WH/FF14-Glamour-ID"


def app_root() -> Path:
    """返回可执行文件所在目录（frozen 态）或仓库根目录（源码态）。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def bundle_dir() -> Path:
    """返回 PyInstaller 单文件临时解包目录（_MEIPASS）或仓库根目录。"""
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        return Path(meipass)
    return Path(__file__).resolve().parents[1]


def default_local_data_dir() -> Path:
    """返回单文件 EXE 默认离线数据目录（%LOCALAPPDATA%\\FF14GlamourID）。"""
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return Path(local_app) / CONFIG_DIR_NAME
    return Path.home() / f".{CONFIG_DIR_NAME.lower()}"


def resolve_data_root(cfg: dict[str, Any] | None = None) -> Path:
    """按优先级解析离线资源根目录：环境变量 > 配置 > 同级绿色目录 > 源码根 > LocalAppData。"""
    env_dir = os.environ.get("FF14_GLAMOUR_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if cfg:
        cfg_dir = str(cfg.get("data_dir") or "").strip()
        if cfg_dir:
            return Path(cfg_dir)
    exe_dir = app_root()
    if (
        (exe_dir / "runtime" / "python" / "python.exe").is_file()
        or (exe_dir / "data" / "gear_index").is_dir()
        or (exe_dir / "portable.flag").is_file()
    ):
        return exe_dir
    if not getattr(sys, "frozen", False):
        return exe_dir
    return default_local_data_dir()


def ensure_engine_synced(data_root: Path, src_engine: Path | None = None) -> bool:
    """将单文件内置 bundled_engine 同步到 data_root/engine（按版本标记按需刷新）。"""
    src = src_engine if src_engine is not None else (bundle_dir() / "bundled_engine")
    if not src.is_dir():
        return False
    dst = data_root / "engine"
    marker = dst / ".app_version"
    if marker.is_file() and (dst / "worker.py").is_file():
        try:
            if marker.read_text(encoding="utf-8").strip() == APP_VERSION:
                return False
        except OSError:
            pass
    tmp = data_root / "engine.__sync_tmp"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    data_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    (tmp / ".app_version").write_text(APP_VERSION, encoding="utf-8")
    bak = data_root / "engine.__bak"
    if bak.exists():
        shutil.rmtree(bak, ignore_errors=True)
    had_old = dst.exists()
    if had_old:
        os.replace(dst, bak)
    try:
        os.replace(tmp, dst)
    except Exception:
        if had_old and bak.exists() and not dst.exists():
            os.replace(bak, dst)
        raise
    if bak.exists():
        shutil.rmtree(bak, ignore_errors=True)
    return True


def local_index_version(root: Path | None = None) -> str:
    """读取本地数据索引目录中的 version.json；缺失时回退默认版本字符串。"""
    base = root or resolve_data_root()
    ver_file = base / "data" / "gear_index" / "version.json"
    if not ver_file.is_file():
        return INDEX_VERSION_DEFAULT
    try:
        data = json.loads(ver_file.read_text(encoding="utf-8"))
        return str(data.get("index_version") or data.get("version") or INDEX_VERSION_DEFAULT).strip()
    except (OSError, ValueError):
        return INDEX_VERSION_DEFAULT


def load_theme_qss(theme: str = "dark", data_root: Path | None = None) -> str:
    """按 theme（dark/light）加载对应 QSS；frozen 态优先读取内置资源防止磁盘旧文件覆盖。"""
    fname = "theme_light.qss" if str(theme or "").strip().lower() == "light" else "theme.qss"
    if getattr(sys, "frozen", False):
        candidates = [bundle_dir() / fname, app_root() / fname]
    else:
        candidates = [app_root() / fname]
    if data_root is not None:
        candidates.append(Path(data_root) / fname)
    candidates.extend([
        bundle_dir() / fname,
        Path(__file__).resolve().parent / fname,
    ])
    for p in candidates:
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return ""
