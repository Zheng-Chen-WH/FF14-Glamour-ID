"""桌面端本地维护工具（纯标准库）：报错日志落盘与脱敏滚动、缓存清理、占用统计与安全卸载。"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from .config import config_dir
from .version import CONFIG_DIR_NAME

DEFAULT_KEEP_RECENT = 50
DEFAULT_LOG_MAX_BYTES = 1024 * 1024
_SECRET_RE = re.compile(r"sk-[A-Za-z0-9_-]{8,}")
_LOG_LOCK = threading.Lock()
_HOOK_STATE: dict[str, Any] = {
    "installed": False,
    "root": None,
    "orig_sys": None,
    "orig_thread": None,
}


def mask_secrets(text: str) -> str:
    """将日志文本中的 API Key（sk-...）脱敏，避免泄露密钥。"""
    return _SECRET_RE.sub("sk-***", str(text or ""))


def log_file_path(data_root: Path) -> Path:
    """返回主程序与推理子进程共用的报错日志路径。"""
    return Path(data_root) / "cache" / "app.log"


def paste_cache_dir() -> Path:
    """返回剪贴板粘贴图片临时目录。"""
    return Path(tempfile.gettempdir()) / "ff14_glamour_paste"


def append_log(
    data_root: Path,
    source: str,
    message: str,
    max_bytes: int = DEFAULT_LOG_MAX_BYTES,
) -> Path | None:
    """线程安全地追加一行脱敏日志；超过 max_bytes 时按换行符对齐截断保留后半段。"""
    clean_msg = mask_secrets(message).rstrip("\r\n")
    if not clean_msg:
        return None
    path = log_file_path(data_root)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [{source}] {clean_msg}\n"
    try:
        with _LOG_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file() and max_bytes > 0 and path.stat().st_size > max_bytes:
                raw = path.read_bytes()
                keep = max(1, max_bytes // 2)
                tail = raw[-keep:]
                nl = tail.find(b"\n")
                if nl >= 0 and nl + 1 < len(tail):
                    tail = tail[nl + 1 :]
                path.write_bytes(tail)
            with path.open("a", encoding="utf-8", errors="replace") as fh:
                fh.write(line)
        return path
    except OSError:
        return None


def install_excepthook(data_root: Path) -> None:
    """挂载主线程与后台线程未捕获异常钩子，将 traceback 写入 cache/app.log。"""
    _HOOK_STATE["root"] = Path(data_root)
    if _HOOK_STATE["installed"]:
        return
    _HOOK_STATE["installed"] = True
    _HOOK_STATE["orig_sys"] = sys.excepthook
    _HOOK_STATE["orig_thread"] = threading.excepthook

    def _sys_hook(exc_type: type[BaseException], exc_val: BaseException, exc_tb: Any) -> None:
        root = _HOOK_STATE.get("root")
        if root is not None:
            tb_txt = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
            append_log(root, "crash", tb_txt)
        orig = _HOOK_STATE.get("orig_sys")
        if callable(orig):
            orig(exc_type, exc_val, exc_tb)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        root = _HOOK_STATE.get("root")
        if root is not None and args.exc_type is not None:
            tb_txt = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
            tname = args.thread.name if args.thread is not None else "thread"
            append_log(root, f"thread:{tname}", tb_txt)
        orig = _HOOK_STATE.get("orig_thread")
        if callable(orig):
            orig(args)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook


def _prune_dir_files(target_dir: Path, keep_recent: int) -> tuple[int, int]:
    if not target_dir.is_dir():
        return 0, 0
    files: list[tuple[float, Path]] = []
    try:
        for entry in target_dir.iterdir():
            if not entry.is_file():
                continue
            try:
                files.append((entry.stat().st_mtime, entry))
            except OSError:
                continue
    except OSError:
        return 0, 0
    files.sort(key=lambda item: item[0], reverse=True)
    keep = max(0, int(keep_recent))
    deleted = 0
    freed = 0
    for _mtime, fpath in files[keep:]:
        try:
            sz = fpath.stat().st_size
            fpath.unlink()
            deleted += 1
            freed += sz
        except OSError:
            continue
    return deleted, freed


def prune_caches(
    data_root: Path,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    paste_dir: Path | None = None,
) -> tuple[int, int]:
    """分别保留输出对比图目录与剪贴板临时目录中最新的 keep_recent 个文件。"""
    total_del = 0
    total_freed = 0
    for d in (Path(data_root) / "cache" / "outputs", paste_dir if paste_dir is not None else paste_cache_dir()):
        cnt, freed = _prune_dir_files(d, keep_recent)
        total_del += cnt
        total_freed += freed
    return total_del, total_freed


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                continue
    return total


def _remove_path(path: Path) -> tuple[int, str | None]:
    if not path.exists():
        return 0, None
    sz = _dir_size(path)
    try:
        if path.is_file() or path.is_symlink():
            path.unlink()
        else:
            shutil.rmtree(path)
        return sz, None
    except OSError as exc:
        return 0, f"{path}: {exc}"


def clear_all_caches(data_root: Path, paste_dir: Path | None = None) -> tuple[int, int]:
    """清空全部临时输出图、剪贴板粘贴图与下载/更新暂存目录（保留 app.log）。"""
    root = Path(data_root)
    deleted, freed = prune_caches(root, keep_recent=0, paste_dir=paste_dir)
    cache_root = root / "cache"
    if cache_root.is_dir():
        for entry in list(cache_root.iterdir()):
            name = entry.name.lower()
            if name == "downloads" or name.startswith("update_stage") or name.startswith("idx_stage_"):
                if entry.is_dir():
                    sz = _dir_size(entry)
                    try:
                        shutil.rmtree(entry)
                        deleted += 1
                        freed += sz
                    except OSError:
                        continue
    return deleted, freed


def calc_storage_usage(
    data_root: Path,
    cfg_dir: Path | None = None,
    paste_dir: Path | None = None,
) -> dict[str, int]:
    """分项统计本程序占用的磁盘字节数。"""
    root = Path(data_root)
    cdir = Path(cfg_dir) if cfg_dir is not None else config_dir()
    pdir = Path(paste_dir) if paste_dir is not None else paste_cache_dir()

    runtime = _dir_size(root / "runtime")
    models = _dir_size(root / "models")
    engine = _dir_size(root / "engine")
    index = _dir_size(root / "data" / "gear_index")
    cache = _dir_size(root / "cache") + _dir_size(pdir)

    cfg_files: list[Path] = []
    seen: set[Path] = set()
    for p in (cdir / "config.json", root / "config.json"):
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            cfg_files.append(p)
    config = sum(_dir_size(p) for p in cfg_files)

    total = runtime + models + engine + index + cache + config
    return {
        "runtime": runtime,
        "models": models,
        "engine": engine,
        "index": index,
        "cache": cache,
        "config": config,
        "total": total,
    }


def format_bytes(num_bytes: int) -> str:
    """将字节数格式化为易读字符串。"""
    n = max(0, int(num_bytes))
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} KB"
    if n < 1024 ** 3:
        return f"{n / (1024 ** 2):.1f} MB"
    return f"{n / (1024 ** 3):.2f} GB"


def _remove_if_empty_named(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if directory.name.lower() != CONFIG_DIR_NAME.lower():
        return False
    try:
        if any(directory.iterdir()):
            return False
        directory.rmdir()
        return True
    except OSError:
        return False


def uninstall_local_data(
    data_root: Path,
    cfg_dir: Path | None = None,
    paste_dir: Path | None = None,
) -> dict[str, Any]:
    """仅删除本程序拥有的固定数据目录与配置文件，绝不删除 EXE 或用户其他文件。"""
    root = Path(data_root)
    cdir = Path(cfg_dir) if cfg_dir is not None else config_dir()
    pdir = Path(paste_dir) if paste_dir is not None else paste_cache_dir()

    targets = [
        root / "runtime",
        root / "models",
        root / "engine",
        root / "cache",
        root / "data" / "gear_index",
        cdir / "config.json",
        root / "config.json",
        pdir,
    ]
    seen: set[Path] = set()
    removed: list[str] = []
    errors: list[str] = []
    freed = 0
    for target in targets:
        rt = target.resolve()
        if rt in seen:
            continue
        seen.add(rt)
        if not target.exists():
            continue
        sz, err = _remove_path(target)
        if err:
            errors.append(err)
        else:
            removed.append(str(target))
            freed += sz

    # 若 data 目录仅含 gear_index 且现已空，一并清理
    data_sub = root / "data"
    try:
        if data_sub.is_dir() and not any(data_sub.iterdir()):
            data_sub.rmdir()
            removed.append(str(data_sub))
    except OSError:
        pass

    # 若目录名是 FF14GlamourID 且已完全清空，顺手删掉空目录
    for candidate in (root, cdir):
        if _remove_if_empty_named(candidate):
            removed.append(str(candidate))

    return {"removed_paths": removed, "freed_bytes": freed, "errors": errors}
