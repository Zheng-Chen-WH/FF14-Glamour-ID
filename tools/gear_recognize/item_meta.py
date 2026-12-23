"""装备元数据纯标准库辅助：加载 item_meta.json（可交易/可制作集合）并计算条目与组级标签。"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, float], tuple[set[int], set[int]]] = {}


def load_item_meta(index_root: Path) -> tuple[set[int], set[int]]:
    """按 (绝对路径, 修改时间) 缓存读取 item_meta.json；缺失或损坏时优雅返回空集合。"""
    meta_path = index_root / "item_meta.json"
    if not meta_path.is_file():
        return set(), set()
    try:
        resolved = str(meta_path.resolve())
        mtime = meta_path.stat().st_mtime
    except OSError:
        return set(), set()
    key = (resolved, mtime)
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        marketable = {int(x) for x in (data.get("marketable") or [])}
        craftable = {int(x) for x in (data.get("craftable") or [])}
    except (OSError, ValueError, TypeError):
        return set(), set()
    result = (marketable, craftable)
    with _CACHE_LOCK:
        _CACHE.clear()
        _CACHE[key] = result
    return result


def read_item_meta_version(index_root: Path) -> str:
    """读取 item_meta.json 中记录的版本号；不存在返回空串。"""
    meta_path = index_root / "item_meta.json"
    if not meta_path.is_file():
        return ""
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return str(data.get("version") or "").strip()
    except (OSError, ValueError):
        return ""


def item_flags(
    item_id: int,
    dye_count: int,
    marketable: set[int],
    craftable: set[int],
) -> dict[str, Any]:
    """返回单件装备的可交易/可制作/可染色状态字典。"""
    iid = int(item_id)
    dc = int(dye_count or 0)
    return {
        "marketable": iid in marketable,
        "craftable": iid in craftable,
        "dyeable": dc > 0,
        "dye_count": dc,
    }


def annotate_group_flags(
    aliases: list[dict[str, Any]],
    marketable: set[int],
    craftable: set[int],
) -> dict[str, bool]:
    """计算模型组级聚合标签：组内是否存在任意可交易/可制作别名。"""
    return {
        "group_marketable": any(int(a.get("item_id") or 0) in marketable for a in aliases),
        "group_craftable": any(int(a.get("item_id") or 0) in craftable for a in aliases),
    }


def clear_cache() -> None:
    """清空元数据内存缓存（供测试调用）。"""
    with _CACHE_LOCK:
        _CACHE.clear()
