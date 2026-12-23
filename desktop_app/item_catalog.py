"""纯标准库装备名索引：直接读取 groups.json 与 item_meta.json，支持 1 字及多字段空格匹配。"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

SLOTS = ("head", "body", "hands", "legs", "feet")
SLOT_NAMES = {"head": "头部", "body": "上衣", "hands": "手部", "legs": "下装", "feet": "鞋靴"}


def _group_key(g: dict[str, Any]) -> str:
    return f"e{int(g['sid']):04d}_m{int(g['mask']):03x}"


class ItemCatalog:
    """轻量内存装备目录（不依赖 numpy/PIL/torch，无需等待常驻引擎预热）。"""

    def __init__(self, index_root: Path) -> None:
        self._root = Path(index_root)
        self._lock = threading.Lock()
        self._loaded = False
        self._entries: list[dict[str, Any]] = []

    def set_root(self, index_root: Path) -> None:
        with self._lock:
            self._root = Path(index_root)
            self._loaded = False
            self._entries = []

    def load(self) -> int:
        """从五部位 groups.json 与 item_meta.json 加载条目（线程安全，幂等）。"""
        with self._lock:
            if self._loaded:
                return len(self._entries)
            root = self._root
        marketable, craftable = self._read_item_meta(root)
        entries: list[dict[str, Any]] = []
        seen: set[int] = set()
        for slot in SLOTS:
            gpath = root / slot / "groups.json"
            if not gpath.is_file():
                continue
            try:
                groups = json.loads(gpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for grp in groups:
                gk = _group_key(grp)
                variants = grp.get("variants") or []
                vid = str(variants[0]) if variants else ""
                aliases = grp.get("aliases") or []
                same_cnt = max(0, len(aliases) - 1)
                for a in aliases:
                    iid = int(a.get("item_id") or 0)
                    if iid <= 0 or iid in seen:
                        continue
                    seen.add(iid)
                    name = str(a.get("name") or "").strip()
                    if not name:
                        continue
                    dc = int(a.get("dye_count") or 0)
                    entries.append({
                        "item_id": iid,
                        "name": name,
                        "name_low": name.lower(),
                        "slot": slot,
                        "slot_label": SLOT_NAMES[slot],
                        "group_key": gk,
                        "variant_id": vid,
                        "gender_lock": str(a.get("gender_lock") or "none"),
                        "dye_count": dc,
                        "dyeable": dc > 0,
                        "marketable": iid in marketable,
                        "craftable": iid in craftable,
                        "same_model_count": same_cnt,
                    })
        with self._lock:
            if self._root == root:
                self._entries = entries
                self._loaded = True
            return len(self._entries)

    @staticmethod
    def _read_item_meta(root: Path) -> tuple[set[int], set[int]]:
        meta_path = root / "item_meta.json"
        if not meta_path.is_file():
            return set(), set()
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            mk = {int(x) for x in (data.get("marketable") or [])}
            cr = {int(x) for x in (data.get("craftable") or [])}
            return mk, cr
        except (OSError, ValueError, TypeError):
            return set(), set()

    def search(self, query: str, slot: str = "all", limit: int = 20) -> list[dict[str, Any]]:
        """按 1 字起或空格多字段 AND 匹配装备名，按 精确>前缀>连续子串>多词包含 排序。"""
        q = str(query or "").strip().lower()
        if not q:
            return []
        self.load()
        tokens = [t for t in q.split() if t]
        slot_key = str(slot or "all").strip().lower()
        filter_slot = slot_key in SLOTS
        ranked: list[tuple[int, int, int, dict[str, Any]]] = []
        with self._lock:
            snapshot = self._entries
        for e in snapshot:
            if filter_slot and e["slot"] != slot_key:
                continue
            nl = e["name_low"]
            if nl == q:
                tier = 0
            elif nl.startswith(q):
                tier = 1
            elif q in nl:
                tier = 2
            elif len(tokens) > 1 and all(t in nl for t in tokens):
                tier = 3
            else:
                continue
            ranked.append((tier, len(nl), e["item_id"], e))
        ranked.sort(key=lambda r: (r[0], r[1], r[2]))
        out: list[dict[str, Any]] = []
        for _tier, _ln, _iid, e in ranked[: max(1, int(limit))]:
            out.append({k: v for k, v in e.items() if k != "name_low"})
        return out
