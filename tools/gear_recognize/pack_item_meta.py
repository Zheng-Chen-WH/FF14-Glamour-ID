"""构建期脚本：从 market.db（或 items.csv/recipes.csv 回退）生成 data/gear_index/item_meta.json 与 version.json。"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLOTS = ("head", "body", "hands", "legs", "feet")
DEFAULT_VERSION = "7.4-v5"


def collect_index_item_ids(index_root: Path) -> set[int]:
    """扫描五部位 groups.json 收集全部唯一 item_id。"""
    ids: set[int] = set()
    for slot in SLOTS:
        gpath = index_root / slot / "groups.json"
        if not gpath.is_file():
            continue
        groups = json.loads(gpath.read_text(encoding="utf-8"))
        for grp in groups:
            for alias in grp.get("aliases") or []:
                ids.add(int(alias["item_id"]))
    return ids


def _load_flags_from_db(db_path: Path) -> tuple[set[int], set[int]]:
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        marketable = {int(r[0]) for r in cur.execute("SELECT id FROM items WHERE marketable=1")}
        craftable = {int(r[0]) for r in cur.execute("SELECT item_id FROM recipes")}
        return marketable, craftable
    finally:
        con.close()


def _load_flags_from_csv(items_csv: Path, recipes_csv: Path) -> tuple[set[int], set[int]]:
    marketable: set[int] = set()
    if items_csv.is_file():
        with items_csv.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            header = next(reader, None) or []
            next(reader, None)
            idx_cat = header.index("ItemSearchCategory") if "ItemSearchCategory" in header else 17
            for row in reader:
                if len(row) <= idx_cat or not row[0].isdigit():
                    continue
                if row[idx_cat].strip() not in ("", "0"):
                    marketable.add(int(row[0]))
    craftable: set[int] = set()
    if recipes_csv.is_file():
        with recipes_csv.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)
            header = next(reader, None) or []
            next(reader, None)
            idx_res = header.index("Item{Result}") if "Item{Result}" in header else 5
            for row in reader:
                if len(row) <= idx_res or not row[idx_res].isdigit():
                    continue
                val = int(row[idx_res])
                if val > 0:
                    craftable.add(val)
    return marketable, craftable


def build_item_meta(
    index_root: Path,
    version: str = DEFAULT_VERSION,
    db_path: Path | None = None,
    items_csv: Path | None = None,
    recipes_csv: Path | None = None,
) -> dict[str, int]:
    """生成轻量 item_meta.json 与 version.json，返回统计信息。"""
    item_ids = collect_index_item_ids(index_root)
    if not item_ids:
        raise RuntimeError(f"未在 {index_root} 下找到任何装备 item_id。")
    db_file = db_path or (ROOT / "data" / "market.db")
    if db_file.is_file():
        mk_all, cr_all = _load_flags_from_db(db_file)
    else:
        mk_all, cr_all = _load_flags_from_csv(
            items_csv or (ROOT / "data" / "items.csv"),
            recipes_csv or (ROOT / "data" / "recipes.csv"),
        )
    marketable = sorted(item_ids & mk_all)
    craftable = sorted(item_ids & cr_all)
    payload = {
        "version": version,
        "item_count": len(item_ids),
        "marketable": marketable,
        "craftable": craftable,
    }
    (index_root / "item_meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    (index_root / "version.json").write_text(
        json.dumps({"index_version": version}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "item_count": len(item_ids),
        "marketable": len(marketable),
        "craftable": len(craftable),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 gear_index/item_meta.json 与 version.json")
    ap.add_argument("--index-dir", default=str(ROOT / "data" / "gear_index"))
    ap.add_argument("--version", default=DEFAULT_VERSION)
    ap.add_argument("--db", default="")
    args = ap.parse_args()
    stats = build_item_meta(
        Path(args.index_dir),
        version=args.version,
        db_path=Path(args.db) if args.db else None,
    )
    print(json.dumps({"ok": True, "version": args.version, **stats}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
