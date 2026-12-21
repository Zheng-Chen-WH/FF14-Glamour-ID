"""离线导出 5 个识别部位的 EQP 跨槽位遮挡元数据并修复 groups.json 中的 occupies_extra_slots 列偏移。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gear_render import eqp, extract_item, vfs  # noqa: E402

SLOT_MAP: dict[str, str] = {
    "body": "top",
    "legs": "dwn",
    "feet": "sho",
    "head": "met",
    "hands": "glv",
}


def _load_item_categories(dump_dir: Path) -> dict[int, int]:
    """从 Item.csv 读取 item_id -> EquipSlotCategory id。"""
    out: dict[int, int] = {}
    with (dump_dir / "Item.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            out[int(row["id"])] = int(row.get("col17") or 0)
    return out


def _slot_flags(eqp_bytes: bytes, eqp_slot: str, sid: int) -> dict[str, bool]:
    """提取与跨槽位冲突判定相关的 EQP 布尔标志位。"""
    e = eqp.entry_bytes(eqp_bytes, sid)
    if eqp_slot == "top":
        enabled = eqp.bit(e, eqp.BODY_ENABLED)
        return {
            "hide_waist": eqp.bit(e, eqp.BODY_HIDE_WAIST),
            "hide_thighs": eqp.bit(e, eqp.BODY_HIDE_THIGHS),
            "hide_short_gloves": eqp.bit(e, eqp.BODY_HIDE_SHORT_GLOVES),
            "hide_glove_cuffs": eqp.bit(e, eqp.BODY_HIDE_GLOVE_CUFFS),
            "hide_mid_gloves": eqp.bit(e, eqp.BODY_HIDE_MID_GLOVES),
            "hide_long_gloves": eqp.bit(e, eqp.BODY_HIDE_LONG_GLOVES),
            "no_show_leg": enabled and not eqp.bit(e, eqp.BODY_SHOW_LEG),
            "no_show_hand": enabled and not eqp.bit(e, eqp.BODY_SHOW_HAND),
            "no_show_head": enabled and not eqp.bit(e, eqp.BODY_SHOW_HEAD),
        }
    if eqp_slot == "glv":
        return {
            "hide_elbow": eqp.bit(e, eqp.HAND_HIDE_ELBOW),
            "hide_forearm": eqp.bit(e, eqp.HAND_HIDE_FOREARM),
        }
    if eqp_slot == "dwn":
        enabled = eqp.bit(e, eqp.LEGS_ENABLED)
        return {
            "hide_knee_pads": eqp.bit(e, eqp.LEG_HIDE_KNEE_PADS),
            "hide_short_boot": eqp.bit(e, eqp.LEG_HIDE_SHORT_BOOT),
            "hide_half_boot": eqp.bit(e, eqp.LEG_HIDE_HALF_BOOT),
            "no_show_foot": enabled and not eqp.bit(e, eqp.LEGS_SHOW_FOOT),
        }
    if eqp_slot == "sho":
        return {
            "hide_knee": eqp.bit(e, eqp.FOOT_HIDE_KNEE),
            "hide_calf": eqp.bit(e, eqp.FOOT_HIDE_CALF),
            "hide_ankle": eqp.bit(e, eqp.FOOT_HIDE_ANKLE),
        }
    return {
        "hide_neck": eqp.bit(e, eqp.HEAD_HIDE_NECK),
        "hide_hair": eqp.bit(e, eqp.HEAD_HIDE_HAIR),
        "hide_scalp": eqp.bit(e, eqp.HEAD_HIDE_SCALP),
    }


def _pack_one_slot(
    index_root: Path,
    slot: str,
    eqp_slot: str,
    dump_dir: Path,
    eqp_bytes: bytes,
    item_cat: dict[int, int],
    cat_cache: dict[int, tuple[str, list[str]]],
) -> dict[str, Any]:
    """修复单个部位 groups.json 的 occupies_extra_slots 并写出 eqp_meta.json。"""
    slot_dir = index_root / slot
    groups_path = slot_dir / "groups.json"
    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    meta: dict[str, dict[str, Any]] = {}
    fixed_aliases = 0
    for grp in groups:
        sid = int(grp["sid"])
        group_key = "e%04d_m%03x" % (sid, int(grp["mask"]))
        group_extras: set[str] = set()
        for alias in grp.get("aliases", []):
            cid = item_cat.get(int(alias["item_id"]), 0)
            if cid not in cat_cache:
                cat_cache[cid] = extract_item.equip_slots_of(dump_dir, cid)
            primary, covered = cat_cache[cid]
            extras = sorted(s for s in covered if s and s != primary)
            if alias.get("occupies_extra_slots") != extras:
                alias["occupies_extra_slots"] = extras
                fixed_aliases += 1
            group_extras.update(extras)
        hides_raw = eqp.slot_hide_attrs(eqp_bytes, {eqp_slot: sid})
        hides = {k: sorted(v) for k, v in hides_raw.items() if v}
        meta[group_key] = {
            "sid": sid,
            "occupies_extra_slots": sorted(group_extras),
            "hides": hides,
            "flags": _slot_flags(eqp_bytes, eqp_slot, sid),
        }

    groups_path.write_text(json.dumps(groups, ensure_ascii=False, indent=1), encoding="utf-8")
    meta_path = slot_dir / "eqp_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return {
        "slot": slot,
        "groups": len(meta),
        "fixed_aliases": fixed_aliases,
        "extra_groups": sum(1 for v in meta.values() if v["occupies_extra_slots"]),
        "hides_groups": sum(1 for v in meta.values() if v["hides"]),
    }


def build_all_eqp_meta(index_root: Path | None = None) -> list[dict[str, Any]]:
    """批量构建 5 个部位的 eqp_meta.json 并修复 groups.json。"""
    root = index_root or (ROOT / "data" / "gear_index")
    dump_dir = vfs.resolve_dump(None)
    eqp_bytes = vfs.read_bytes(eqp.EQP_PATH)
    if not eqp_bytes:
        raise RuntimeError(f"无法读取 EQP 文件：{eqp.EQP_PATH}")
    item_cat = _load_item_categories(dump_dir)
    cat_cache: dict[int, tuple[str, list[str]]] = {}
    return [
        _pack_one_slot(root, slot, eqp_slot, dump_dir, eqp_bytes, item_cat, cat_cache)
        for slot, eqp_slot in SLOT_MAP.items()
    ]


def main() -> int:
    stats = build_all_eqp_meta()
    print(json.dumps({"ok": True, "stats": stats}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
