"""基于预导出 eqp_meta.json 的纯 JSON 跨槽位遮挡与冲突联动规则（零 sqpack/Blender 依赖）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EQP_NO_SHOW_MAP = {
    "dwn": "no_show_foot",
}
TOP_NO_SHOW_MAP = {
    "dwn": "no_show_leg",
    "glv": "no_show_hand",
    "met": "no_show_head",
}
SLOT_CN = {"dwn": "下装", "glv": "手部装备", "met": "头饰", "sho": "鞋靴", "top": "上衣"}


def _empty_effect() -> dict[str, Any]:
    return {
        "active": False,
        "region_scale": {},
        "suppress_regions": set(),
        "channel_scale": {},
        "hint": "",
        "tags": [],
    }


def load_eqp_meta(index_dir: Path) -> dict[str, dict[str, Any]]:
    """安全加载索引目录下的 eqp_meta.json；不存在时返回空字典以兼容旧索引/单测。"""
    path = index_dir / "eqp_meta.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def get_group_eqp_meta(index_dir: Path, group_key: str) -> dict[str, Any] | None:
    """读取单个装备组的 EQP 元数据。"""
    if not group_key:
        return None
    return load_eqp_meta(index_dir).get(group_key)


def check_slot_occupied(prior_meta: dict[str, Any] | None, target_eqp_slot: str) -> str | None:
    """检查目标槽位是否被前置槽位（通常为 top/dwn）通过 EquipSlotCategory 或 EQP 硬性占用/隐藏。"""
    if not prior_meta:
        return None
    target_name = SLOT_CN.get(target_eqp_slot, target_eqp_slot)
    if target_eqp_slot in (prior_meta.get("occupies_extra_slots") or []):
        return f"该{target_name}由前置连体装备直接占用，游戏内无法独立显示"
    flags = prior_meta.get("flags") or {}
    top_flag = TOP_NO_SHOW_MAP.get(target_eqp_slot)
    if top_flag and flags.get(top_flag):
        return f"前置上衣的 EQP 标志（{top_flag}）会隐藏{target_name}，画面中无法独立辨识"
    if target_eqp_slot == "sho" and flags.get(EQP_NO_SHOW_MAP["dwn"]):
        return f"前置下装的 EQP 标志（no_show_foot）会隐藏{target_name}，画面中无法独立辨识"
    return None


def _sleeve_text(body_desc: dict[str, Any] | None) -> str:
    if not body_desc:
        return ""
    reg = (body_desc.get("regions") or {}).get("sleeves") or {}
    feats = " ".join(str(x) for x in (reg.get("features") or []))
    return f"{reg.get('style', '')} {feats}"


def body_to_hands_effects(body_meta: dict[str, Any] | None, body_desc: dict[str, Any] | None = None) -> dict[str, Any]:
    """根据 BODY EQP（top → glv）与袖型描述生成 HANDS 检索缩放与提示。"""
    flags = (body_meta or {}).get("flags") or {}
    hides_glv = set(((body_meta or {}).get("hides") or {}).get("glv") or [])
    if flags.get("hide_long_gloves") or flags.get("hide_mid_gloves") or "atr_arm" in hides_glv:
        return {
            "active": True,
            "region_scale": {"forearm_guard": 0.0},
            "suppress_regions": set(),
            "channel_scale": {},
            "hint": "上衣长袖/宽袖会遮挡手套前臂（atr_arm），请仅比手腕、手背、指节与手指",
            "tags": ["top_hides_glv_arm"],
        }
    if flags.get("hide_short_gloves") or flags.get("hide_glove_cuffs"):
        return {
            "active": True,
            "region_scale": {"forearm_guard": 0.0, "cuff_wrist": 0.5},
            "suppress_regions": set(),
            "channel_scale": {},
            "hint": "上衣袖口可能遮挡手套腕口与前臂，优先比手背、手指与露出的腕饰",
            "tags": ["top_hides_glv_cuff"],
        }
    stxt = _sleeve_text(body_desc)
    if any(k in stxt for k in ("长袖", "喇叭袖", "宽袖")):
        return {
            "active": True,
            "region_scale": {"forearm_guard": 0.25},
            "suppress_regions": set(),
            "channel_scale": {},
            "hint": "上衣为长袖/宽袖，手套前臂可能被遮盖，请优先比对露出的手腕与手背手指",
            "tags": ["top_long_sleeve_soft"],
        }
    return _empty_effect()


def hands_to_body_effects(hands_meta: dict[str, Any] | None) -> dict[str, Any]:
    """根据 HANDS EQP（glv → top）生成反向吃袖冲突提示（79 卡消融证明粗排清零会降 @1/MRR，故仅留提示不改权重）。"""
    if not hands_meta:
        return _empty_effect()
    hides_top = set((hands_meta.get("hides") or {}).get("top") or [])
    if "atr_ude" in hides_top:
        return {
            "active": True,
            "coarse_reweight": False,
            "region_scale": {},
            "suppress_regions": set(),
            "channel_scale": {},
            "hint": "手部装备为过肘长手套/长护臂，游戏中会隐藏上衣整条袖子（atr_ude/atr_hij），请彻底忽略袖长与袖口差异，仅比对躯干、领口、肩部与下摆",
            "tags": ["glv_hides_top_elbow"],
        }
    if "atr_hij" in hides_top:
        return {
            "active": True,
            "coarse_reweight": False,
            "region_scale": {},
            "suppress_regions": set(),
            "channel_scale": {},
            "hint": "手部装备为前臂护手，会隐藏上衣小臂袖口（atr_hij），请忽略袖口与小臂袖管差异，重点比对躯干、领口与肩部",
            "tags": ["glv_hides_top_forearm"],
        }
    return _empty_effect()


def body_to_feet_effects(body_meta: dict[str, Any] | None, body_desc: dict[str, Any] | None = None) -> dict[str, Any]:
    """根据 BODY EQP（hide_thighs/atr_mom）与衣长判定真及踝长裙/长袍遮挡（避免误命中膝长外套）。"""
    flags = (body_meta or {}).get("flags") or {}
    hides_dwn = set(((body_meta or {}).get("hides") or {}).get("dwn") or [])
    front_len = str((body_desc or {}).get("front_length") or "")
    if (flags.get("hide_thighs") or "atr_mom" in hides_dwn) and front_len == "及踝":
        return {
            "active": True,
            "region_scale": {"shaft_calf": 0.3, "cuff_knee": 0.15},
            "suppress_regions": set(),
            "channel_scale": {},
            "hint": "上衣为及踝长裙/长袍，会遮挡靴筒上部与膝部，请优先比对露出的鞋头、鞋面、脚背与鞋跟",
            "tags": ["top_ankle_covers_boot"],
        }
    return _empty_effect()


def body_feet_to_legs_effects(
    body_meta: dict[str, Any] | None,
    body_desc: dict[str, Any] | None,
    feet_meta: dict[str, Any] | None,
    feet_desc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """融合 BODY（top → dwn）与 FEET（sho → dwn）双先验 EQP 规则生成 LEGS 检索缩放与提示。"""
    _ = (body_desc, feet_desc)
    rscale: dict[str, float] = {}
    suppress: set[str] = set()
    hints: list[str] = []
    tags: list[str] = []

    top_hides = set(((body_meta or {}).get("hides") or {}).get("dwn") or [])
    if "atr_kod" in top_hides:
        rscale["waist_hip"] = 0.3
        tags.append("top_hides_dwn_waist")
    if "atr_mom" in top_hides:
        rscale["waist_hip"] = min(rscale.get("waist_hip", 1.0), 0.2)
        rscale["thigh"] = 0.5
        tags.append("top_hides_dwn_thigh")
        hints.append("上衣 EQP 会隐藏下装腰部与大腿上部（atr_mom/atr_kod），请优先比对露出的下摆、裙褶/裤腿与袜层")

    sho_hides = set(((feet_meta or {}).get("hides") or {}).get("dwn") or [])
    if "atr_hiz" in sho_hides:
        rscale["calf_hem"] = 0.0
        rscale["knee"] = 0.0
        suppress.update({"calf_hem", "knee"})
        tags.append("sho_hides_dwn_knee")
        hints.append("鞋靴为过膝/及膝长靴（隐藏裤子膝部与小腿 atr_hiz/atr_sne），小腿与膝部被长靴完全覆盖，请勿把靴筒当裤腿，仅比对大腿、裙摆/短裤、袜层与腰胯（仅说明小腿/膝部被靴子遮挡，只要大腿、短裤、裙摆或袜层任意部分可见就不得判为 fully_occluded）")
    elif "atr_sne" in sho_hides:
        rscale["calf_hem"] = 0.0
        suppress.add("calf_hem")
        tags.append("sho_hides_dwn_calf")
        hints.append("鞋靴为中/短筒靴（隐藏裤子小腿 atr_sne），裤脚小腿段被靴筒覆盖，请勿将靴筒误判为裤脚，重点比对大腿、膝部以上廓形与袜层（仅说明小腿/膝部被靴子遮挡，只要大腿、短裤、裙摆或袜层任意部分可见就不得判为 fully_occluded）")

    return {
        "active": bool(tags),
        "region_scale": rscale,
        "suppress_regions": suppress,
        "channel_scale": {},
        "hint": "；".join(hints),
        "tags": tags,
    }


def legs_to_feet_effects(legs_meta: dict[str, Any] | None, legs_desc: dict[str, Any] | None = None) -> dict[str, Any]:
    """根据 LEGS EQP（dwn → sho）与裤裙长度判定是否触发反向遮挡靴筒/护膝。"""
    flags = (legs_meta or {}).get("flags") or {}
    hides_sho = set(((legs_meta or {}).get("hides") or {}).get("sho") or [])
    hem = str((legs_desc or {}).get("hem_length") or "")
    form = str((legs_desc or {}).get("garment_form") or "")
    long_cover = hem == "及踝" and form in {"长裤", "中长裙", "裙裤或袴"}
    if flags.get("hide_half_boot") or flags.get("hide_knee_pads") or "atr_sh_b" in hides_sho or "atr_kpd" in hides_sho or long_cover:
        return {
            "active": True,
            "region_scale": {"shaft_calf": 0.15, "cuff_knee": 0.0},
            "suppress_regions": set(),
            "channel_scale": {},
            "hint": "下装长裤/长裙在引擎中会隐藏靴筒与护膝（atr_sh_b/atr_kpd），请忽略靴筒高低差异，仅比对鞋头、鞋面、脚背与鞋跟",
            "tags": ["dwn_hides_sho_shaft"],
        }
    if (flags.get("hide_short_boot") or "atr_sh_a" in hides_sho) and hem in {"及踝", "小腿中段"}:
        return {
            "active": True,
            "region_scale": {"shaft_calf": 0.3, "cuff_knee": 0.15},
            "suppress_regions": set(),
            "channel_scale": {},
            "hint": "下装裤脚/裙摆可能盖住短靴靴口（atr_sh_a），优先比对鞋头、鞋面、脚背与鞋跟",
            "tags": ["dwn_hides_sho_cuff"],
        }
    return _empty_effect()


def merge_effects(*effects: dict[str, Any] | None) -> dict[str, Any]:
    """合并多份 EQP 冲突效果（缩放取最小值、抑制集合取并集、提示去重拼接）。"""
    out = _empty_effect()
    hints: list[str] = []
    tags: list[str] = []
    for eff in effects:
        if not eff:
            continue
        if eff.get("active"):
            out["active"] = True
        for k, v in (eff.get("region_scale") or {}).items():
            out["region_scale"][k] = min(out["region_scale"].get(k, 1.0), float(v))
        out["suppress_regions"].update(eff.get("suppress_regions") or set())
        for k, v in (eff.get("channel_scale") or {}).items():
            out["channel_scale"][k] = float(v)
        h = str(eff.get("hint") or "").strip()
        if h and h not in hints:
            hints.append(h)
        for t in (eff.get("tags") or []):
            if t not in tags:
                tags.append(t)
    out["hint"] = "；".join(hints)
    out["tags"] = tags
    return out
