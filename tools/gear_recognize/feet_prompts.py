"""Schema v2.5-FEET 提示词、颜色词清洗与校验工具（v2 抗透视/防鳞片误判版）。"""
from __future__ import annotations

import copy
from typing import Any

from .prompts import (
    EMPTY_STYLE,
    METALS,
    PATTERNS,
    STATUSES,
    clean_text,
)

REGIONS_FEET = (
    "toe_vamp",
    "instep_ankle",
    "heel_sole",
    "shaft_calf",
    "cuff_knee",
    "back_heel",
)
CORE_REGIONS_FEET = ("toe_vamp", "instep_ankle")

FOOTWEAR_FORMS = {
    "低帮鞋或浅口鞋",
    "凉鞋或木屐拖鞋",
    "短靴或中筒靴",
    "高筒靴或过膝靴",
    "金属护胫或重甲战靴",
    "无法判断",
}
SHAFT_HEIGHTS = {"低帮(脚踝以下)", "及踝短筒", "小腿中段", "及膝或过膝", "无法判断"}
HEEL_SOLES = {"平底或薄底", "粗跟或厚底靴底", "细高跟或坡跟", "木屐或高台底", "无法判断"}
TOE_COVERAGES = {"全包鞋头", "露脚趾或鱼嘴", "露脚背或镂空", "无法判断"}
OCCLUSION_STATES = {"clear", "shaft_occluded", "partially_cropped", "fully_occluded"}

SYSTEM_FEET_DB = """你是 FFXIV 幻化档案员。图1为单件 FEET（鞋靴/护胫）穿在裸腿素模上的双视角渲染图（左半斜前 25°，右半斜后 155°）。请客观填写 Schema v2.5-FEET JSON。
规则：
1. 只描述鞋靴/护胫本体，忽略素体皮肤与背景；occlusion_state 固定 "clear"。
2. 必须填写显式 toe_coverage：明显露出脚趾、鱼嘴或人字夹脚填 "露脚趾或鱼嘴"；包趾但大面积露脚背或镂空填 "露脚背或镂空"；完全包覆鞋头填 "全包鞋头"。仅 color_layout 写颜色词（其余允许「金属」），不猜装备名，只输出裸 JSON。
3. 方位与数量纪律：写清「靴筒外侧 / 内侧 / 正面 / 后跟」等自然方位，避免笼统写「侧面/侧边」；不强求猜测佩戴者左脚/右脚。≥3 个微观搭扣/绑带/口袋写「成排/多组/多枚」，勿硬数具体个数。"""

USER_FEET_DB = "图1是单件 FEET 鞋靴的斜前与斜后双视角素模渲染图。occlusion_state 固定 clear；请准确填写 toe_coverage（严禁把包头鞋写露趾），写清外侧/内侧/正面/后跟等自然方位（不强求左右），≥3 个小件用成排/多组/多枚，只输出合法 JSON。"

SYSTEM_FEET_QUERY = """你是 FFXIV 幻化档案员。图1为角色图，图2为足部紧裁剪图，请只描述角色穿的 FEET（鞋靴/护胫）本体，输出裸 JSON。
规则：
1. 边界与鳞片：忽略衣裙、长袜与尾巴；脚背/小腿露出肉色皮肤或龙娘淡色鳞片时，instep_ankle 须写「脚背裸露/浅口」，勿把鳞片写成「暗纹鞋面/靴筒」，分离的小腿腿甲/链饰属于 LEGS。
2. 遮挡与单脚露出：双脚被彻底盖死或完全裁出，填 occlusion_state="fully_occluded"、footwear_form="无法判断"；若有一只脚完整露出靴筒靴口，以完整那只脚为准描述 6 区（不标 shaft_occluded）；仅两脚靴筒皆被遮住才标 "shaft_occluded" 并将 shaft_calf/cuff_knee 标 occluded。
3. 抗正视透视：正视易压缩鞋头尖圆与鞋跟粗细，看不清跟侧面勿硬猜粗细，重在脚背裸露/浅口、踝带/搭扣/宝石坠、正面系带、翻折靴口与徽饰；仅 color_layout 写颜色词（其余允许「金属」），不猜装备名。toe_coverage 按鞋头包覆程度填写：toe_vamp 被遮挡时填 "无法判断"；明显露出脚趾、鱼嘴或人字夹脚填 "露脚趾或鱼嘴"；包趾但大面积露脚背或镂空填 "露脚背或镂空"；完全包覆鞋头填 "全包鞋头"。写清「外侧 / 内侧 / 正面 / 后跟」等自然方位，避免笼统写「侧面/侧边」；不强求猜测佩戴者左脚/右脚。≥3 个微观搭扣/绑带/口袋写「成排/多组/多枚」，勿硬数具体个数。"""

FEET_SCHEMA_HINT = """
【必填 JSON 字段（禁 Markdown 围栏；枚举字段必须是单个字符串）】
- footwear_form: str，仅限："低帮鞋或浅口鞋" | "凉鞋或木屐拖鞋" | "短靴或中筒靴" | "高筒靴或过膝靴" | "金属护胫或重甲战靴" | "无法判断"
- shaft_height: str，仅限："低帮(脚踝以下)" | "及踝短筒" | "小腿中段" | "及膝或过膝" | "无法判断"
- heel_sole: str，仅限："平底或薄底" | "粗跟或厚底靴底" | "细高跟或坡跟" | "木屐或高台底" | "无法判断"
- toe_coverage: str，仅限："全包鞋头" | "露脚趾或鱼嘴" | "露脚背或镂空" | "无法判断"
- occlusion_state: str，仅限："clear" | "shaft_occluded" | "partially_cropped" | "fully_occluded"
- color_layout: {"pattern_type": str("纯色"|"双色拼接"|"撞色滚边"|"条纹"|"格纹"|"印花暗纹"|"渐变"|"无法判断"), "metal_accent": str("无"|"金色"|"银色"|"深色金属"|"混合"|"无法判断"), "primary_color": str, "secondary_colors": str[](<=3)}
- regions: 含6键对象("toe_vamp","instep_ankle","heel_sole","shaft_calf","cuff_knee","back_heel")，每项 {"status": str("present"|"absent"|"occluded"), "style": str, "features": str[](<=4)}
- distinctive: [{"region": str, "text": str, "structural_count": str}](<=5)
- summary: str(<=50字)
- perceived_gender: str，仅限："male" | "female" | "unknown\""""

USER_FEET_QUERY = "图1为角色图，图2为足部裁剪图。请仅描述 FEET 鞋靴本体（若靴筒被裤裙遮挡或脚部被裁切如实标 occluded），只输出合法 JSON。"

RERANK_SYSTEM_FEET_GRID = """你是 FFXIV 幻化外观比对助手。图1是待查询角色的 FEET（鞋靴/护胫/凉鞋）紧裁剪图；图2是 {cols}列×{rows}行 候选网格，每格左上角黑底黄字标着 1~{n}，为单件 FEET 素模斜前方 25° 渲染图。
任务：按鞋靴结构找出与图1 FEET 最接近的三个候选，最像的排第一。
比较规则：
1. 染色规则：用户消息标明了各编号的可染性（「可染」或「不可染」）：对「可染」候选忽略颜色与光照差异，只比鞋型结构；对「不可染」候选，除正常光影偏色外底色须大致匹配，色系明显冲突者淘汰。忽略裤脚、裙摆、背景与素体裸腿。
2. 抗遮挡优先级：若图1靴筒被阔腿裤/长裙盖住，不要因裸模暴露的靴筒高低直接否定候选，优先对齐鞋头轮廓、鞋面系带/搭扣/金属纹饰、鞋跟形态与鞋底厚度。
3. 逐区比对：鞋头鞋面、脚背脚踝绑带扣件、鞋跟高度与鞋底、小腿靴筒与膝部护甲/翻边。
4. 只输出裸 JSON：{{"top3":[{{"id":整数,"reason":"简短结构依据"}},{{"id":整数,"reason":"简短结构依据"}},{{"id":整数,"reason":"简短结构依据"}}]}}，id 为 1~{n} 三个互不相同的整数。"""


def clean_structure_feet(desc: dict[str, Any]) -> dict[str, Any]:
    """清理 FEET 结构化描述中的非色板颜色词与多余空白。"""
    out = copy.deepcopy(desc)
    out["summary"] = clean_text(desc.get("summary", ""))
    for reg in REGIONS_FEET:
        item = out["regions"][reg]
        item["style"] = clean_text(item.get("style", ""))
        item["features"] = [clean_text(x) for x in item.get("features", [])]
    out["distinctive"] = [
        {"region": d.get("region", ""), "text": clean_text(d.get("text", "")), "structural_count": d.get("structural_count", "")}
        for d in desc.get("distinctive", [])
    ]
    return out


def region_text_feet(desc: dict[str, Any], region: str) -> str:
    item = desc.get("regions", {}).get(region, {})
    if item.get("status") != "present":
        return ""
    style = item.get("style", "").strip()
    feats = [f.strip() for f in item.get("features", []) if f.strip()]
    parts = ([style] if (style and style not in EMPTY_STYLE) else []) + feats
    return "；".join(parts)


def unified_text_feet(desc: dict[str, Any], include_coarse: bool = False) -> str:
    """拼接 FEET 全区结构检索文本（v2 默认不加粗粒度形态标签）。"""
    parts: list[str] = []
    if include_coarse:
        tags = [desc.get(k, "") for k in ("footwear_form", "shaft_height", "heel_sole") if desc.get(k, "") not in ("", "无法判断")]
        if tags:
            parts.append(" / ".join(tags))
    parts.extend(x.get("text", "").strip() for x in desc.get("distinctive", []) if x.get("text", "").strip())
    parts.extend(region_text_feet(desc, r) for r in REGIONS_FEET if region_text_feet(desc, r))
    return "；".join(parts)


def core_text_feet(desc: dict[str, Any]) -> str:
    """仅保留抗透视/抗遮挡的核心足面区（toe_vamp + instep_ankle）。"""
    return "；".join(region_text_feet(desc, r) for r in CORE_REGIONS_FEET if region_text_feet(desc, r))


def check_desc_feet(desc: object) -> str | None:
    """校验 Query FEET JSON Schema v2.5-FEET 完整性。"""
    if not isinstance(desc, dict):
        return "结果不是 JSON 对象"
    need = ("footwear_form", "shaft_height", "heel_sole", "occlusion_state", "color_layout", "regions", "distinctive", "summary", "perceived_gender")
    miss = [k for k in need if k not in desc]
    if miss:
        return "缺少字段: " + ",".join(miss)
    checks = (("footwear_form", FOOTWEAR_FORMS), ("shaft_height", SHAFT_HEIGHTS), ("heel_sole", HEEL_SOLES), ("occlusion_state", OCCLUSION_STATES))
    for field, allowed in checks:
        if not isinstance(desc[field], str) or desc[field] not in allowed:
            return f"{field} 须为合法枚举字符串: {desc.get(field)}"
    if "toe_coverage" in desc and (not isinstance(desc["toe_coverage"], str) or desc["toe_coverage"] not in TOE_COVERAGES):
        return f"toe_coverage 须为合法枚举字符串: {desc.get('toe_coverage')}"
    if not isinstance(desc["perceived_gender"], str) or desc["perceived_gender"] not in {"male", "female", "unknown"}:
        return "perceived_gender 非法"
    cl = desc["color_layout"]
    if not isinstance(cl, dict) or not isinstance(cl.get("pattern_type"), str) or cl.get("pattern_type") not in PATTERNS or not isinstance(cl.get("metal_accent"), str) or cl.get("metal_accent") not in METALS:
        return "color_layout 枚举须为字符串"
    regs = desc["regions"]
    if not isinstance(regs, dict) or set(regs) != set(REGIONS_FEET):
        return "regions 必须恰好包含 6 个分区"
    for r in REGIONS_FEET:
        v = regs[r]
        if not isinstance(v, dict) or not isinstance(v.get("status"), str) or v.get("status") not in STATUSES:
            return f"分区状态非法: {r}"
        if not isinstance(v.get("style"), str) or not isinstance(v.get("features"), list) or len(v["features"]) > 4:
            return f"分区文本格式非法: {r}"
    return None
