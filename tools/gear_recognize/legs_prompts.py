"""Schema v2.5-LEGS 生产提示词、颜色词清洗与响应校验工具。"""
from __future__ import annotations

import copy
from typing import Any

from .prompts import EMPTY_STYLE, METALS, PATTERNS, STATUSES, clean_text

REGIONS_LEGS = (
    "waist_hip",
    "skirt_or_tasset",
    "thigh",
    "knee",
    "calf_hem",
    "stockings_layer",
    "back",
)
CORE_REGIONS_LEGS = ("skirt_or_tasset", "thigh", "stockings_layer")

GARMENT_FORMS = {
    "长裤",
    "中短裤",
    "超短裤或三角裤",
    "短裙",
    "中长裙",
    "裙裤或袴",
    "半身甲裙或佩楯",
    "纯打底或连裤袜",
    "无法判断",
}
HEM_LENGTHS = {"腿根三角", "大腿中上部", "及膝", "小腿中段", "及踝", "无法判断"}
INNER_LEGWEAR = {
    "无(裸腿)",
    "过膝袜或长筒袜",
    "全包连裤袜或打底裤",
    "渔网或镂空丝袜",
    "不对称单侧袜或腿环",
    "无法判断",
}
LEG_COVERAGES = {"全长包覆", "及膝或小腿包覆", "大腿或短款露腿", "仅腿根或内搭丝袜", "无法判断"}
OCCLUSION_STATES = {
    "clear",
    "waist_occluded",
    "lower_occluded",
    "both_occluded",
    "fully_occluded",
}

SYSTEM_LEGS_DB = """你是 FFXIV 幻化档案员。图1为单件 LEGS（下装/裤裙袜）穿在裸足无上衣素模上的双视角渲染图（左半斜前 25°，右半斜后 155°）。请客观填写 Schema v2.5-LEGS JSON。
规则：
1. 只描述下装本体，忽略素体皮肤与背景；单件素模无外部长靴或上衣遮挡，occlusion_state 固定 "clear"，不得脑补「被长靴遮挡」或「腰胯被上衣遮挡」。
2. 必须填写显式 leg_coverage（"全长包覆" | "及膝或小腿包覆" | "大腿或短款露腿" | "仅腿根或内搭丝袜" | "无法判断"）。仅 color_layout 写颜色词（其余允许「金属」），不猜装备名，只输出裸 JSON。
3. 方位与数量纪律：写清大腿外侧 / 内侧 / 前中 / 后中及对称性（「双侧对称 / 单侧不对称」），避免笼统写「腿侧/腰侧/侧边」；不强求猜测佩戴者左腿/右腿。≥3 个微观绑带/金属扣/腰袢写「成排/多条/多枚」，勿硬数具体个数。"""

USER_LEGS_DB = "图1是单件 LEGS 下装的斜前与斜后双视角素模渲染图。无外部上衣或长靴遮挡，occlusion_state 固定 clear；请补全 leg_coverage，写清大腿外侧/内侧/前中/后中及双侧对称/单侧不对称（不强求左右），≥3 个小件用成排/多条/多枚，只输出合法 JSON。"

SYSTEM_LEGS_QUERY_V21 = """你是 FFXIV 幻化档案员。图1为待识别角色图，图2为下半身紧裁剪图，若附带图3则是前置识别的上衣（BODY）单件素模参考图（仅用于扣除上衣下摆，素体打底裤请忽略）。请只描述角色真正穿的 LEGS（下装/裤裙袜）本体，输出裸 JSON。
规则：
1. 精准上下装分离（防过度扣除）：若提供了图3上衣素模，只扣除与图3上衣同一材质/连续廓形的长裙摆、风衣尾摆、披风与腰包；若图1/图2在图3下摆下方或开衩内部清晰露出异于图3的另一层内裙纹样、分片甲裙/佩楯、裤管或丝袜，该层属于 LEGS 本体，必须正常描述（不得扣除）。（若图3与图1上衣在领型、衣长或廓形上明显不符，忽略图3直接以图1判断。）
2. 收紧 fully_occluded 边界：仅当上衣长裙/长袍连续盖至脚踝，且扣除后看不到任何异于上衣的内裙纹样、甲片、裤管或袜层（仅剩裸腿缝或鞋尖）时，才标 occlusion_state="fully_occluded"、garment_form="无法判断" 并将被遮区填 occluded。
3. 严格长靴遮挡纪律与防皮肤误当白袜：若腰胯被上衣遮挡且小腿被中筒/高筒靴吃掉，必须标 occlusion_state="both_occluded"，且 calf_hem（以及被靴筒盖住的 knee）一律填 status="occluded", style="", features=[]，严禁脑补“及踝”或“裤脚塞入靴筒”；仅上衣遮腰填 waist_occluded，仅长靴遮小腿填 lower_occluded。凡是长靴遮住小腿（lower_occluded/both_occluded）或上衣遮住腰胯（waist_occluded/both_occluded）导致无法确认真实下装包覆度时，leg_coverage 必须填 "无法判断"。切勿把浅色/肉色裸腿皮肤配长靴误当成「米白色过膝长筒袜」，无明显袜口/蕾丝/织物纹路时判裸腿（stockings_layer 填 absent）。
4. 仅 color_layout 可写颜色词；其余字段禁颜色词（允许「金属」），不猜装备名。
5. 方位与数量纪律：写清大腿外侧 / 内侧 / 前中 / 后中及对称性（「双侧对称 / 单侧不对称」），避免笼统写「腿侧/腰侧/侧边」；不强求猜测佩戴者左腿/右腿。≥3 个微观绑带/金属扣/腰袢写「成排/多条/多枚」，勿硬数具体个数。"""

LEGS_SCHEMA_HINT = """
【必填 JSON 字段（禁 Markdown 围栏；枚举字段必须是单个字符串，不要套数组）】
- garment_form: str，仅限："长裤" | "中短裤" | "超短裤或三角裤" | "短裙" | "中长裙" | "裙裤或袴" | "半身甲裙或佩楯" | "纯打底或连裤袜" | "无法判断"
- hem_length: str，仅限："腿根三角" | "大腿中上部" | "及膝" | "小腿中段" | "及踝" | "无法判断"
- inner_legwear: str，仅限："无(裸腿)" | "过膝袜或长筒袜" | "全包连裤袜或打底裤" | "渔网或镂空丝袜" | "不对称单侧袜或腿环" | "无法判断"
- leg_coverage: str，仅限："全长包覆" | "及膝或小腿包覆" | "大腿或短款露腿" | "仅腿根或内搭丝袜" | "无法判断"
- occlusion_state: str，仅限："clear" | "waist_occluded" | "lower_occluded" | "both_occluded" | "fully_occluded"
- color_layout: {"pattern_type": str("纯色"|"双色拼接"|"撞色滚边"|"条纹"|"格纹"|"印花暗纹"|"渐变"|"无法判断"), "metal_accent": str("无"|"金色"|"银色"|"深色金属"|"混合"|"无法判断"), "primary_color": str, "secondary_colors": str[](<=3)}
- regions: 含7键对象("waist_hip","skirt_or_tasset","thigh","knee","calf_hem","stockings_layer","back")，每项 {"status": str("present"|"absent"|"occluded"), "style": str, "features": str[](<=4)}
- distinctive: [{"region": str, "text": str, "structural_count": str}](<=5)
- summary: str(<=50字)
- perceived_gender: str，仅限："male" | "female" | "unknown\""""

USER_LEGS_QUERY_V2 = (
    "图1为角色图，图2为下半身裁剪图，图3为前置识别的 BODY 上衣素模（结构摘要：{body_summary}）。"
    "请先从图1/图2中扣除图3上衣的裙摆、长尾摆、披风与腰包，再仅针对真正露出的 LEGS 本体现状输出 Schema v2.5-LEGS JSON。"
)
USER_LEGS_QUERY_SOLO = "图1为角色图，图2为下半身裁剪图。请仅描述角色真正穿的 LEGS（下装/裤裙袜）本体，诚实标注遮挡，只输出 Schema v2.5-LEGS JSON。"

RERANK_SYSTEM_LEGS_3X3_V2 = """你是 FFXIV 幻化外观比对助手。图1是待查询角色的 LEGS（下装/裤裙袜）紧裁剪图；图2是 {cols}列×{rows}行 候选网格，每格左上角黑底黄字标着 1~{n}，为单件 LEGS 素模斜前方 25° 渲染图；若提供图3，则为前置识别的上衣（BODY）单件素模参考图。
任务：按服装结构找出与图1真正 LEGS 最接近的三个候选，最像的排第一。
比较规则：
1. 上下装剥离：若提供图3，先对照图3在图1中扣除已属于上衣的长裙摆、风衣下摆、披风、腰带腰包与挂饰（若图3与图1上衣明显不符则忽略图3）；切勿把上衣自带的裙摆或腰包误匹配成 LEGS 候选的裙摆或口袋。
2. 染色规则：用户消息标明了各编号的可染性（「可染」或「不可染」）：对「可染」候选忽略颜色与光照差异，只比结构；对「不可染」候选，除正常光影偏色外底色须大致匹配，色系明显冲突者淘汰。忽略鞋靴、手部、武器、头发、尾巴与素体打底裤。
3. 抗遮挡优先级：若图1被长靴吃掉小腿或被上衣盖住腰胯，不要因被遮部位差异否定候选，优先对齐真正露出的裤腿/短裤/真下装裙摆、大腿版型、丝袜/吊袜带/腿环与可见纹样。
4. 只输出裸 JSON：{{"top3":[{{"id":整数,"reason":"简短结构依据"}},{{"id":整数,"reason":"简短结构依据"}},{{"id":整数,"reason":"简短结构依据"}}]}}，id 为 1~{n} 三个互不相同的整数。"""


def clean_structure_legs(desc: dict[str, Any]) -> dict[str, Any]:
    """深拷贝并清洗 Schema v2.5-LEGS 中的自由文本颜色词。"""
    out = copy.deepcopy(desc)
    out["summary"] = clean_text(desc.get("summary", ""))
    for reg in REGIONS_LEGS:
        item = out["regions"][reg]
        item["style"] = clean_text(item.get("style", ""))
        item["features"] = [clean_text(x) for x in item.get("features", [])]
    for feat in out.get("distinctive", []):
        feat["text"] = clean_text(feat.get("text", ""))
        feat["structural_count"] = clean_text(feat.get("structural_count", ""))
    return out


def region_text_legs(desc: dict[str, Any], region: str) -> str:
    """拼出单个 present LEGS 分区的检索文本。"""
    item = desc["regions"][region]
    if item.get("status") != "present":
        return ""
    parts = [item.get("style", "")] + list(item.get("features", []))
    return "；".join(x.strip() for x in parts if x.strip() and x.strip() not in EMPTY_STYLE)


def unified_text_legs(desc: dict[str, Any], include_coarse: bool = False) -> str:
    """拼出完整 7 分区 + distinctive 检索文本（可选前置粗标签）。"""
    parts: list[str] = []
    if include_coarse:
        tags = [desc.get(k, "") for k in ("garment_form", "hem_length", "inner_legwear") if desc.get(k, "") not in ("", "无法判断")]
        if tags:
            parts.append(" / ".join(tags))
    parts.extend(x.get("text", "").strip() for x in desc.get("distinctive", []) if x.get("text", "").strip())
    parts.extend(region_text_legs(desc, r) for r in REGIONS_LEGS if region_text_legs(desc, r))
    return "；".join(parts)


def core_text_legs(desc: dict[str, Any], include_coarse: bool = False) -> str:
    """仅拼出抗腰部与长靴双向遮挡的核心分区（裙摆或佩楯/大腿/袜层）。"""
    parts: list[str] = []
    if include_coarse:
        tags = [desc.get(k, "") for k in ("garment_form", "inner_legwear") if desc.get(k, "") not in ("", "无法判断")]
        if tags:
            parts.append(" / ".join(tags))
    parts.extend(region_text_legs(desc, r) for r in CORE_REGIONS_LEGS if region_text_legs(desc, r))
    return "；".join(parts)


def _check_regions_legs(regs: object) -> str | None:
    if not isinstance(regs, dict) or set(regs) != set(REGIONS_LEGS):
        return "regions 必须恰好包含 7 个分区"
    for r in REGIONS_LEGS:
        v = regs[r]
        if not isinstance(v, dict) or not isinstance(v.get("status"), str) or v.get("status") not in STATUSES:
            return f"分区状态非法: {r}"
        if not isinstance(v.get("style"), str) or not isinstance(v.get("features"), list) or len(v["features"]) > 4:
            return f"分区文本格式非法: {r}"
    return None


def check_desc_legs(desc: object) -> str | None:
    """校验 Schema v2.5-LEGS Query JSON 字段与枚举是否完整合法。"""
    if not isinstance(desc, dict):
        return "结果不是 JSON 对象"
    need = ("garment_form", "hem_length", "inner_legwear", "occlusion_state", "color_layout", "regions", "distinctive", "summary", "perceived_gender")
    miss = [k for k in need if k not in desc]
    if miss:
        return "缺少字段: " + ",".join(miss)
    checks = (("garment_form", GARMENT_FORMS), ("hem_length", HEM_LENGTHS), ("inner_legwear", INNER_LEGWEAR), ("occlusion_state", OCCLUSION_STATES))
    for field, allowed in checks:
        if not isinstance(desc[field], str) or desc[field] not in allowed:
            return f"{field} 须为合法枚举字符串"
    if "leg_coverage" in desc and (not isinstance(desc["leg_coverage"], str) or desc["leg_coverage"] not in LEG_COVERAGES):
        return f"leg_coverage 须为合法枚举字符串: {desc.get('leg_coverage')}"
    if not isinstance(desc["perceived_gender"], str) or desc["perceived_gender"] not in {"male", "female", "unknown"}:
        return "perceived_gender 非法"
    cl = desc["color_layout"]
    if not isinstance(cl, dict) or not isinstance(cl.get("pattern_type"), str) or cl.get("pattern_type") not in PATTERNS or not isinstance(cl.get("metal_accent"), str) or cl.get("metal_accent") not in METALS:
        return "color_layout 枚举须为字符串"
    return _check_regions_legs(desc["regions"])
