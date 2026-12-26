"""Schema v2.5-HEAD 生产提示词、颜色词清洗、校验与检索文本拼接工具。"""
from __future__ import annotations

import copy
from typing import Any

from .prompts import EMPTY_STYLE, STATUSES, clean_text, color_layout_error, enum_field_error

REGIONS_HEAD = (
    "crown_top",
    "brim_visor",
    "forehead_temple",
    "eyes_face",
    "side_ears",
    "back_veil",
)
CORE_REGIONS_HEAD = ("crown_top", "forehead_temple", "eyes_face", "brim_visor")

HEADGEAR_FORMS = {
    "帽子或贝雷军帽",
    "头盔或全覆面甲",
    "头冠发箍或额饰",
    "头花发卡或蝴蝶结",
    "眼镜目镜或眼罩",
    "面具或头纱面纱",
    "兜帽或头巾角饰",
    "无头饰或无法判断",
}
MOUNT_POSITIONS = {"包覆头顶", "额前或眉心", "眼部或面部", "单侧或双侧鬓角", "后脑或垂坠", "无法判断"}
COVERAGE_SCOPES = {"全包覆或大帽檐", "半遮面或局部顶饰", "细小贴身点缀", "无法判断"}
VISIBILITY_STATES = {"clear", "hair_or_angle_partial", "none_or_hidden"}

SYSTEM_HEAD_DB = """你是 FFXIV 幻化档案员。图1为单件 HEAD 头饰穿在无发无角素模上的双视角渲染图（左半斜前 25°，右半斜后 155°）。请客观填写 Schema v2.5-HEAD JSON。
规则：
1. 只描述头饰本体，忽略素模五官与光头；visibility_state 固定 "clear"。装备自带的面罩、半面罩与下颌围脖须填入 eyes_face 且 status 标 "present"，勿误标为 "occluded"（被帽檐遮挡）。
2. 分区三态：present / absent（设计上无此部件）/ occluded。仅 color_layout 写颜色词（其余允许「金属」），不猜装备名，只输出裸 JSON。
3. 方位与数量纪律：明确写清前/后/上/下与对称性（「正前中 / 额前 / 鬓角 / 后脑 / 双侧对称 / 单侧不对称」），避免笼统写「侧上方/侧下方/侧边/侧面」；不强求猜测佩戴者左/右。单朵/成对大件饰物可写单/双；≥3 个微观小件（羽片、花朵、尖刺、宝石等）写「簇状/多片/成排/密布」，勿硬数具体个数。"""

USER_HEAD_DB = "图1是单件 HEAD 头饰的斜前与斜后双视角素模渲染图。请写清正前中/额前/鬓角/后脑及双侧对称/单侧不对称（不强求左右），自带面罩标 eyes_face=present，≥3 个小件用簇状/多片/成排，只输出合法 JSON。"

SYSTEM_HEAD_QUERY = """你是 FFXIV 幻化档案员。图1为角色图，图2为头部特写图，请只描述角色佩戴的 HEAD 头饰本体，输出裸 JSON。
规则：
1. 边界纪律：彻底忽略角色发型发丝、龙娘耳侧自然贴生骨角/鳞片、猫耳/兔耳等种族特征、耳垂耳环、项链及高领上衣；但须仔细辨别耳鬓侧或后脑悬垂的真实头花、小蝴蝶结与长缎带，勿误删真实头饰。若耳鬓侧或后脑存在明显蝴蝶结/发饰，勿被发型自带素色细发箍带偏。
2. 7.0 时尚配饰让位规则：角色常在独立时尚配饰槽同时佩戴眼镜/眼罩。若头上同时存在帽子、发带、头冠、发箍、蝴蝶结、头花、角饰等任意其他头饰与眼镜/眼罩，请只描述非眼镜/眼罩的主头饰，彻底忽略眼镜/眼罩；仅当头部除眼镜/眼罩外无任何其他头饰时，才描述眼镜/眼罩。
3. `/visor` 额前护目镜与非种族角饰规则：若护目镜或太阳镜被推至额前佩戴，仍填 headgear_form="眼镜目镜或眼罩"，并在 summary/features 中写清「护目镜/太阳镜」与镜框镜片形态；头顶对称生长或带颜色/金属底座的恶魔角、弯角、鹿角属于有效头饰装备（兜帽或头巾角饰），严禁误判为种族角而填 none_or_hidden。
4. 未佩戴/隐藏门控：仅当头上完全不存在任何帽子、头盔、头冠、发箍、花饰、缎带、非种族角饰、眼镜或面具时，才填 visibility_state="none_or_hidden"、headgear_form="无头饰或无法判断" 且各区填 absent；若仅因长发或角度轻微遮挡仍正常描述可见部件。
5. 仅 color_layout 写颜色词（其余允许「金属」），重点写清帽子廓形与徽章/羽毛、花朵朵数与佩戴位置、镜框形状、头冠尖刺/宝石与面纱轮廓，不猜装备名。明确写清前/后/上/下与对称性（「正前中 / 额前 / 鬓角 / 后脑 / 双侧对称 / 单侧不对称」），避免笼统写「侧上方/侧下方/侧边/侧面」；不强求猜测佩戴者左/右。单朵/成对大件饰物可写单/双；≥3 个微观小件写「簇状/多片/成排/密布」，勿硬数具体个数。装备自带的面罩、半面罩与下颌围脖须填入 eyes_face 且 status 标 "present"，勿误标为 "occluded"（被帽檐遮挡）。"""

HEAD_SCHEMA_HINT = """
【必填 JSON 字段（禁 Markdown 围栏；枚举字段必须是单个字符串）】
- headgear_form: str，仅限："帽子或贝雷军帽" | "头盔或全覆面甲" | "头冠发箍或额饰" | "头花发卡或蝴蝶结" | "眼镜目镜或眼罩" | "面具或头纱面纱" | "兜帽或头巾角饰" | "无头饰或无法判断"
- mount_position: str，仅限："包覆头顶" | "额前或眉心" | "眼部或面部" | "单侧或双侧鬓角" | "后脑或垂坠" | "无法判断"
- coverage_scope: str，仅限："全包覆或大帽檐" | "半遮面或局部顶饰" | "细小贴身点缀" | "无法判断"
- visibility_state: str，仅限："clear" | "hair_or_angle_partial" | "none_or_hidden"
- color_layout: {"pattern_type": str("纯色"|"双色拼接"|"撞色滚边"|"条纹"|"格纹"|"印花暗纹"|"渐变"|"无法判断"), "metal_accent": str("无"|"金色"|"银色"|"深色金属"|"混合"|"无法判断"), "primary_color": str, "secondary_colors": str[](<=3)}
- regions: 含6键对象("crown_top","brim_visor","forehead_temple","eyes_face","side_ears","back_veil")，每项 {"status": str("present"|"absent"|"occluded"), "style": str, "features": str[](<=4)}
- distinctive: [{"region": str, "text": str, "structural_count": str}](<=5)
- summary: str(<=50字)
- perceived_gender: str，仅限："male" | "female" | "unknown\""""

USER_HEAD_QUERY = "图1为角色图，图2为头部特写图。请仅描述 HEAD 头饰本体（彻底排除发型/龙娘耳侧骨角/猫兔耳/耳环；若同时戴眼镜/眼罩与其他帽子/发饰/角饰，请忽略眼镜眼罩只描述主头饰；头顶恶魔角/鹿角勿判 none_or_hidden；未戴任何头饰填 none_or_hidden），只输出合法 JSON。"

RERANK_SYSTEM_HEAD_GRID = """你是 FFXIV 幻化外观比对助手。图1是待查询角色的 HEAD 头部特写；图2是 {cols}列×{rows}行 候选网格，每格左上角黑底黄字标着 1~{n}，为单件 HEAD 素模斜前方 25° 渲染图（无头发/无角光头素模）。
任务：按头饰结构找出与图1 HEAD 最接近的三个候选，最像的排第一。
比较规则：
1. 染色规则：用户消息标明了各编号的可染性（「可染」或「不可染」）：对「可染」候选忽略颜色差异，只比帽子/头花/眼镜/头冠/面具结构；对「不可染」候选，除光影外主色系须大致匹配，色系冲突者淘汰。
2. 剔除种族与发型干扰：忽略图1的头发、龙娘耳侧自然骨角、猫耳兔耳与耳环，以及图2的素模五官与光头；若图1同时佩戴眼镜/眼罩与其他帽子/发饰/角饰，请只按非眼镜的头盔槽位主体比对。只比穿戴在头上的装备本体轮廓、帽檐倾角、花朵瓣数、镜框形态、徽章/羽毛/面纱位置。
3. 只输出裸 JSON：{{"top3":[{{"id":整数,"reason":"简短结构依据"}},{{"id":整数,"reason":"简短结构依据"}},{{"id":整数,"reason":"简短结构依据"}}]}}，id 为 1~{n} 三个互不相同的整数。"""


def clean_structure_head(desc: dict[str, Any]) -> dict[str, Any]:
    """清洗 HEAD 描述中的颜色词，仅保留 color_layout 中的色彩信息。"""
    out = copy.deepcopy(desc)
    out["summary"] = clean_text(desc.get("summary", ""))
    for reg in REGIONS_HEAD:
        item = out["regions"][reg]
        item["style"] = clean_text(item.get("style", ""))
        item["features"] = [clean_text(x) for x in item.get("features", [])]
    out["distinctive"] = [
        {"region": d.get("region", ""), "text": clean_text(d.get("text", "")), "structural_count": d.get("structural_count", "")}
        for d in desc.get("distinctive", [])
    ]
    return out


def region_text_head(desc: dict[str, Any], region: str) -> str:
    """提取单个可见 HEAD 分区的拼接文本。"""
    item = desc.get("regions", {}).get(region, {})
    if item.get("status") != "present":
        return ""
    style = item.get("style", "").strip()
    feats = [f.strip() for f in item.get("features", []) if f.strip()]
    parts = ([style] if (style and style not in EMPTY_STYLE) else []) + feats
    return "；".join(parts)


def unified_text_head(desc: dict[str, Any], include_coarse: bool = False) -> str:
    """生成 HEAD 全文检索文本（全量最优默认不拼接粗粒度形态标签）。"""
    parts: list[str] = []
    if include_coarse:
        tags = [desc.get(k, "") for k in ("headgear_form", "mount_position", "coverage_scope") if desc.get(k, "") not in ("", "无头饰或无法判断", "无法判断")]
        if tags:
            parts.append(" / ".join(tags))
    parts.extend(x.get("text", "").strip() for x in desc.get("distinctive", []) if x.get("text", "").strip())
    parts.extend(region_text_head(desc, r) for r in REGIONS_HEAD if region_text_head(desc, r))
    return "；".join(parts)


def core_text_head(desc: dict[str, Any], include_coarse: bool = False) -> str:
    """生成 HEAD 核心分区检索文本。"""
    parts: list[str] = []
    if include_coarse:
        tags = [desc.get(k, "") for k in ("headgear_form", "mount_position") if desc.get(k, "") not in ("", "无头饰或无法判断", "无法判断")]
        if tags:
            parts.append(" / ".join(tags))
    parts.extend(region_text_head(desc, r) for r in CORE_REGIONS_HEAD if region_text_head(desc, r))
    return "；".join(parts)


def check_desc_head(desc: object) -> str | None:
    """校验 Schema v2.5-HEAD 输出字典的必填字段、枚举与分区格式。"""
    if not isinstance(desc, dict):
        return "结果不是 JSON 对象"
    need = ("headgear_form", "mount_position", "coverage_scope", "visibility_state", "color_layout", "regions", "distinctive", "summary", "perceived_gender")
    miss = [k for k in need if k not in desc]
    if miss:
        return "缺少字段: " + ",".join(miss)
    checks = (("headgear_form", HEADGEAR_FORMS), ("mount_position", MOUNT_POSITIONS), ("coverage_scope", COVERAGE_SCOPES), ("visibility_state", VISIBILITY_STATES))
    for field, allowed in checks:
        if not isinstance(desc[field], str) or desc[field] not in allowed:
            return enum_field_error(field, desc.get(field), allowed)
    if not isinstance(desc["perceived_gender"], str) or desc["perceived_gender"] not in {"male", "female", "unknown"}:
        return enum_field_error("perceived_gender", desc.get("perceived_gender"), {"male", "female", "unknown"})
    cl_error = color_layout_error(desc["color_layout"])
    if cl_error:
        return cl_error
    regs = desc["regions"]
    if not isinstance(regs, dict) or set(regs) != set(REGIONS_HEAD):
        return "regions 必须恰好包含 6 个分区"
    for r in REGIONS_HEAD:
        v = regs[r]
        if not isinstance(v, dict) or not isinstance(v.get("status"), str) or v.get("status") not in STATUSES:
            return f"分区状态非法: {r}"
        if not isinstance(v.get("style"), str) or not isinstance(v.get("features"), list) or len(v["features"]) > 4:
            return f"分区文本格式非法: {r}"
    return None
