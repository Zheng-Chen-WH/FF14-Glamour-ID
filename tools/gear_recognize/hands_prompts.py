"""Schema v2.5-HANDS 生产提示词、颜色词清洗、校验与检索文本拼接工具。"""
from __future__ import annotations

import copy
from typing import Any

from .prompts import EMPTY_STYLE, METALS, PATTERNS, STATUSES, clean_text

REGIONS_HANDS = (
    "cuff_wrist",
    "back_hand",
    "fingers",
    "forearm_guard",
    "knuckles_armor",
    "straps_dangles",
)
CORE_REGIONS_HANDS = ("cuff_wrist", "back_hand", "fingers", "knuckles_armor")

HANDWEAR_FORMS = {
    "全指手套",
    "半指或露指手套",
    "手甲或长护臂",
    "腕环手镯或腕饰",
    "臂纱或绑带袖套",
    "美甲或甲片",
    "无手部装备或无法判断",
}
COVERAGE_LENGTHS = {
    "仅手腕",
    "手腕至手背",
    "延伸至前臂",
    "延伸至肘部或上臂",
    "无法判断",
}
FINGER_COVERAGES = {"全指包裹", "露指或半指", "不包裹手指", "无法判断"}
VISIBILITY_STATES = {"clear", "sleeve_partial", "occluded", "too_small_or_cropped", "none_or_hidden"}

SYSTEM_HANDS_DB = """你是 FFXIV 幻化档案员。图1为单件 HANDS 手部装备穿在无袖素模上的 2×2 特写：上排为斜前 25° 的画面左/右侧，下排为斜后 155° 的画面左/右侧。请客观填写 Schema v2.5-HANDS JSON。
规则：
1. 只描述手套、手甲、护臂、腕环、手镯、臂纱、绑带、美甲/甲片等手部装备本体，忽略素体皮肤、背景与普通无装饰肉色短指甲；若指尖有明显加长、上色、渐变或带图案的甲片/美甲，属于有效手部装备（handwear_form 填「美甲或甲片」，在 fingers 写清指甲形态与修饰，严禁判为无装备）。visibility_state 固定 "clear"。
2. 分区三态：present / absent（设计上无此部件，如仅腕环的 fingers/forearm_guard 填 absent）/ occluded。写清双手对称或左右不对称（不强求猜测佩戴者左手/右手），单只手上的护片/扣件/绑带写清「外侧（小指侧）/ 内侧（拇指侧）/ 手背正中 / 掌心侧 / 环绕整圈」，避免笼统写「腕侧/侧边/侧面」。≥3 个微观尖刺/宝石/铆钉写「成排/多枚/密布」，勿硬数具体个数。
3. 仅 color_layout 可写颜色词；其余字段禁颜色词（允许「金属」）。写清腕口结构、手背护板/绑带、指套形态与露指方式、前臂护筒长度、指节甲片/铆钉/宝石及垂坠装饰。不猜装备名，只输出裸 JSON。"""

SYSTEM_HANDS_QUERY = """你是 FFXIV 幻化档案员。图1为角色图，图2为手腕至指尖特写（可能是单手，也可能是两只手左右并排的拼接特写）；若提供图3，为前置识别的上衣素模参考。请只描述角色佩戴的 HANDS 手部装备本体，输出裸 JSON。
规则：
1. 边界纪律：只描述手套/手甲/护臂/腕环/手镯/臂纱/绑带/美甲甲片等 HANDS 槽位装备；彻底忽略裸露皮肤、龙娘手背/手腕与前臂生长的白色或黑色自然鳞片（不是蕾丝、护臂或尖刺手甲）、普通无装饰肉色短指甲、武器、戒指和手持物。若提供图3（前置识别的上衣素模与袖长参考），凡是图3上衣自带的袖口、蕾丝边、喇叭袖与袖带一律属于上衣，严禁写成手部装备；只描述扣掉上衣袖子后实际可见的手套/护臂/腕环/美甲。图2若为两格拼接，只参考确实显示手部装备的一格；只有袖子、武器或背景的格直接忽略。
2. 美甲/甲片规则：明显加长、上色、渐变或带图案的美甲/甲片属于有效装备，handwear_form 填「美甲或甲片」并在 fingers 描述形态，严禁误判为无装备。
3. 未佩戴/隐藏门控：若手腕或手部完全裸露（无明显美甲/腕饰/手套），只有普通皮肤与肉色短指甲，或戴的只是戒指/上衣长袖，才填 visibility_state="none_or_hidden"、handwear_form="无手部装备或无法判断" 且各区填 absent。
4. 遮挡门控：若武器、披风或宽袖遮住大部分手部，仅露少量袖口且无法判断结构，填 visibility_state="occluded"；若特写过小/模糊看不清结构，填 "too_small_or_cropped"；若手套/腕饰主体仍可见、只是前臂被长袖覆盖，填 "sleeve_partial" 并照常描述可见的腕手部分。只要 fingers 分区被标为 "occluded"（被袖口、武器或裁切遮挡），finger_coverage 必须填 "无法判断"，禁止猜测 "不包裹手指" 或 "全指包裹"。
5. 仅 color_layout 写颜色词（允许「金属」），重点写清腕口形状与扣件、手背护板、露指/半指与指套数量、前臂护筒长度、指节甲片/铆钉/宝石、绑带/链饰/飘带，不猜装备名。写清双手对称或左右不对称（不强求猜测佩戴者左手/右手），单只手上写清「外侧（小指侧）/ 内侧（拇指侧）/ 手背正中 / 掌心侧 / 环绕整圈」，避免笼统写「腕侧/侧边/侧面」。≥3 个微观尖刺/宝石/铆钉写「成排/多枚/密布」，勿硬数具体个数。"""

USER_HANDS_DB = "图1是单件 HANDS 手部装备的上排斜前（画面左/右侧）与下排斜后（画面左/右侧）四面特写。请结合前后视角完整提取腕口、手背、手指（含明显加长或上色美甲/甲片）、前臂、指节与垂饰结构，只输出合法 JSON。"
USER_HANDS_QUERY = "图1为角色图，图2为手腕至指尖特写（可能为两只手左右拼接）。请彻底忽略龙娘手背前臂鳞片与上衣袖子/武器/戒指，仅描述 HANDS 手部装备本体（含明显美甲/甲片；仅全裸或隐藏填 none_or_hidden），只输出合法 JSON。"
USER_HANDS_QUERY_V2 = "图1为角色图，图2为手部特写，图3为前置识别的 BODY 上衣素模（{body_summary}）。请先扣除图3上衣自带的袖口/蕾丝/袖带，并彻底忽略龙娘手背前臂鳞片，仅描述 HANDS 手部装备本体（含明显美甲/甲片；仅全裸或被完全遮死填 none_or_hidden / occluded），只输出合法 JSON。"

SYSTEM_HANDS_LOCATOR = """你是 FFXIV 截图的手部区域定位助手。只输出 JSON，不解释。图中可能有角色、宠物、武器、光效或背景人物，请只定位画面主要展示角色的双手。"""

USER_HANDS_LOCATOR = """请定位图1中主要角色双手上佩戴的手部装备区域（手套、手甲、护臂、腕环、臂纱等）。每个区域从腕口/护臂上缘到指尖，框住可见的手部装备整体；若手部裸露也框住手腕到指尖。框应紧凑，不框整条上臂、武器或背景。坐标用相对图宽/高的 0..1000 归一化整数（x 向右、y 向下）。
只输出：{"hands":[{"side":"image_left|image_right|unknown","box":[x0,y0,x1,y1],"quality":0.0,"note":"简短依据"}],"no_hand":false}
quality 为 0.0~1.0，表示该手部装备在画面中的可见完整度与清晰度。最多两个框，互不重叠；quality 最高的一只放第一位。如果主要角色完全没有手部可见，hands=[]、no_hand=true。"""

HANDS_SCHEMA_HINT = """
【必填 JSON 字段（禁 Markdown 围栏；枚举字段必须是单个字符串）】
- handwear_form: str，仅限："全指手套" | "半指或露指手套" | "手甲或长护臂" | "腕环手镯或腕饰" | "臂纱或绑带袖套" | "美甲或甲片" | "无手部装备或无法判断"
- coverage_length: str，仅限："仅手腕" | "手腕至手背" | "延伸至前臂" | "延伸至肘部或上臂" | "无法判断"
- finger_coverage: str，仅限："全指包裹" | "露指或半指" | "不包裹手指" | "无法判断"
- visibility_state: str，仅限："clear" | "sleeve_partial" | "occluded" | "too_small_or_cropped" | "none_or_hidden"
- color_layout: {"pattern_type": str("纯色"|"双色拼接"|"撞色滚边"|"条纹"|"格纹"|"印花暗纹"|"渐变"|"无法判断"), "metal_accent": str("无"|"金色"|"银色"|"深色金属"|"混合"|"无法判断"), "primary_color": str, "secondary_colors": str[](<=3)}
- regions: 含6键对象("cuff_wrist","back_hand","fingers","forearm_guard","knuckles_armor","straps_dangles")，每项 {"status": str("present"|"absent"|"occluded"), "style": str, "features": str[](<=4)}
- distinctive: [{"region": str, "text": str, "structural_count": str}](<=5)
- summary: str(<=50字)
- perceived_gender: str，仅限："male" | "female" | "unknown\""""

RERANK_SYSTEM_HANDS_GRID = """你是 FFXIV 幻化外观比对助手。图1是待查询角色的 HANDS 手腕至指尖特写（可能为两只手左右拼接）；图2是 {cols}列×{rows}行 候选网格，每格左上角黑底黄字标着 1~{n}，为单件 HANDS 素模斜前方 25° 特写（对称款展示单手，左右不对称款并排展示左右双手）。
任务：按手部装备结构找出与图1 HANDS 最接近的三个候选，最像的排第一。
比较规则：
1. 染色规则：用户消息标明了各编号的可染性（「可染」或「不可染」）：对「可染」候选忽略颜色差异，只比腕口/手背护板/指套/露指方式/指节甲片/绑带垂饰/美甲形态；对「不可染」候选，除光影外主色系须大致匹配，色系冲突者淘汰。
2. 边界与鳞片纪律：彻底忽略图1的裸手皮肤、普通肉色短指甲、龙娘手背/前臂的白黑自然鳞片（不是蕾丝/护臂/尖刺甲片）、戒指、手持武器和上衣自带的袖口/蕾丝（若提供图3上衣素模，先扣除图3袖子再比手饰），也忽略图2的素体皮肤；只比手部装备本体的轮廓、腕口、手背与指尖美甲结构。图1若清晰露出手指/手背，优先对齐包覆程度（全指包裹 vs 露指/半指 vs 不包裹手指仅护臂）；若只露出部分手部，只比露出的结构。
3. 只输出裸 JSON：{{"top3":[{{"id":整数,"reason":"简短结构依据"}},{{"id":整数,"reason":"简短结构依据"}},{{"id":整数,"reason":"简短结构依据"}}]}}，id 为 1~{n} 三个互不相同的整数。"""


def clean_structure_hands(desc: dict[str, Any]) -> dict[str, Any]:
    """清洗 HANDS 描述中的颜色词，仅保留 color_layout 中的色彩信息。"""
    out = copy.deepcopy(desc)
    out["summary"] = clean_text(desc.get("summary", ""))
    for reg in REGIONS_HANDS:
        item = out["regions"][reg]
        item["style"] = clean_text(item.get("style", ""))
        item["features"] = [clean_text(x) for x in item.get("features", [])]
    out["distinctive"] = [
        {"region": d.get("region", ""), "text": clean_text(d.get("text", "")), "structural_count": d.get("structural_count", "")}
        for d in desc.get("distinctive", [])
    ]
    return out


def region_text_hands(desc: dict[str, Any], region: str) -> str:
    """提取单个可见 HANDS 分区的拼接文本。"""
    item = desc.get("regions", {}).get(region, {})
    if item.get("status") != "present":
        return ""
    style = item.get("style", "").strip()
    feats = [f.strip() for f in item.get("features", []) if f.strip()]
    parts = ([style] if (style and style not in EMPTY_STYLE) else []) + feats
    return "；".join(parts)


def unified_text_hands(desc: dict[str, Any], include_coarse: bool = False) -> str:
    """生成 HANDS 全文检索文本（默认不拼接粗粒度形态标签）。"""
    parts: list[str] = []
    if include_coarse:
        tags = [desc.get(k, "") for k in ("handwear_form", "coverage_length", "finger_coverage") if desc.get(k, "") not in ("", "无手部装备或无法判断", "无法判断")]
        if tags:
            parts.append(" / ".join(tags))
    parts.extend(x.get("text", "").strip() for x in desc.get("distinctive", []) if x.get("text", "").strip())
    parts.extend(region_text_hands(desc, r) for r in REGIONS_HANDS if region_text_hands(desc, r))
    return "；".join(parts)


def core_text_hands(desc: dict[str, Any], include_coarse: bool = False) -> str:
    """生成 HANDS 核心分区检索文本。"""
    parts: list[str] = []
    if include_coarse:
        tags = [desc.get(k, "") for k in ("handwear_form", "finger_coverage") if desc.get(k, "") not in ("", "无手部装备或无法判断", "无法判断")]
        if tags:
            parts.append(" / ".join(tags))
    parts.extend(region_text_hands(desc, r) for r in CORE_REGIONS_HANDS if region_text_hands(desc, r))
    return "；".join(parts)


def check_desc_hands(desc: object) -> str | None:
    """校验 Schema v2.5-HANDS 输出字典的必填字段、枚举与分区格式。"""
    if not isinstance(desc, dict):
        return "结果不是 JSON 对象"
    need = ("handwear_form", "coverage_length", "finger_coverage", "visibility_state", "color_layout", "regions", "distinctive", "summary", "perceived_gender")
    miss = [k for k in need if k not in desc]
    if miss:
        return "缺少字段: " + ",".join(miss)
    checks = (("handwear_form", HANDWEAR_FORMS), ("coverage_length", COVERAGE_LENGTHS), ("finger_coverage", FINGER_COVERAGES), ("visibility_state", VISIBILITY_STATES))
    for field, allowed in checks:
        if not isinstance(desc[field], str) or desc[field] not in allowed:
            return f"{field} 须为合法枚举字符串: {desc.get(field)}"
    if not isinstance(desc["perceived_gender"], str) or desc["perceived_gender"] not in {"male", "female", "unknown"}:
        return "perceived_gender 非法"
    cl = desc["color_layout"]
    if not isinstance(cl, dict) or not isinstance(cl.get("pattern_type"), str) or cl.get("pattern_type") not in PATTERNS or not isinstance(cl.get("metal_accent"), str) or cl.get("metal_accent") not in METALS:
        return "color_layout 枚举须为字符串"
    regs = desc["regions"]
    if not isinstance(regs, dict) or set(regs) != set(REGIONS_HANDS):
        return "regions 必须恰好包含 6 个分区"
    for r in REGIONS_HANDS:
        v = regs[r]
        if not isinstance(v, dict) or not isinstance(v.get("status"), str) or v.get("status") not in STATUSES:
            return f"分区状态非法: {r}"
        if not isinstance(v.get("style"), str) or not isinstance(v.get("features"), list) or len(v["features"]) > 4:
            return f"分区文本格式非法: {r}"
    return None
