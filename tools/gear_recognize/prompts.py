"""Schema v2.5 提示词、颜色词清洗与响应校验工具。"""
from __future__ import annotations

import copy
import json
import re
from typing import Any

REGIONS = ("collar", "shoulders", "front", "waist", "hem", "sleeves", "cuffs", "back")
CORE_REGIONS = ("collar", "shoulders", "front", "waist")
LENGTHS = {"超短露腰", "及腰", "过胯", "及膝", "过膝", "及踝", "无法判断"}
BACK_EXT = {"无", "短拖尾或燕尾", "长披风", "长飘带", "长后摆", "无法判断"}
PATTERNS = {"纯色", "双色拼接", "撞色滚边", "条纹", "格纹", "印花暗纹", "渐变", "无法判断"}
METALS = {"无", "金色", "银色", "深色金属", "混合", "无法判断"}
STATUSES = {"present", "absent", "occluded"}
EMPTY_STYLE = {"", "无"}

_BASE = "红橙黄绿青蓝紫黑白灰粉棕褐"
_MOD = "深|浅|暗|亮|淡|鲜|柔|纯|素|艳|雪|米|酒|藏|玫|桃|天|湖|宝|乌|墨|咖啡|香槟|卡其"
_COLOR_RE_1 = re.compile(rf"(?:{_MOD})?[{_BASE}金彩]色?")
_COLOR_RE_2 = re.compile(rf"银|铜|(?:{_MOD})色|色")

SYSTEM_V25 = """你是一名 FFXIV 幻化装备外观档案员。请严格按约束为一件 BODY（上身衣物/胸甲）装备写一份丰满、客观的结构描述。
硬性规则：
1. 只描述 BODY 这一件衣物本体。头饰、头发、皮肤、手套（HANDS）、腿脚、武器、首饰与长袍下的下装一律忽略。
2. 三态可见性：present（可见）、absent（设计上没有或完全不可见）、occluded（被头发/武器/手套/裁剪/背面视角遮挡，填 "" 和 [] 不要脑补）。无袖上衣填 sleeves.status="present", style="无袖", features=["无袖露出双臂"], cuffs.status="absent"。
3. present 分区须写实：style 写具体版型词，features 写 1~4 条每条 4~20 字的客观结构短语，按区域归属不要串区。
4. 只有 color_layout 可以写颜色。summary、regions 的 style/features、distinctive 都严禁出现任何颜色词（金/银/铜除外仅允许「金属」），把颜色换成材质或形状词。
5. distinctive 写 3~5 条辨识度细节；summary ≤50 字且禁颜色词；不要猜测装备名称；只输出合法 JSON。
6. 方位与数量纪律：明确写清前/后/上/下/外侧/内侧及对称性（「正前中/胸前/后背/腰间/外侧/内侧/双侧对称/单侧不对称」），避免笼统写「侧边/侧面」；不强求猜测佩戴者左/右。宏观单件或成对结构（如单肩甲、单条斜挎带、双排扣）可写单/双；≥3 个微观小件（尖刺、铆钉、宝石、扣眼等）写「成排/多枚/簇状/密布」，勿硬数具体个数。"""

V25_QUERY_SCHEMA_HINT = """
【严格 JSON 字段与枚举约束（所有键必填，不要输出 Markdown 代码围栏）】
- front_length: ["超短露腰","及腰","过胯","及膝","过膝","及踝","无法判断"]
- back_extension: ["无","短拖尾或燕尾","长披风","长飘带","长后摆","无法判断"]
- hem_boundary_certain: boolean
- color_layout: {"pattern_type": ["纯色","双色拼接","撞色滚边","条纹","格纹","印花暗纹","渐变","无法判断"], "metal_accent": ["无","金色","银色","深色金属","混合","无法判断"], "primary_color": str, "secondary_colors": str[](<=3)}
- regions: 必须恰好包含 8 个键 ["collar","shoulders","front","waist","hem","sleeves","cuffs","back"]，每项 {"status": ["present","absent","occluded"], "style": str, "features": str[](<=4)}
- distinctive: [{"region": str, "text": str, "structural_count": str}] (<=5)
- summary: str (<=50字)
- perceived_gender: ["male","female","unknown"]"""

USER_QUERY_TWO = (
    "图1（第一张）是待识别角色图，图2（第二张）是同一角色 BODY 部位的躯干紧裁剪。"
    "请结合两图，只描述 BODY 衣物本体；若某部位被头发、武器、长袖手套或视角遮挡，status 填 occluded 且不脑补；"
    "可见部位把形状、剪裁、纹样和装饰细节写足，并根据角色体态给出 perceived_gender。只输出 Schema v2.5 JSON。"
)

RERANK_SYSTEM_3X3 = """你是 FFXIV 幻化装备的外观比对助手。图1（第一张）是待查询角色的 BODY 部位紧裁剪图；图2（第二张）是一个 {cols}列×{rows}行 的候选网格，每格左上角黑底黄字标着编号 1~{n}，每格是一件 BODY 装备的单件素模斜前方 25° 躯干渲染图。
任务：按服装结构找出与图1的 BODY 最接近的三个候选，最像的排第一。
比较规则：
1. 用户消息会标注各编号的染色能力（「可染」或「不可染」）：对「可染」候选忽略颜色、染色与光照差异，只比服装结构；对「不可染」候选，游戏内无法染色，除正常光照或滤镜轻微偏色外，主副底色必须与图1大致一致，若图1明显染成了截然不同的色系（如纯白对比深红/深蓝不可染版）应淘汰该不可染候选。图1里的首饰、头发、武器及其他部位装备全部忽略。若玩家佩戴了长袖手套覆盖上衣袖子，不要因袖长差异直接否定无袖/短袖候选，优先对齐领型、肩胸装饰、腰部结构与下摆。
2. 逐部位比较：领型、肩部造型、前胸装饰、前襟开合、腰部结构、下摆形状、袖型与纹样（蕾丝/刺绣/褶边/镂空/浮雕/排扣/链条等）。
3. 只输出裸 JSON：{"top3":[{"id":整数,"reason":"简短结构依据"},{"id":整数,"reason":"简短结构依据"},{"id":整数,"reason":"简短结构依据"}]}，id 必须是 1~{n} 中三个互不相同的整数。"""

QUERY_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "front_length", "back_extension", "hem_boundary_certain",
        "color_layout", "regions", "distinctive", "summary", "perceived_gender",
    ],
    "properties": {
        "front_length": {"type": "string", "enum": sorted(LENGTHS)},
        "back_extension": {"type": "string", "enum": sorted(BACK_EXT)},
        "hem_boundary_certain": {"type": "boolean"},
        "color_layout": {
            "type": "object", "additionalProperties": False,
            "required": ["pattern_type", "metal_accent", "primary_color", "secondary_colors"],
            "properties": {
                "pattern_type": {"type": "string", "enum": sorted(PATTERNS)},
                "metal_accent": {"type": "string", "enum": sorted(METALS)},
                "primary_color": {"type": "string"},
                "secondary_colors": {"type": "array", "maxItems": 3, "items": {"type": "string"}},
            },
        },
        "regions": {
            "type": "object", "additionalProperties": False, "required": list(REGIONS),
            "properties": {r: {"$ref": "#/$defs/region"} for r in REGIONS},
        },
        "distinctive": {
            "type": "array", "maxItems": 5,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["region", "text", "structural_count"],
                "properties": {"region": {"type": "string"}, "text": {"type": "string"}, "structural_count": {"type": "string"}},
            },
        },
        "summary": {"type": "string"},
        "perceived_gender": {"type": "string", "enum": ["male", "female", "unknown"]},
    },
    "$defs": {
        "region": {
            "type": "object", "additionalProperties": False, "required": ["status", "style", "features"],
            "properties": {
                "status": {"type": "string", "enum": sorted(STATUSES)},
                "style": {"type": "string"},
                "features": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
            },
        }
    },
}


def clean_text(text: str) -> str:
    """清除结构描述中的颜色词，保留「金属」等材质词。"""
    masked = str(text or "").replace("金属", "\u0001METAL\u0001")
    masked = _COLOR_RE_1.sub("", masked)
    masked = _COLOR_RE_2.sub("", masked)
    return masked.replace("\u0001METAL\u0001", "金属")


def clean_structure(desc: dict[str, Any]) -> dict[str, Any]:
    """深拷贝并清洗 Schema v2.5 中的自由文本字段。"""
    out = copy.deepcopy(desc)
    out["summary"] = clean_text(desc.get("summary", ""))
    for reg in REGIONS:
        item = out["regions"][reg]
        item["style"] = clean_text(item.get("style", ""))
        item["features"] = [clean_text(x) for x in item.get("features", [])]
    for feat in out.get("distinctive", []):
        feat["text"] = clean_text(feat.get("text", ""))
        feat["structural_count"] = clean_text(feat.get("structural_count", ""))
    return out


def region_text(desc: dict[str, Any], region: str) -> str:
    """拼出单个 present 分区的检索文本。"""
    item = desc["regions"][region]
    if item.get("status") != "present":
        return ""
    parts = [item.get("style", "")] + list(item.get("features", []))
    return "；".join(x.strip() for x in parts if x.strip() and x.strip() not in EMPTY_STYLE)


def unified_text(desc: dict[str, Any]) -> str:
    """拼出完整 8 分区 + distinctive 检索文本。"""
    parts = [x.get("text", "").strip() for x in desc.get("distinctive", []) if x.get("text", "").strip()]
    parts.extend(region_text(desc, r) for r in REGIONS if region_text(desc, r))
    return "；".join(parts)


def core_text(desc: dict[str, Any]) -> str:
    """仅拼出抗手套遮挡的核心躯干分区（领口/肩/前胸/腰）。"""
    return "；".join(region_text(desc, r) for r in CORE_REGIONS if region_text(desc, r))


def check_desc(desc: object) -> str | None:
    """校验 Schema v2.5 Query JSON 字段与枚举是否完整合法。"""
    if not isinstance(desc, dict):
        return "结果不是 JSON 对象"
    need = ("front_length", "back_extension", "hem_boundary_certain", "color_layout",
            "regions", "distinctive", "summary", "perceived_gender")
    miss = [k for k in need if k not in desc]
    if miss:
        return "缺少字段: " + ",".join(miss)
    if not isinstance(desc["front_length"], str) or not isinstance(desc["back_extension"], str) or desc["front_length"] not in LENGTHS or desc["back_extension"] not in BACK_EXT:
        return "长度或延伸枚举非法"
    if not isinstance(desc["hem_boundary_certain"], bool):
        return "hem_boundary_certain 必须为布尔值"
    if not isinstance(desc["perceived_gender"], str) or desc["perceived_gender"] not in {"male", "female", "unknown"}:
        return "perceived_gender 非法"
    cl = desc["color_layout"]
    if not isinstance(cl, dict) or not isinstance(cl.get("pattern_type"), str) or not isinstance(cl.get("metal_accent"), str) or cl.get("pattern_type") not in PATTERNS or cl.get("metal_accent") not in METALS:
        return "color_layout 枚举必须为合法字符串"
    regs = desc["regions"]
    if not isinstance(regs, dict) or set(regs) != set(REGIONS):
        return "regions 必须恰好包含 8 个分区"
    for r in REGIONS:
        v = regs[r]
        if not isinstance(v, dict) or not isinstance(v.get("status"), str) or v.get("status") not in STATUSES:
            return f"分区状态非法: {r}"
        if not isinstance(v.get("style"), str) or not isinstance(v.get("features"), list) or len(v["features"]) > 4:
            return f"分区文本格式非法: {r}"
    return None


def parse_top3(content: str) -> dict[str, Any]:
    """容错提取 VLM 返回的 Top-3 JSON。"""
    text = (content or "").strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.S | re.I)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a >= 0 and b > a:
            return json.loads(text[a : b + 1])
        raise


def check_top3(data: object, topn: int = 9) -> str | None:
    """校验视觉精排 Top-3 返回是否合法且不重复。"""
    if not isinstance(data, dict) or not isinstance(data.get("top3"), list) or len(data["top3"]) != 3:
        return "top3 必须是长度为 3 的数组"
    ids = []
    for item in data["top3"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), int) or not isinstance(item.get("reason"), str):
            return "top3 元素格式非法"
        if not (1 <= item["id"] <= topn) or not item["reason"].strip():
            return "top3 id 越界或 reason 为空"
        ids.append(item["id"])
    return "top3 id 重复" if len(set(ids)) != 3 else None


_COLOR_FAMILY_RULES = (
    ("white", ("白", "乳", "象牙", "米", "银")),
    ("black", ("黑", "乌", "炭", "玄")),
    ("gray", ("灰", "银", "炭", "铅")),
    ("red", ("红", "绯", "酒", "玫", "粉", "珊瑚", "茜", "朱")),
    ("warm", ("黄", "金", "橙", "橘", "棕", "褐", "卡其", "驼", "米", "杏", "铜", "栗")),
    ("green", ("绿", "翠", "橄榄", "青")),
    ("blue", ("蓝", "青", "靛", "藏", "天", "湖", "宝")),
    ("purple", ("紫", "薰", "藕", "堇")),
)
_COLOR_SKIP = {"", "无", "未知", "无法判断", "无法确定"}


def _text_to_families(text: str) -> set[str]:
    s = str(text or "").strip()
    if s in _COLOR_SKIP:
        return set()
    fams = {fam for fam, keys in _COLOR_FAMILY_RULES if any(k in s for k in keys)}
    if "墨" in s and not (fams & {"green", "blue", "red", "purple"}):
        fams.add("black")
    return fams


def color_families(color_layout: dict[str, Any] | None) -> set[str]:
    """提取主副全部基础色族（容忍主副颠倒与邻近光照偏差）。"""
    if not isinstance(color_layout, dict):
        return set()
    texts = [color_layout.get("primary_color", "")] + list(color_layout.get("secondary_colors") or [])
    out: set[str] = set()
    for t in texts:
        out.update(_text_to_families(str(t)))
    return out


def primary_families(color_layout: dict[str, Any] | None) -> set[str]:
    """仅提取主色所在色族，用于判断混合组是否染过色。"""
    if not isinstance(color_layout, dict):
        return set()
    return _text_to_families(str(color_layout.get("primary_color", "")))


def undyeable_color_compatible(q_layout: dict[str, Any] | None, db_layout: dict[str, Any] | None) -> bool:
    """不可染装备色系核验：任一侧未提取出颜色则保守放行，否则要求主副色族有交集。"""
    qf = color_families(q_layout)
    df = color_families(db_layout)
    return True if (not qf or not df) else bool(qf & df)
