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
1. 用户消息会标注各编号的染色能力（「可染」或「不可染」）：对「可染」候选必须完全当作无色结构线稿，严禁因为某候选素模默认底色恰好与图1染色后的颜色（如同为纯白或纯黑）一致而加分；若结构高度匹配但颜色完全相反，可染候选依然优先。对「不可染」候选，游戏内无法染色，除正常光照或滤镜轻微偏色外，主副底色必须与图1大致一致，若图1明显染成了截然不同的色系（如纯白对比深红/深蓝不可染版）应淘汰该不可染候选。图1里的首饰、头发、武器及其他部位装备全部忽略。若玩家佩戴了长袖手套覆盖上衣袖子，不要因袖长差异直接否定无袖/短袖候选，优先对齐领型、肩胸装饰、腰部结构与下摆。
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
    for field, allowed in (("front_length", LENGTHS), ("back_extension", BACK_EXT)):
        val = desc.get(field)
        if not isinstance(val, str) or val not in allowed:
            return enum_field_error(field, val, allowed)
    if not isinstance(desc["hem_boundary_certain"], bool):
        return f"hem_boundary_certain 必须为布尔值，实际为 {desc['hem_boundary_certain']!r}"
    if not isinstance(desc["perceived_gender"], str) or desc["perceived_gender"] not in _GENDERS:
        return enum_field_error("perceived_gender", desc.get("perceived_gender"), _GENDERS)
    cl_error = color_layout_error(desc["color_layout"])
    if cl_error:
        return cl_error
    regs = desc["regions"]
    if not isinstance(regs, dict) or set(regs) != set(REGIONS):
        return "regions 必须恰好包含 8 个分区"
    for r in REGIONS:
        v = regs[r]
        if not isinstance(v, dict) or not isinstance(v.get("status"), str) or v.get("status") not in STATUSES:
            return f"分区状态非法: {r} 实际为 {(v or {}).get('status')!r}"
        if not isinstance(v.get("style"), str) or not isinstance(v.get("features"), list) or len(v["features"]) > 4:
            return f"分区文本格式非法: {r}"
    return None


def parse_json_object(content: str) -> Any:
    """容错提取 JSON 对象：支持去除 Markdown 代码围栏与前后说明文本。"""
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


def parse_top3(content: str) -> dict[str, Any]:
    """容错提取 VLM 返回的 Top-3 JSON。"""
    return parse_json_object(content)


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
_GENDERS = {"male", "female", "unknown"}
_NEG_METAL_PREFIX = ("无", "没有", "不含", "未见", "none", "no ")
_PATTERN_ALIASES = {
    "纯色": "纯色", "单色": "纯色", "素色": "纯色",
    "双色拼接": "双色拼接", "双色": "双色拼接", "拼色": "双色拼接", "拼接": "双色拼接", "多色": "双色拼接", "三色": "双色拼接",
    "撞色滚边": "撞色滚边", "滚边": "撞色滚边", "撞色": "撞色滚边",
    "条纹": "条纹", "竖条纹": "条纹", "横条纹": "条纹",
    "格纹": "格纹", "格子": "格纹", "方格": "格纹", "棋盘格": "格纹", "菱格": "格纹", "菱形": "格纹", "千鸟": "格纹",
    "印花暗纹": "印花暗纹", "暗纹": "印花暗纹", "印花": "印花暗纹", "花纹": "印花暗纹",
    "渐变": "渐变", "渐变色": "渐变",
    "无法判断": "无法判断", "无法确定": "无法判断", "未知": "无法判断", "不确定": "无法判断",
}
_METAL_ALIASES = {
    "无": "无", "无金属": "无", "没有金属": "无", "不含金属": "无",
    "金色": "金色", "金": "金色", "黄金": "金色", "玫瑰金": "金色", "黄铜": "金色",
    "银色": "银色", "银": "银色",
    "深色金属": "深色金属", "深色": "深色金属", "黑金属": "深色金属", "暗色金属": "深色金属",
    "青铜": "深色金属", "古铜": "深色金属", "铜": "深色金属", "黑铁": "深色金属", "暗铁": "深色金属", "枪灰": "深色金属", "铁": "深色金属",
    "混合": "混合", "金银": "混合", "金加银": "混合", "mixed": "混合",
    "无法判断": "无法判断", "无法确定": "无法判断", "未知": "无法判断", "不确定": "无法判断",
}
_GENDER_ALIASES = {
    "male": "male", "m": "male", "男": "male", "男性": "male", "男装": "male",
    "female": "female", "f": "female", "女": "female", "女性": "female", "女装": "female",
    "unknown": "unknown", "unisex": "unknown", "未知": "unknown", "无法判断": "unknown", "通用": "unknown", "中性": "unknown",
}
_STATUS_ALIASES = {
    "present": "present", "visible": "present", "可见": "present", "有": "present",
    "absent": "absent", "none": "absent", "缺失": "absent", "无": "absent", "不可见": "absent",
    "occluded": "occluded", "hidden": "occluded", "遮挡": "occluded", "被遮挡": "occluded",
}
_PAREN_TAIL_RE = re.compile(r"[（(][^）)]*[）)]\s*$")


def enum_field_error(field: str, value: Any, allowed: set[str]) -> str:
    """生成统一的枚举错误文案（字段名 + 允许值 + 实际值）。"""
    return f"{field} 须为字符串枚举（{'/'.join(sorted(allowed))}），实际为 {value!r}"


def _first_text(value: Any) -> Any:
    if isinstance(value, list):
        return next((item.strip() for item in value if isinstance(item, str) and item.strip()), "")
    if isinstance(value, str):
        return value.strip().strip('"').strip("'").strip("“”")
    return value


def _canonical_enum(value: Any, aliases: dict[str, str], neg_prefix: tuple[str, ...] = ()) -> Any:
    text = _first_text(value)
    if not isinstance(text, str) or not text:
        return text
    if text in set(aliases.values()):
        return text
    low = text.lower()
    if neg_prefix and any(low.startswith(p) for p in neg_prefix):
        return "无"
    for alias, target in sorted(aliases.items(), key=lambda item: len(item[0]), reverse=True):
        if alias.lower() in low:
            return target
    return text


def coerce_enum_value(value: Any, allowed: set[str], aliases: dict[str, str] | None = None) -> Any:
    """将 VLM 枚举收敛至 allowed：支持列表首项、去括号说明、别名映射与复合「或」枚举唯一匹配。"""
    text = _first_text(value)
    if not isinstance(text, str) or not text:
        return text
    if text in allowed:
        return text
    stripped = _PAREN_TAIL_RE.sub("", text).strip()
    if stripped in allowed:
        return stripped
    low = text.lower()
    if aliases:
        if low in aliases and aliases[low] in allowed:
            return aliases[low]
        for alias, target in sorted(aliases.items(), key=lambda item: len(item[0]), reverse=True):
            if alias.lower() in low and target in allowed:
                return target
    # 对「短靴或中筒靴」「头花发卡或蝴蝶结」等复合枚举做子项精确/包含唯一匹配
    if stripped:
        hits = []
        for cand in allowed:
            parts = [p.strip() for p in cand.split("或") if p.strip()]
            if any(stripped == p or (len(stripped) >= 2 and (stripped in p or p in stripped)) for p in parts):
                hits.append(cand)
        if len(hits) == 1:
            return hits[0]
    return text


def normalize_color_layout(value: Any) -> Any:
    """把 VLM 常见的枚举数组、带说明文字和 JSON 字符串收敛回 Schema 值。"""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    if isinstance(value, list):
        value = next((item for item in value if isinstance(item, dict)), value)
    if not isinstance(value, dict):
        return value
    out = dict(value)
    out["pattern_type"] = _canonical_enum(out.get("pattern_type"), _PATTERN_ALIASES)
    out["metal_accent"] = _canonical_enum(out.get("metal_accent"), _METAL_ALIASES, neg_prefix=_NEG_METAL_PREFIX)
    if "primary_color" in out:
        out["primary_color"] = _first_text(out["primary_color"])
    secondary = out.get("secondary_colors")
    if isinstance(secondary, str):
        out["secondary_colors"] = [secondary.strip()] if secondary.strip() else []
    elif isinstance(secondary, list):
        out["secondary_colors"] = [item.strip() for item in secondary if isinstance(item, str) and item.strip()]
    return out


_ENUM_FIELDS = (
    "front_length", "back_extension", "perceived_gender", "headgear_form", "mount_position",
    "coverage_scope", "visibility_state", "handwear_form", "coverage_length", "finger_coverage",
    "garment_form", "hem_length", "inner_legwear", "leg_coverage", "occlusion_state",
    "footwear_form", "shaft_height", "heel_sole", "toe_coverage",
)


def _normalize_bool(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "yes", "1", "是"}:
            return True
        if low in {"false", "no", "0", "否"}:
            return False
    return value


def _normalize_regions(regions: Any) -> Any:
    if not isinstance(regions, dict):
        return regions
    for region in regions.values():
        if not isinstance(region, dict):
            continue
        st = _first_text(region.get("status"))
        if isinstance(st, str):
            region["status"] = _STATUS_ALIASES.get(st.lower(), st.lower())
        style = region.get("style")
        if not isinstance(style, str):
            region["style"] = "" if style is None else str(_first_text(style))
        feats = region.get("features")
        if isinstance(feats, str):
            region["features"] = [feats.strip()] if feats.strip() else []
        elif isinstance(feats, list):
            cleaned = [str(x).strip() for x in feats if x is not None and str(x).strip()]
            region["features"] = cleaned[:4]
    return regions


def _normalize_distinctive(items: Any) -> Any:
    if not isinstance(items, list):
        return items
    out = []
    for raw in items[:5]:
        if isinstance(raw, dict):
            out.append({
                "region": str(raw.get("region") or ""),
                "text": str(raw.get("text") or ""),
                "structural_count": str(raw.get("structural_count") or ""),
            })
    return out


def normalize_vlm_desc(parsed: Any, enum_sets: dict[str, set[str]] | None = None) -> Any:
    """收敛 VLM 常见类型漂移：枚举数组、括号说明、布尔字符串、超长 features 与 color_layout 别名。"""
    if not isinstance(parsed, dict):
        return parsed
    for key in _ENUM_FIELDS:
        if key not in parsed:
            continue
        if isinstance(parsed[key], list):
            parsed[key] = _first_text(parsed[key])
        if key == "perceived_gender":
            parsed[key] = coerce_enum_value(parsed[key], _GENDERS, _GENDER_ALIASES)
        elif enum_sets and key in enum_sets:
            parsed[key] = coerce_enum_value(parsed[key], enum_sets[key])
        elif isinstance(parsed[key], str):
            parsed[key] = _PAREN_TAIL_RE.sub("", parsed[key]).strip() or parsed[key]
    if "hem_boundary_certain" in parsed:
        parsed["hem_boundary_certain"] = _normalize_bool(parsed["hem_boundary_certain"])
    if "color_layout" in parsed:
        parsed["color_layout"] = normalize_color_layout(parsed["color_layout"])
    if "regions" in parsed:
        parsed["regions"] = _normalize_regions(parsed["regions"])
    if "distinctive" in parsed:
        parsed["distinctive"] = _normalize_distinctive(parsed["distinctive"])
    if "summary" in parsed and not isinstance(parsed["summary"], str):
        parsed["summary"] = "" if parsed["summary"] is None else str(parsed["summary"])
    return parsed


def fallback_soft_enums(parsed: Any, slot_enums: dict[str, set[str]] | None = None) -> Any:
    """末次重试仍失败时，将不参与检索打分的非法软枚举安全降级为「无法判断」/「unknown」。"""
    if not isinstance(parsed, dict):
        return parsed
    out = copy.deepcopy(parsed)
    cl = out.get("color_layout")
    if isinstance(cl, dict):
        if cl.get("pattern_type") not in PATTERNS:
            cl["pattern_type"] = "无法判断"
        if cl.get("metal_accent") not in METALS:
            cl["metal_accent"] = "无法判断"
    if out.get("perceived_gender") not in _GENDERS:
        out["perceived_gender"] = "unknown"
    if slot_enums:
        for field, allowed in slot_enums.items():
            val = out.get(field)
            if field in out and (not isinstance(val, str) or val not in allowed):
                if "无法判断" in allowed:
                    out[field] = "无法判断"
    return out


def color_layout_error(color_layout: Any) -> str | None:
    """返回带字段名、实际值和允许值的 color_layout 校验错误。"""
    if not isinstance(color_layout, dict):
        return f"color_layout 须为对象，实际为 {type(color_layout).__name__}"
    for field, allowed in (("pattern_type", PATTERNS), ("metal_accent", METALS)):
        value = color_layout.get(field)
        if not isinstance(value, str) or value not in allowed:
            return enum_field_error(f"color_layout.{field}", value, allowed)
    return None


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
