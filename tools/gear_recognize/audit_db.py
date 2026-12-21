"""零 Token 全 5 槽位装备建库质量体检工具（纯本地 CPU/Pillow/NumPy）。"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX_ROOT = ROOT / "data" / "gear_index"

SLOTS = ("body", "head", "hands", "legs", "feet")
LIMB_SLOTS = {"hands", "legs", "feet"}
_GEN_SIDE_RE = re.compile(r"(?<![内外两双左右前后])侧[边方面]?|[腰胸肩腕腿靴帽耳鬓]侧")
_EXPLICIT_LIMB_IO_RE = re.compile(r"外侧|内侧|正前|前中|后中|后跟|手背正中|掌心|内外双侧|双侧|两侧")
OPEN_TOE_KW = ("露趾", "鱼嘴", "露脚趾")
CLOSED_NAME_KW = ("尖头鞋", "长靴", "战靴", "皮靴", "短靴", "甲靴", "重靴", "护胫")
STRUCTURAL_CATS = {
    "waist_attachment_omitted",
    "ankle_on_bare_shin",
    "schema_or_empty",
    "eyes_face_occluded",
    "unknown_form",
    "finger_coverage_self_contradict",
    "non_clear_or_unknown",
    "hallucinated_occlusion_in_db",
    "open_toe_name_conflict",
}


def _load_group_names(groups_path: Path) -> dict[str, str]:
    if not groups_path.is_file():
        return {}
    raw = json.loads(groups_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else list(raw.values())
    names: dict[str, str] = {}
    for g in items:
        gk = g.get("group_key") or ("e%04d_m%03x" % (g["sid"], g["mask"]) if "sid" in g else "")
        if not gk:
            continue
        aliases = g.get("aliases") or []
        canon = g.get("canonical_name") or g.get("name") or (aliases[0].get("name") if aliases and isinstance(aliases[0], dict) else "")
        names[gk] = str(canon or "")
    return names


def _body_waist_cloth_ratio(crop_path: Path) -> float | None:
    if not crop_path.is_file():
        return None
    im = np.asarray(Image.open(crop_path).convert("RGB"))
    h, w, _ = im.shape
    r, g, b = im[:, :, 0].astype(int), im[:, :, 1].astype(int), im[:, :, 2].astype(int)
    non_bg = (r < 245) | (g < 245) | (b < 245)
    skin = non_bg & (r > 130) & (r > g) & (g > b) & ((r - b) > 18) & ((r - b) < 95) & (g > 90)
    cream = non_bg & (r > 205) & (g > 205) & (b > 170) & ((r - b) < 55)
    cloth = non_bg & (~skin) & (~cream)
    return float(cloth[int(h * 0.44) : int(h * 0.64), int(w * 0.18) : int(w * 0.82)].mean())


def _body_shin_cloth_ratio(render_path: Path) -> float | None:
    if not render_path.is_file():
        return None
    im = np.asarray(Image.open(render_path).convert("RGB"))
    h, w, _ = im.shape
    left = im[:, : w // 2, :]
    lw = left.shape[1]
    r, g, b = left[:, :, 0].astype(int), left[:, :, 1].astype(int), left[:, :, 2].astype(int)
    non_bg = (r > 18) | (g > 18) | (b > 18)
    skin = non_bg & (r > 115) & (r > g) & (g > b) & ((r - b) > 15) & ((r - b) < 95)
    cloth = non_bg & (~skin)
    ys, ye = int(h * 0.65), int(h * 0.84)
    xs, xe = int(lw * 0.15), int(lw * 0.85)
    denom = int(non_bg[ys:ye, xs:xe].sum())
    return float(cloth[ys:ye, xs:xe].sum()) / max(denom, 1)


def _entry(rec: dict[str, Any], gnames: dict[str, str], reason: str) -> dict[str, str]:
    vid = str(rec.get("variant_id") or rec.get("key") or "")
    gk = str(rec.get("group_key") or "_".join(vid.split("_")[:2]))
    return {"variant_id": vid, "group_key": gk, "canonical_name": gnames.get(gk, ""), "reason": reason}


def _audit_body(rec: dict[str, Any], d: dict[str, Any], gnames: dict[str, str], out: dict[str, list], ctx: dict[str, Path | None]) -> None:
    if not str(d.get("summary") or "").strip() or not isinstance(d.get("regions"), dict):
        out["schema_or_empty"].append(_entry(rec, gnames, "summary 为空或缺少 regions"))
    vid = str(rec.get("variant_id") or rec.get("key") or "")
    fl = str(d.get("front_length") or "")
    waist_txt = json.dumps((d.get("regions") or {}).get("waist") or {}, ensure_ascii=False)
    if fl in ("及腰", "超短露腰") and any(k in waist_txt for k in ("无腰带", "无束带", "自然收腰")):
        crops_dir = ctx.get("body_crops_dir")
        if crops_dir is not None:
            ratio = _body_waist_cloth_ratio(crops_dir / f"{vid}.jpg")
            if ratio is not None and ratio > 0.22:
                out["waist_attachment_omitted"].append(_entry(rec, gnames, f"hip_cloth={ratio:.3f} (>0.22)"))
    if fl == "及踝":
        r1024_dir = ctx.get("body_r1024_dir")
        if r1024_dir is not None:
            ratio = _body_shin_cloth_ratio(r1024_dir / f"{vid}.jpg")
            if ratio is not None and ratio < 0.25:
                out["ankle_on_bare_shin"].append(_entry(rec, gnames, f"shin_cloth={ratio:.3f} (<0.25)"))


def _free_text(d: dict[str, Any]) -> str:
    """仅拼接自由文本字段，排除 Schema 枚举值（如单侧或双侧鬓角）造成的误报。"""
    parts: list[str] = [str(d.get("summary") or "")]
    for feat in d.get("distinctive") or []:
        if isinstance(feat, dict):
            parts.append(str(feat.get("text") or ""))
            parts.append(str(feat.get("structural_count") or ""))
    for reg in (d.get("regions") or {}).values():
        if isinstance(reg, dict):
            parts.append(str(reg.get("style") or ""))
            parts.extend(str(x) for x in (reg.get("features") or []))
    return "；".join(parts)


def _audit_vagueness(slot: str, rec: dict[str, Any], d: dict[str, Any], gnames: dict[str, str], out: dict[str, list]) -> None:
    # 实测 50 件配对实验证实强迫左右翻转率达 37.5%、微观数量一致率仅 33.3%，故仅审计肢体槽位缺外侧/内侧/正面/后跟/双侧锚点。
    if slot not in LIMB_SLOTS:
        return
    txt = _free_text(d)
    if _GEN_SIDE_RE.search(txt) and not _EXPLICIT_LIMB_IO_RE.search(txt):
        out["generic_side_no_anchor"].append(_entry(rec, gnames, "笼统侧边/部位侧且缺外侧/内侧/正面/后跟/双侧锚点"))


def _audit_head(rec: dict[str, Any], d: dict[str, Any], gnames: dict[str, str], out: dict[str, list]) -> None:
    ef = ((d.get("regions") or {}).get("eyes_face") or {}).get("status", "")
    if ef == "occluded":
        out["eyes_face_occluded"].append(_entry(rec, gnames, "regions.eyes_face.status=occluded"))
    if any("无法判断" in str(d.get(k) or "") for k in ("headgear_form", "mount_position", "coverage_scope")):
        out["unknown_form"].append(_entry(rec, gnames, "形态/位置/包覆枚举含无法判断"))


def _audit_legs(rec: dict[str, Any], d: dict[str, Any], gnames: dict[str, str], out: dict[str, list]) -> None:
    occ = str(d.get("occlusion_state") or "")
    if occ and occ != "clear":
        out["hallucinated_occlusion_in_db"].append(_entry(rec, gnames, f"occlusion_state={occ}"))
    if "leg_coverage" not in d:
        out["missing_leg_coverage"].append(_entry(rec, gnames, "缺少显式 leg_coverage 字段"))


def _audit_feet(rec: dict[str, Any], d: dict[str, Any], gnames: dict[str, str], out: dict[str, list]) -> None:
    vid = str(rec.get("variant_id") or rec.get("key") or "")
    gk = str(rec.get("group_key") or "_".join(vid.split("_")[:2]))
    name = gnames.get(gk, "")
    tv = json.dumps((d.get("regions") or {}).get("toe_vamp") or {}, ensure_ascii=False)
    if any(k in tv for k in OPEN_TOE_KW) and not any(n in tv for n in ("不露趾", "无露趾")):
        if any(k in name for k in CLOSED_NAME_KW):
            out["open_toe_name_conflict"].append(_entry(rec, gnames, f"toe_vamp 含露趾但名称含包头词: {name}"))
    if "toe_coverage" not in d:
        out["missing_toe_coverage"].append(_entry(rec, gnames, "缺少显式 toe_coverage 字段"))
    occ = str(d.get("occlusion_state") or "")
    if (occ and occ != "clear") or any("无法判断" in str(d.get(k) or "") for k in ("footwear_form", "shaft_height", "heel_sole")):
        out["non_clear_or_unknown"].append(_entry(rec, gnames, f"occ={occ} 或枚举含无法判断"))


def _audit_hands(rec: dict[str, Any], d: dict[str, Any], gnames: dict[str, str], out: dict[str, list]) -> None:
    fc = str(d.get("finger_coverage") or "")
    fg = (d.get("regions") or {}).get("fingers") or {}
    fg_st = fg.get("status", "")
    fg_txt = str(fg.get("style") or "") + " ".join(str(x) for x in (fg.get("features") or []))
    is_manicure = d.get("handwear_form") == "美甲或甲片" or any(k in fg_txt for k in ("美甲", "甲片", "指甲"))
    if (fc == "不包裹手指" and fg_st == "present" and not is_manicure) or (fc == "全指包裹" and fg_st == "absent"):
        out["finger_coverage_self_contradict"].append(_entry(rec, gnames, f"finger_coverage={fc} vs fingers.status={fg_st}"))
    vis = str(d.get("visibility_state") or "")
    if (vis and vis != "clear") or any("无法判断" in str(d.get(k) or "") for k in ("handwear_form", "coverage_length", "finger_coverage")):
        out["non_clear_or_unknown"].append(_entry(rec, gnames, f"vis={vis} 或枚举含无法判断"))


def audit_slot_records(
    slot: str,
    records: list[dict[str, Any]],
    group_names: dict[str, str] | None = None,
    body_crops_dir: Path | None = None,
    body_r1024_dir: Path | None = None,
) -> dict[str, Any]:
    """对单个槽位的 DB 描述列表执行零 Token 结构与图像一致性体检。"""
    gnames = group_names or {}
    anomalies: dict[str, list[dict[str, str]]] = defaultdict(list)
    ctx = {"body_crops_dir": body_crops_dir, "body_r1024_dir": body_r1024_dir}
    for rec in records:
        d = rec.get("description") or rec.get("parsed") or {}
        if slot == "body":
            _audit_body(rec, d, gnames, anomalies, ctx)
        elif slot == "head":
            _audit_head(rec, d, gnames, anomalies)
        elif slot == "legs":
            _audit_legs(rec, d, gnames, anomalies)
        elif slot == "feet":
            _audit_feet(rec, d, gnames, anomalies)
        elif slot == "hands":
            _audit_hands(rec, d, gnames, anomalies)
        _audit_vagueness(slot, rec, d, gnames, anomalies)
    return {"slot": slot, "total_variants": len(records), "anomalies": dict(anomalies)}


def _estimate_cost(n_variants: int) -> tuple[int, float]:
    """按单变体约 2,600 input/output tokens、DeepSeek Flash 估算成本（人民币）。"""
    tokens = n_variants * 2600
    # 估算综合单价约 1.5 元 / 百万 tokens（含图片输入与 JSON 输出）
    rmb = round(tokens / 1_000_000 * 1.5, 2)
    return tokens, rmb


def _render_report(results: dict[str, dict[str, Any]], index_root: Path) -> str:
    lines = [
        "# 全 5 槽位建库质量体检报告（零 Token 离线审计）",
        "",
        f"- 索引目录：`{index_root}`",
        "- 说明：`body`（1,930 变体）是唯一仍由本地小模型 `Qwen3-VL-4B` 生成的建库索引；其余 4 槽位均由 DeepSeek VLM 生成。",
        "",
        "## 1. 各槽位异常汇总",
        "",
        "| 槽位 | 总变体数 | 异常类别 | 命中数 | 占比 | 代表样本 |",
        "| --- | ---: | --- | ---: | ---: | --- |",
    ]
    plan_a_vids: set[str] = set()
    for slot in SLOTS:
        res = results[slot]
        tot = max(res["total_variants"], 1)
        anom = res["anomalies"]
        if not anom:
            lines.append(f"| `{slot}` | {res['total_variants']} | 无 | 0 | 0.0% | - |")
            continue
        for cat, items in sorted(anom.items()):
            cnt = len(items)
            if cat in STRUCTURAL_CATS:
                for it in items:
                    plan_a_vids.add(f"{slot}:{it['variant_id']}")
            sample = ", ".join(f"`{x['variant_id']}`({x['canonical_name']})" for x in items[:3])
            lines.append(f"| `{slot}` | {res['total_variants']} | `{cat}` | {cnt} | {cnt / tot * 100:.1f}% | {sample} |")

    pa_n = len(plan_a_vids)
    pa_tok, pa_rmb = _estimate_cost(pa_n)
    pb_n = (
        results["body"]["total_variants"]
        + results["feet"]["total_variants"]
        + results["legs"]["total_variants"]
        + len({it["variant_id"] for c, lst in results["head"]["anomalies"].items() if c in STRUCTURAL_CATS for it in lst})
        + len({it["variant_id"] for c, lst in results["hands"]["anomalies"].items() if c in STRUCTURAL_CATS for it in lst})
    )
    pb_tok, pb_rmb = _estimate_cost(pb_n)
    lines.extend([
        "",
        "## 2. 修复方案与 Token / 成本估算",
        "",
        f"- **方案 A（定向修高危硬伤）**：仅重跑结构性错误变体，去重共 **`{pa_n}`** 个变体，约 `{pa_tok / 10000:.1f}` 万 tokens（约 **¥{pa_rmb}**）。",
        f"- **方案 B（核心大改）**：`body`（1930 全量从 Qwen3-VL-4B 升级到 DeepSeek）+ `feet`（963 全量补显式 `toe_coverage`）+ `legs`（1185 全量补显式 `leg_coverage` 与 `clear`）+ `head`/`hands` 定向修硬伤，共 **`{pb_n}`** 个变体，约 `{pb_tok / 10000:.1f}` 万 tokens（约 **¥{pb_rmb}**）。",
        "",
        "### 复跑审计",
        "",
        "```powershell",
        "python -m tools.gear_recognize.audit_db --index-root data/gear_index --out-dir reports",
        "```",
    ])
    return "\n".join(lines) + "\n"


def run_audit(index_root: Path, bench_dir: Path | None, out_dir: Path | None) -> dict[str, dict[str, Any]]:
    """扫描全部 5 个槽位并可选输出 anomalies JSON 与 Markdown 报告。"""
    results: dict[str, dict[str, Any]] = {}
    body_r1024 = (bench_dir / "phase3_body" / "renders_1024") if bench_dir else None
    for slot in SLOTS:
        sdir = index_root / slot
        desc_path = sdir / "descriptions.jsonl"
        records = [json.loads(ln) for ln in desc_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gnames = _load_group_names(sdir / "groups.json")
        results[slot] = audit_slot_records(
            slot,
            records,
            group_names=gnames,
            body_crops_dir=(sdir / "front_crops") if slot == "body" else None,
            body_r1024_dir=body_r1024 if slot == "body" else None,
        )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "db_audit_anomalies.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "db_audit_report.md").write_text(_render_report(results, index_root), encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="零 Token 全 5 槽位建库质量体检工具")
    ap.add_argument("--index-root", default=str(DEFAULT_INDEX_ROOT))
    ap.add_argument("--bench-dir", default="", help="可选：原始建库基准目录（含 phase3_body 等子目录）")
    ap.add_argument("--out-dir", default="", help="可选：异常 JSON 与 Markdown 报告输出目录")
    args = ap.parse_args()
    bench = Path(args.bench_dir) if args.bench_dir else None
    out = Path(args.out_dir) if args.out_dir else None
    results = run_audit(Path(args.index_root), bench, out)
    summary = {s: {k: len(v) for k, v in r["anomalies"].items()} for s, r in results.items()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
