"""整套幻化五部位两阶段并行识别（Stage 1 HEAD+BODY+FEET → Stage 2 HANDS+LEGS，保留物理占位检查与 3×2 总览图）。"""
from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from .eqp_conflict import check_slot_occupied, get_group_eqp_meta
from .retrieval import _load_font
from .vlm_client import VlmConfig

SLOT_LABELS = {"head": "头部 HEAD", "body": "上衣 BODY", "hands": "手部 HANDS", "legs": "下装 LEGS", "feet": "鞋靴 FEET"}
SLOT_ORDER = ("head", "body", "hands", "legs", "feet")
CROP_KEYS = {"head": "head_crop", "body": "body_crop", "hands": "hands_crop", "legs": "legs_crop", "feet": "feet_crop"}


def slot_meta_and_desc(index_dir: Path, group_key: str, variant_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """读取指定候选组的 EQP 元数据与结构化 DB 描述。"""
    meta = get_group_eqp_meta(index_dir, group_key)
    desc: dict[str, Any] | None = None
    desc_path = index_dir / "descriptions.jsonl"
    if variant_id and desc_path.is_file():
        with desc_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if (rec.get("key") or rec.get("variant_id")) == variant_id:
                    desc = rec.get("description")
                    break
    return meta, desc


def format_body_summary(desc: dict[str, Any] | None) -> str:
    """将 BODY DB 结构化描述压缩为供下游先验使用的短摘要。"""
    if not desc:
        return ""
    reg = desc.get("regions") or {}
    return (
        f"front_length={desc.get('front_length', '')}; back_extension={desc.get('back_extension', '')}; "
        f"sleeves={(reg.get('sleeves') or {}).get('style', '') or (reg.get('sleeves') or {}).get('status')}; "
        f"waist={(reg.get('waist') or {}).get('style', '') or (reg.get('waist') or {}).get('status')}; "
        f"hem={(reg.get('hem') or {}).get('style', '') or (reg.get('hem') or {}).get('status')}"
    )


def occupied_result(slot: str, image_path: Path, vcfg: VlmConfig, reason: str, prior_name: str) -> dict[str, Any]:
    return {
        "ok": True,
        "slot": slot,
        "occluded": True,
        "hard_to_identify": True,
        "hard_to_identify_reason": reason,
        "occupied_by": prior_name,
        "image": str(image_path),
        "vlm_backend": vcfg.backend,
        "top3": [],
        "message": reason,
        "elapsed_sec": 0.0,
    }


def _top1_info(res: dict[str, Any] | None) -> dict[str, Any] | None:
    if not res or not res.get("ok") or res.get("occluded"):
        return None
    top3 = res.get("top3") or []
    return top3[0] if top3 else None


def _draw_slot_tile(canvas: Image.Image, draw: ImageDraw.ImageDraw, x0: int, y0: int,
                    slot: str, res: dict[str, Any], index_root: Path) -> None:
    tile_w, tile_h = 460, 320
    draw.rectangle([x0 + 4, y0 + 4, x0 + tile_w - 4, y0 + tile_h - 4], fill=(252, 252, 254), outline=(210, 214, 222), width=2)
    f_title = _load_font(22)
    f_body = _load_font(18)
    draw.text((x0 + 16, y0 + 12), SLOT_LABELS[slot], fill=(35, 45, 65), font=f_title)
    crop_str = str(res.get(CROP_KEYS[slot]) or "")
    top1 = _top1_info(res)
    img_box = (200, 220)
    if crop_str and Path(crop_str).is_file():
        with Image.open(crop_str) as raw:
            im = ImageOps.contain(raw.convert("RGB"), img_box, Image.Resampling.LANCZOS)
        canvas.paste(im, (x0 + 16 + (200 - im.width) // 2, y0 + 48 + (220 - im.height) // 2))
    if top1:
        ren_path = index_root / slot / "front_crops" / f"{top1['variant_id']}.jpg"
        if ren_path.is_file():
            with Image.open(ren_path) as raw_r:
                ren = ImageOps.contain(raw_r.convert("RGB"), img_box, Image.Resampling.LANCZOS)
            canvas.paste(ren, (x0 + 236 + (200 - ren.width) // 2, y0 + 48 + (220 - ren.height) // 2))
        name = str(top1.get("name") or "")[:18]
        draw.text((x0 + 16, y0 + 278), f"#1 {name}", fill=(25, 110, 65), font=f_body)
    else:
        msg = str(res.get("message") or res.get("hard_to_identify_reason") or "遮挡/未识别")[:22]
        draw.text((x0 + 16, y0 + 278), msg, fill=(165, 95, 30), font=f_body)


def make_outfit_summary_image(slots: dict[str, dict[str, Any]], conflicts: list[dict[str, Any]],
                              index_root: Path, dest: Path) -> Path:
    """将 5 部位裁剪图与 Top-1 渲染拼成 3×2 总览 PNG（第 6 格展示运行与物理占位摘要）。"""
    tile_w, tile_h = 460, 320
    canvas = Image.new("RGB", (3 * tile_w, 2 * tile_h), (238, 240, 245))
    draw = ImageDraw.Draw(canvas)
    for idx, slot in enumerate(SLOT_ORDER):
        r, c = divmod(idx, 3)
        _draw_slot_tile(canvas, draw, c * tile_w, r * tile_h, slot, slots.get(slot) or {}, index_root)
    x0, y0 = 2 * tile_w, tile_h
    draw.rectangle([x0 + 4, y0 + 4, x0 + tile_w - 4, y0 + tile_h - 4], fill=(246, 248, 252), outline=(210, 214, 222), width=2)
    f_title = _load_font(22)
    f_small = _load_font(16)
    draw.text((x0 + 18, y0 + 14), "整套识别摘要", fill=(35, 45, 65), font=f_title)
    hits = sum(1 for s in SLOT_ORDER if _top1_info(slots.get(s)))
    draw.text((x0 + 18, y0 + 56), f"已识别部位：{hits}/5", fill=(50, 62, 85), font=f_small)
    if conflicts:
        yy = y0 + 92
        for item in conflicts[:5]:
            draw.text((x0 + 18, yy), f"• {item.get('rule', '')}: {str(item.get('hint', ''))[:16]}", fill=(145, 85, 30), font=f_small)
            yy += 28
    else:
        draw.text((x0 + 18, y0 + 92), "无连体/隐藏硬冲突", fill=(85, 95, 115), font=f_small)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest


def _run_slot_safe(slot: str, image_path: Path, vcfg: VlmConfig, fn: Any) -> dict[str, Any]:
    """隔离单部位识别异常，避免单个部位失败拖垮整套 5 部位结果。"""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        msg = f"识别异常：{exc}"
        return {
            "ok": False,
            "slot": slot,
            "occluded": True,
            "hard_to_identify": True,
            "hard_to_identify_reason": msg,
            "image": str(image_path),
            "vlm_backend": vcfg.backend,
            "top3": [],
            "message": msg,
            "elapsed_sec": 0.0,
        }


def recognize_outfit(image_path: Path, index_root: Path, models_dir: Path, out_dir: Path, vcfg: VlmConfig) -> dict[str, Any]:
    """执行五部位两阶段并行识别并返回汇总 JSON 与 3×2 总览 PNG。"""
    from . import recognize as rec

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    conflicts: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        fut_head = ex.submit(_run_slot_safe, "head", image_path, vcfg, lambda: rec.recognize_head(image_path, index_root / "head", models_dir, out_dir, vcfg))
        fut_body = ex.submit(_run_slot_safe, "body", image_path, vcfg, lambda: rec.recognize_body(image_path, index_root / "body", models_dir, out_dir, vcfg))
        fut_feet = ex.submit(_run_slot_safe, "feet", image_path, vcfg, lambda: rec.recognize_feet(image_path, index_root / "feet", models_dir, out_dir, vcfg))
        head_res = fut_head.result()
        body_res = fut_body.result()
        feet_res = fut_feet.result()

    b_top1 = _top1_info(body_res)
    b_meta, b_desc = slot_meta_and_desc(index_root / "body", b_top1["group_key"], b_top1["variant_id"]) if b_top1 else (None, None)
    b_summary = format_body_summary(b_desc)
    b_crop_cand = (index_root / "body" / "front_crops" / f"{b_top1['variant_id']}.jpg") if b_top1 else None
    b_crop = b_crop_cand if (b_crop_cand and b_crop_cand.is_file()) else None
    b_prior = {"name": b_top1["name"], "group_key": b_top1["group_key"], "variant_id": b_top1["variant_id"], "summary": b_summary, "meta": b_meta, "desc": b_desc} if b_top1 else None
    pre_body = (b_prior, b_crop, b_summary)

    h_occ = check_slot_occupied(b_meta, "glv")
    l_occ = check_slot_occupied(b_meta, "dwn")
    if h_occ:
        conflicts.append({"rule": "BODY_OCCUPIES_HANDS", "reranked": False, "hint": h_occ})
    if l_occ:
        conflicts.append({"rule": "BODY_OCCUPIES_LEGS", "reranked": False, "hint": l_occ})

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_h = None if h_occ else ex.submit(_run_slot_safe, "hands", image_path, vcfg, lambda: rec.recognize_hands(image_path, index_root / "hands", models_dir, out_dir, vcfg, precomputed_body=pre_body))
        fut_l = None if l_occ else ex.submit(_run_slot_safe, "legs", image_path, vcfg, lambda: rec.recognize_legs(image_path, index_root / "legs", models_dir, out_dir, vcfg, precomputed_body=pre_body))
        hands_res = occupied_result("hands", image_path, vcfg, h_occ, b_top1["name"] if b_top1 else "") if h_occ else fut_h.result()
        legs_res = occupied_result("legs", image_path, vcfg, l_occ, b_top1["name"] if b_top1 else "") if l_occ else fut_l.result()

    slots = {"head": head_res, "body": body_res, "hands": hands_res, "legs": legs_res, "feet": feet_res}
    summary_path = make_outfit_summary_image(slots, conflicts, index_root, out_dir / f"gear_outfit_{int(time.time() * 1000)}.png")
    return {
        "ok": True,
        "slot": "outfit",
        "image": str(image_path),
        "vlm_backend": vcfg.backend,
        "slots": slots,
        "conflicts": conflicts,
        "comparison_image": str(summary_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }
