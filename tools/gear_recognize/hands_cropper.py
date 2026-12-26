"""基于 CPU ViTPose 双肘/双腕关键点的 HANDS 手腕至指尖特写裁剪。"""
from __future__ import annotations

import math
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

from .cropper import _clamp_box, _estimate_pose_keypoints


def _hand_candidate(
    kps: list[tuple[float, float, float]],
    elbow_idx: int,
    wrist_idx: int,
    size: tuple[int, int],
) -> tuple[tuple[int, int, int, int], float] | None:
    w, h = size
    elbow, wrist = kps[elbow_idx], kps[wrist_idx]
    if wrist[2] < 0.20 or elbow[2] < 0.15:
        return None
    vx, vy = wrist[0] - elbow[0], wrist[1] - elbow[1]
    forearm = math.hypot(vx, vy)
    if forearm < max(12.0, 0.025 * min(w, h)):
        return None
    ux, uy = vx / forearm, vy / forearm
    nx, ny = -uy, ux
    cx, cy = wrist[0] + 0.16 * forearm * ux, wrist[1] + 0.16 * forearm * uy
    along_half = 0.55 * forearm
    perp_half = 0.32 * forearm
    half_x = abs(ux) * along_half + abs(nx) * perp_half
    half_y = abs(uy) * along_half + abs(ny) * perp_half
    box = _clamp_box((cx - half_x, cy - half_y, cx + half_x, cy + half_y), size)
    quality = float(wrist[2]) * 0.75 + float(elbow[2]) * 0.25
    return box, quality


def hands_candidates_from_keypoints(
    kps: list[tuple[float, float, float]],
    size: tuple[int, int],
) -> list[dict[str, Any]]:
    """返回左右手候选框，按关节置信度从高到低排序。"""
    out: list[dict[str, Any]] = []
    for side, ei, wi in (("left", 7, 9), ("right", 8, 10)):
        got = _hand_candidate(kps, ei, wi, size)
        if got:
            out.append({"side": side, "box": got[0], "quality": round(got[1], 4)})
    out.sort(key=lambda x: -x["quality"])
    return out


def hands_box_from_keypoints(
    kps: list[tuple[float, float, float]],
    size: tuple[int, int],
) -> tuple[tuple[int, int, int, int], bool]:
    """取置信度较高的一只手，按肘→腕方向外推手腕至指尖特写框。"""
    found = hands_candidates_from_keypoints(kps, size)
    if found:
        return found[0]["box"], False
    w, h = size
    return _clamp_box((0.08 * w, 0.35 * h, 0.92 * w, 0.92 * h), size), True


def hands_boxes_from_locator(payload: object, size: tuple[int, int]) -> list[dict[str, Any]]:
    """把 VLM 返回的 0..1000 归一化坐标转为像素框，按可见质量降序。"""
    if not isinstance(payload, dict) or not isinstance(payload.get("hands"), list):
        return []
    w, h = size
    out: list[dict[str, Any]] = []
    for item in payload["hands"]:
        if not isinstance(item, dict):
            continue
        box = item.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x0, y0, x1, y1 = (min(1000.0, max(0.0, float(v))) for v in box)
            quality = min(1.0, max(0.0, float(item.get("quality", 0.0))))
        except (TypeError, ValueError):
            continue
        if x1 - x0 < 8 or y1 - y0 < 8 or (x1 - x0) * (y1 - y0) > 450_000:
            continue
        px0, py0, px1, py1 = x0 * w / 1000, y0 * h / 1000, x1 * w / 1000, y1 * h / 1000
        pad_x, pad_y = 0.10 * (px1 - px0), 0.10 * (py1 - py0)
        out.append({
            "side": str(item.get("side", "unknown")),
            "box": _clamp_box((px0 - pad_x, py0 - pad_y, px1 + pad_x, py1 + pad_y), size),
            "raw_box": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            "quality": round(quality, 4),
            "note": str(item.get("note", ""))[:120],
        })
    out.sort(key=lambda x: (-x["quality"], -((x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]))))
    return out


def _resize_with_cap(crop: Image.Image, max_w: int, max_h: int, target_long: int,
                     max_upscale: float = 3.5, sharpen: bool = True) -> Image.Image:
    cw, ch = max(1, crop.width), max(1, crop.height)
    long_side = max(cw, ch)
    fit_scale = min(max_w / cw, max_h / ch)
    if long_side >= target_long:
        scale = fit_scale
    else:
        scale = min(fit_scale, max_upscale, target_long / long_side)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    out = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    if sharpen and scale > 1.35:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=3))
    return out


def _fit_hand_tile(crop: Image.Image, target_long: int = 400, canvas_size: int = 480,
                   max_upscale: float = 3.5, sharpen: bool = True) -> Image.Image:
    """将单手裁剪图等比缩放至目标尺度（小图受 max_upscale 上限保护），居中贴到白底画布。"""
    max_inner = canvas_size - 16
    resized = _resize_with_cap(crop, max_inner, max_inner, target_long=target_long, max_upscale=max_upscale, sharpen=sharpen)
    canvas = Image.new("RGB", (canvas_size, canvas_size), (255, 255, 255))
    canvas.paste(resized, ((canvas_size - resized.width) // 2, (canvas_size - resized.height) // 2))
    return canvas


def crop_hands_views(image_path: Path, models_dir: Path, work_dir: Path, vlm_cfg: Any = None) -> dict[str, Any]:
    """输出全身缩略图（<=1024）与自适应放大的最佳单手特写（供 VLM 与 DINOv3 共用）。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    src = Image.open(image_path).convert("RGB")
    full_img = src.copy()
    full_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    full_path = work_dir / "query_full.jpg"
    full_img.save(full_path, quality=92)
    w, h = src.size
    vitpose_dir = models_dir / "usyd-community--vitpose-base-simple"
    kps: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * 17
    box, fallback = _clamp_box((0.08 * w, 0.35 * h, 0.92 * w, 0.92 * h), (w, h)), True
    locator = "fallback"
    candidates: list[dict[str, Any]] = []
    boxes: list[tuple[int, int, int, int]] = []
    if vlm_cfg is not None:
        try:
            from .vlm_client import locate_hands_v25

            raw = locate_hands_v25(full_path, vlm_cfg)
            candidates = hands_boxes_from_locator(json.loads(raw["content"]), (w, h))
            if candidates:
                boxes = [c["box"] for c in candidates]
                box, fallback, locator = boxes[0], False, "vlm"
        except Exception:
            candidates = []
    if locator != "vlm" and vitpose_dir.exists():
        try:
            kps = _estimate_pose_keypoints(src, vitpose_dir)
            candidates = hands_candidates_from_keypoints(kps, (w, h))
            if candidates:
                boxes = [c["box"] for c in candidates]
                box, fallback, locator = boxes[0], False, "vitpose"
            else:
                box, fallback = hands_box_from_keypoints(kps, (w, h))
                locator = "vitpose_fallback"
        except Exception:
            pass
    if not boxes:
        boxes = [box]
    hands_path, core_path = work_dir / "hands_crop.png", work_dir / "hands_core.png"
    core_img = _fit_hand_tile(src.crop(boxes[0]), target_long=400, canvas_size=480, max_upscale=3.5, sharpen=True)
    core_img.save(core_path)
    core_img.save(hands_path)
    return {
        "full_path": full_path,
        "hands_path": hands_path,
        "core_path": core_path,
        "hands_box": list(box),
        "hands_boxes": [list(b) for b in boxes],
        "pose_fallback": fallback,
        "locator": locator,
        "locator_candidates": candidates,
    }
