"""基于 CPU ViTPose 的 BODY / LEGS / FEET / HEAD 紧裁剪及核心裁剪（带低置信度安全回退）。"""
from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

_VITPOSE_LOCK = threading.Lock()
_VITPOSE_CACHE: dict[str, tuple[Any, Any]] = {}


def _load_vitpose_cpu(vitpose_dir: Path) -> tuple[Any, Any]:
    """进程内线程安全单例加载 CPU ViTPose，避免多槽位重复读取权重。"""
    key = str(Path(vitpose_dir).resolve())
    with _VITPOSE_LOCK:
        cached = _VITPOSE_CACHE.get(key)
        if cached is not None:
            return cached
        _install_vitpose_pil_fallbacks()
        from transformers import VitPoseForPoseEstimation, VitPoseImageProcessorPil

        proc = VitPoseImageProcessorPil.from_pretrained(key, local_files_only=True)
        model = VitPoseForPoseEstimation.from_pretrained(key, local_files_only=True).eval()
        _VITPOSE_CACHE[key] = (proc, model)
        return _VITPOSE_CACHE[key]


def _install_vitpose_pil_fallbacks() -> None:
    """用 NumPy/Pillow 替代 SciPy 辅助函数，兼容精简 Python 运行时。"""
    import transformers.utils as transformers_utils

    orig_check = transformers_utils.is_scipy_available
    transformers_utils.is_scipy_available = lambda: False
    try:
        import transformers.models.vitpose.image_processing_pil_vitpose as vitpose_mod
    finally:
        transformers_utils.is_scipy_available = orig_check

    if getattr(vitpose_mod, "_ff14_glamour_patched", False):
        return

    def pil_warp_affine(src: np.ndarray, M: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        a, b, c = (float(x) for x in M[0])
        d, e, f = (float(x) for x in M[1])
        det = a * e - b * d
        if abs(det) < 1e-12:
            raise ValueError("仿射矩阵奇异")
        coeffs = tuple(float(x) for x in (e / det, -b / det, (b * f - e * c) / det, -d / det, a / det, (d * c - a * f) / det))
        arr = np.asarray(src)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr).transform((int(size[1]), int(size[0])), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR)
        return np.asarray(out)

    def numpy_gaussian(arr: np.ndarray, sigma: float = 0.8, radius: int | tuple[int, int] | None = None, axes: Any = None) -> np.ndarray:
        del axes
        rad = int(radius[0]) if isinstance(radius, tuple) else (int(radius) if radius is not None else max(1, round(4 * sigma)))
        coords = np.arange(-rad, rad + 1, dtype=np.float32)
        kernel = np.exp(-(coords ** 2) / (2 * sigma ** 2))
        kernel /= kernel.sum()
        out = np.asarray(arr, dtype=np.float32)
        for axis in (0, 1):
            pad = [(0, 0)] * out.ndim
            pad[axis] = (rad, rad)
            out = np.apply_along_axis(lambda vals: np.convolve(vals, kernel, mode="valid"), axis, np.pad(out, pad, mode="edge"))
        return out

    vitpose_mod.scipy_warp_affine = pil_warp_affine
    vitpose_mod.gaussian_filter = numpy_gaussian
    vitpose_mod._ff14_glamour_patched = True


def _clamp_box(box: tuple[float, float, float, float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    x0 = max(0, min(w - 2, int(round(box[0]))))
    y0 = max(0, min(h - 2, int(round(box[1]))))
    x1 = max(x0 + 2, min(w, int(round(box[2]))))
    y1 = max(y0 + 2, min(h, int(round(box[3]))))
    return (x0, y0, x1, y1)


def _body_box_from_keypoints(kps: list[tuple[float, float, float]], size: tuple[int, int]) -> tuple[tuple[int, int, int, int], bool]:
    """按 COCO 肩胯关键点 (5,6,11,12) 提取 body_torso；与基准骨骼比例公式一致。"""
    w, h = size
    torso_pts = [kps[idx] for idx in (5, 6, 11, 12)]
    min_score = min(p[2] for p in torso_pts)
    if min_score < 0.30:
        return _clamp_box((0.10 * w, 0.08 * h, 0.90 * w, 0.85 * h), size), True
    ls, rs, lh, rh = torso_pts
    shoulder_w = max(math.hypot(ls[0] - rs[0], ls[1] - rs[1]), w * 0.12)
    hip_mid = ((lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0)
    sh_mid = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)
    torso_len = max(math.hypot(sh_mid[0] - hip_mid[0], sh_mid[1] - hip_mid[1]), h * 0.18)
    pad_x = shoulder_w * 0.28
    pad_y_top = max(torso_len * 0.22, shoulder_w * 0.28)
    pad_y_bot = torso_len * 0.16
    xs = [p[0] for p in torso_pts]
    ys = [p[1] for p in torso_pts]
    box = _clamp_box((min(xs) - pad_x, min(ys) - pad_y_top, max(xs) + pad_x, max(ys) + pad_y_bot), size)
    return box, False


def _legs_box_from_keypoints(kps: list[tuple[float, float, float]], size: tuple[int, int]) -> tuple[tuple[int, int, int, int], bool]:
    """按 COCO 髋/膝/踝关键点 (11..16) 提取腿部紧框；与 Phase 4 LEGS 基准一致。"""
    w, h = size
    hips = [kps[11], kps[12]]
    if min(p[2] for p in hips) < 0.30:
        return _clamp_box((0.15 * w, 0.38 * h, 0.85 * w, 0.96 * h), size), True
    hip_y = min(p[1] for p in hips)
    hip_mid_y = 0.5 * (hips[0][1] + hips[1][1])
    knees = [kps[i] for i in (13, 14) if kps[i][2] >= 0.30]
    ankles = [kps[i] for i in (15, 16) if kps[i][2] >= 0.30]
    shoulders = [kps[i] for i in (5, 6) if kps[i][2] >= 0.30]
    if ankles:
        y_ankle = max(p[1] for p in ankles)
        legs_h = max(y_ankle - hip_y, 0.20 * h)
        y_bot = y_ankle + 0.06 * legs_h
    elif knees:
        y_bot = hip_y + 2.05 * max(max(p[1] for p in knees) - hip_y, 0.10 * h)
        legs_h = max(y_bot - hip_y, 0.20 * h)
    elif len(shoulders) == 2:
        torso_len = max(hip_mid_y - 0.5 * (shoulders[0][1] + shoulders[1][1]), 0.18 * h)
        y_bot = min(float(h), hip_y + 1.9 * torso_len)
        legs_h = max(y_bot - hip_y, 0.20 * h)
    else:
        y_bot = 0.96 * h
        legs_h = max(y_bot - hip_y, 0.20 * h)
    y_top = hip_y - 0.14 * legs_h
    y_bot = min(float(h), y_bot)
    legs_h = max(y_bot - y_top, 0.15 * h)
    xs = [kps[i][0] for i in range(11, 17) if kps[i][2] >= 0.30]
    cx = 0.5 * (min(xs) + max(xs))
    hw = max(abs(hips[0][0] - hips[1][0]) * 1.45, legs_h * 0.36)
    return _clamp_box((cx - hw, y_top, cx + hw, y_bot), size), False


def _estimate_pose_keypoints(image: Image.Image, vitpose_dir: Path) -> list[tuple[float, float, float]]:
    import torch

    proc, model = _load_vitpose_cpu(vitpose_dir)
    w, h = image.size
    coco_boxes = [[[0.0, 0.0, float(w), float(h)]]]
    inputs = proc(images=image, boxes=coco_boxes, return_tensors="pt")
    with _VITPOSE_LOCK, torch.inference_mode():
        out = model(**inputs)
    res = proc.post_process_pose_estimation(out, coco_boxes)[0][0]
    coords = res["keypoints"].cpu().tolist()
    scores = res["scores"].cpu().tolist()
    return [(float(x), float(y), float(s)) for (x, y), s in zip(coords, scores)]


def _crop_slot_views(
    image_path: Path,
    models_dir: Path,
    work_dir: Path,
    box_fn: Callable[[list[tuple[float, float, float]], tuple[int, int]], tuple[tuple[int, int, int, int], bool]],
    fallback_rel: tuple[float, float, float, float],
    crop_name: str,
    core_name: str,
    core_rel: tuple[float, float, float, float],
) -> tuple[Path, Path, Path, list[int], bool]:
    work_dir.mkdir(parents=True, exist_ok=True)
    src = Image.open(image_path).convert("RGB")
    full_img = src.copy()
    full_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    full_path = work_dir / "query_full.jpg"
    full_img.save(full_path, quality=92)

    w, h = src.size
    vitpose_dir = models_dir / "usyd-community--vitpose-base-simple"
    box, fallback = _clamp_box((fallback_rel[0] * w, fallback_rel[1] * h, fallback_rel[2] * w, fallback_rel[3] * h), (w, h)), True
    if vitpose_dir.exists():
        try:
            kps = _estimate_pose_keypoints(src, vitpose_dir)
            box, fallback = box_fn(kps, (w, h))
        except Exception:
            pass

    slot_img = src.crop(box)
    slot_path = work_dir / crop_name
    slot_img.save(slot_path)
    sw, sh = slot_img.size
    core_box = _clamp_box((core_rel[0] * sw, core_rel[1] * sh, core_rel[2] * sw, core_rel[3] * sh), (sw, sh))
    core_path = work_dir / core_name
    slot_img.crop(core_box).save(core_path)
    return full_path, slot_path, core_path, list(box), fallback


def crop_body_views(image_path: Path, models_dir: Path, work_dir: Path) -> dict[str, Any]:
    """输出全身缩略图（<=1024）、BODY 躯干紧裁剪与去双臂核心裁剪。"""
    full_path, body_path, torso_path, box, fallback = _crop_slot_views(
        image_path, models_dir, work_dir, _body_box_from_keypoints,
        (0.10, 0.08, 0.90, 0.85), "body_crop.png", "torso_core.png", (0.24, 0.06, 0.76, 0.68),
    )
    return {"full_path": full_path, "body_path": body_path, "torso_path": torso_path, "body_box": box, "pose_fallback": fallback}


def crop_legs_views(image_path: Path, models_dir: Path, work_dir: Path) -> dict[str, Any]:
    """输出全身缩略图（<=1024）、LEGS 腿部紧裁剪与腰靴抗遮挡大腿核心裁剪。"""
    full_path, legs_path, core_path, box, fallback = _crop_slot_views(
        image_path, models_dir, work_dir, _legs_box_from_keypoints,
        (0.15, 0.38, 0.85, 0.96), "legs_crop.png", "legs_core.png", (0.05, 0.10, 0.95, 0.58),
    )
    return {"full_path": full_path, "legs_path": legs_path, "core_path": core_path, "legs_box": box, "pose_fallback": fallback}


def _feet_ankle_knees(kps: list[tuple[float, float, float]]) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    ankles = [kps[i] for i in (15, 16) if kps[i][2] >= 0.35]
    if not ankles:
        ankles = [kps[i] for i in (15, 16) if kps[i][2] >= 0.25]
    knees = [kps[i] for i in (13, 14) if kps[i][2] >= 0.30]
    return ankles, knees


def feet_box_from_keypoints(kps: list[tuple[float, float, float]], size: tuple[int, int]) -> tuple[tuple[int, int, int, int], bool]:
    """按 COCO 膝/踝关键点 (13..16) 提取完整双鞋紧框（防止外撇鞋尖或低位鞋底被裁断）。"""
    w, h = size
    ankles, knees = _feet_ankle_knees(kps)
    if not ankles:
        return _clamp_box((0.15 * w, 0.60 * h, 0.85 * w, float(h)), size), True
    ankle_max_y, ankle_min_y = max(p[1] for p in ankles), min(p[1] for p in ankles)
    calf_len = max(ankle_max_y - min(p[1] for p in knees), 0.14 * h) if knees else 0.18 * h
    y_top = (min(p[1] for p in knees) - 0.28 * calf_len) if knees else (ankle_min_y - 1.30 * calf_len)
    y_bot = min(float(h), ankle_max_y + 0.62 * calf_len)
    box_h = max(y_bot - y_top, 0.15 * h)
    min_ax, max_ax = min(p[0] for p in ankles), max(p[0] for p in ankles)
    pts_x = [p[0] for p in (ankles + knees)]
    cx = 0.5 * (min(pts_x) + max(pts_x))
    hw = max(0.75 * (max(pts_x) - min(pts_x)) + 0.48 * calf_len, 0.42 * box_h)
    return _clamp_box((min(cx - hw, min_ax - 0.55 * calf_len), y_top, max(cx + hw, max_ax + 0.55 * calf_len), y_bot), size), False


def feet_core_box_from_keypoints(kps: list[tuple[float, float, float]], size: tuple[int, int],
                                 feet_box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """以踝关节关键点直接锚定紧裁鞋区（不受衣裙下摆随身长漂移影响）。"""
    w, h = size
    ankles, knees = _feet_ankle_knees(kps)
    if not ankles:
        x0, y0, x1, y1 = feet_box
        return _clamp_box((x0, y0 + 0.48 * (y1 - y0), x1, y1), size)
    ankle_min_y, ankle_max_y = min(p[1] for p in ankles), max(p[1] for p in ankles)
    calf_len = max(ankle_max_y - min(p[1] for p in knees), 0.14 * h) if knees else 0.18 * h
    min_ax, max_ax = min(p[0] for p in ankles), max(p[0] for p in ankles)
    return _clamp_box((
        max(feet_box[0], min_ax - 0.55 * calf_len),
        max(feet_box[1], ankle_min_y - 0.70 * calf_len),
        min(feet_box[2], max_ax + 0.55 * calf_len),
        min(float(h), ankle_max_y + 0.55 * calf_len),
    ), size)


def crop_feet_views(image_path: Path, models_dir: Path, work_dir: Path) -> dict[str, Any]:
    """输出全身缩略图（<=1024）、FEET 完整防裁断裁剪与踝关节锚定紧裁核心图。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    src = Image.open(image_path).convert("RGB")
    full_img = src.copy()
    full_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    full_path = work_dir / "query_full.jpg"
    full_img.save(full_path, quality=92)
    w, h = src.size
    vitpose_dir = models_dir / "usyd-community--vitpose-base-simple"
    kps: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * 17
    box, fallback = _clamp_box((0.15 * w, 0.60 * h, 0.85 * w, float(h)), (w, h)), True
    if vitpose_dir.exists():
        try:
            kps = _estimate_pose_keypoints(src, vitpose_dir)
            box, fallback = feet_box_from_keypoints(kps, (w, h))
        except Exception:
            pass
    feet_path, core_path = work_dir / "feet_crop.png", work_dir / "feet_core.png"
    src.crop(box).save(feet_path)
    src.crop(feet_core_box_from_keypoints(kps, (w, h), box)).save(core_path)
    return {"full_path": full_path, "feet_path": feet_path, "core_path": core_path, "feet_box": list(box), "pose_fallback": fallback}


def _head_anchors(kps: list[tuple[float, float, float]], size: tuple[int, int]):
    _, h = size
    nose = kps[0] if kps[0][2] >= 0.30 else None
    face_pts = [kps[i] for i in range(5) if kps[i][2] >= 0.30]
    ears = [kps[i] for i in (3, 4) if kps[i][2] >= 0.25]
    shoulders = [kps[i] for i in (5, 6) if kps[i][2] >= 0.30]
    if not face_pts:
        return None
    shoulder_w = math.hypot(shoulders[0][0] - shoulders[1][0], shoulders[0][1] - shoulders[1][1]) if len(shoulders) == 2 else 0.0
    ear_span = abs(ears[0][0] - ears[1][0]) if len(ears) == 2 else 0.0
    head_span = max(shoulder_w * 0.48, ear_span * 1.15, 0.08 * h)
    cx = sum(p[0] for p in face_pts) / len(face_pts)
    nose_y = nose[1] if nose else max(p[1] for p in face_pts)
    min_hy = min(p[1] for p in face_pts)
    neck_y = 0.5 * (shoulders[0][1] + shoulders[1][1]) if len(shoulders) == 2 else (shoulders[0][1] if shoulders else nose_y + head_span)
    return cx, min_hy, nose_y, neck_y, head_span


def head_box_from_keypoints(kps: list[tuple[float, float, float]], size: tuple[int, int]) -> tuple[tuple[int, int, int, int], bool]:
    """按 COCO 头部 5 点 (0..4) + 双肩 (5,6) 动态提取留足头顶余量的头部特写框。"""
    w, h = size
    anc = _head_anchors(kps, size)
    if anc is None:
        return _clamp_box((0.20 * w, 0.0, 0.80 * w, 0.42 * h), size), True
    cx, min_hy, nose_y, neck_y, span = anc
    return _clamp_box((cx - 1.35 * span, min_hy - 1.55 * span, cx + 1.35 * span, max(nose_y + 0.85 * span, neck_y + 0.15 * span)), size), False


def head_core_box_from_keypoints(kps: list[tuple[float, float, float]], size: tuple[int, int],
                                 head_box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """紧裁头饰与头部核心区供 DINOv3 视觉编码，减少颈肩衣服干扰。"""
    anc = _head_anchors(kps, size)
    if anc is None:
        x0, y0, x1, y1 = head_box
        return _clamp_box((x0 + 0.08 * (x1 - x0), y0 + 0.04 * (y1 - y0), x1 - 0.08 * (x1 - x0), y0 + 0.84 * (y1 - y0)), size)
    cx, min_hy, nose_y, _, span = anc
    return _clamp_box((
        max(head_box[0], cx - 1.05 * span),
        max(head_box[1], min_hy - 1.25 * span),
        min(head_box[2], cx + 1.05 * span),
        min(head_box[3], nose_y + 0.65 * span),
    ), size)


def crop_head_views(image_path: Path, models_dir: Path, work_dir: Path) -> dict[str, Any]:
    """输出全身缩略图（<=1024）、HEAD 头部特写与核心区紧裁图。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    src = Image.open(image_path).convert("RGB")
    full_img = src.copy()
    full_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    full_path = work_dir / "query_full.jpg"
    full_img.save(full_path, quality=92)
    w, h = src.size
    vitpose_dir = models_dir / "usyd-community--vitpose-base-simple"
    kps: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * 17
    box, fallback = _clamp_box((0.20 * w, 0.0, 0.80 * w, 0.42 * h), (w, h)), True
    if vitpose_dir.exists():
        try:
            kps = _estimate_pose_keypoints(src, vitpose_dir)
            box, fallback = head_box_from_keypoints(kps, (w, h))
        except Exception:
            pass
    head_path, core_path = work_dir / "head_crop.png", work_dir / "head_core.png"
    src.crop(box).save(head_path)
    src.crop(head_core_box_from_keypoints(kps, (w, h), box)).save(core_path)
    return {"full_path": full_path, "head_path": head_path, "core_path": core_path, "head_box": list(box), "pose_fallback": fallback}
