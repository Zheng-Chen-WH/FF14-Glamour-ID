"""外部 CLI 入口：单张截图识别 BODY / LEGS / FEET / HEAD / HANDS 装备并输出单行 JSON。"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gear_recognize.cropper import crop_body_views, crop_feet_views, crop_head_views, crop_legs_views  # noqa: E402
from tools.gear_recognize.eqp_conflict import check_slot_occupied  # noqa: E402
from tools.gear_recognize.item_meta import annotate_group_flags, item_flags, load_item_meta  # noqa: E402
from tools.gear_recognize.feet_prompts import (  # noqa: E402
    FOOTWEAR_FORMS, HEEL_SOLES, OCCLUSION_STATES as FEET_OCC_STATES, SHAFT_HEIGHTS, TOE_COVERAGES,
    check_desc_feet, clean_structure_feet,
)
from tools.gear_recognize.feet_retrieval import FeetRetriever, make_feet_grid  # noqa: E402
from tools.gear_recognize.hands_cropper import crop_hands_views  # noqa: E402
from tools.gear_recognize.hands_prompts import (  # noqa: E402
    COVERAGE_LENGTHS, FINGER_COVERAGES, HANDWEAR_FORMS, VISIBILITY_STATES as HANDS_VIS_STATES,
    check_desc_hands, clean_structure_hands,
)
from tools.gear_recognize.hands_retrieval import HandsRetriever, make_hands_grid  # noqa: E402
from tools.gear_recognize.head_prompts import (  # noqa: E402
    COVERAGE_SCOPES, HEADGEAR_FORMS, MOUNT_POSITIONS, VISIBILITY_STATES as HEAD_VIS_STATES,
    check_desc_head, clean_structure_head,
)
from tools.gear_recognize.head_retrieval import HeadRetriever, make_head_grid  # noqa: E402
from tools.gear_recognize.legs_prompts import (  # noqa: E402
    GARMENT_FORMS, HEM_LENGTHS, INNER_LEGWEAR, LEG_COVERAGES, OCCLUSION_STATES as LEGS_OCC_STATES,
    check_desc_legs, clean_structure_legs,
)
from tools.gear_recognize.legs_retrieval import LegsRetriever  # noqa: E402
from tools.gear_recognize.outfit import (  # noqa: E402
    format_body_summary,
    occupied_result,
    recognize_outfit,
    slot_meta_and_desc,
)
from tools.gear_recognize.prompts import (  # noqa: E402
    BACK_EXT,
    LENGTHS,
    check_desc,
    check_top3,
    clean_structure,
    fallback_soft_enums,
    normalize_vlm_desc as _normalize_raw_vlm_desc,
    parse_json_object,
    parse_top3,
)

SLOT_ENUM_SETS: dict[str, dict[str, set[str]]] = {
    "body": {"front_length": LENGTHS, "back_extension": BACK_EXT},
    "legs": {"garment_form": GARMENT_FORMS, "hem_length": HEM_LENGTHS, "inner_legwear": INNER_LEGWEAR, "leg_coverage": LEG_COVERAGES, "occlusion_state": LEGS_OCC_STATES},
    "feet": {"footwear_form": FOOTWEAR_FORMS, "shaft_height": SHAFT_HEIGHTS, "heel_sole": HEEL_SOLES, "toe_coverage": TOE_COVERAGES, "occlusion_state": FEET_OCC_STATES},
    "head": {"headgear_form": HEADGEAR_FORMS, "mount_position": MOUNT_POSITIONS, "coverage_scope": COVERAGE_SCOPES, "visibility_state": HEAD_VIS_STATES},
    "hands": {"handwear_form": HANDWEAR_FORMS, "coverage_length": COVERAGE_LENGTHS, "finger_coverage": FINGER_COVERAGES, "visibility_state": HANDS_VIS_STATES},
}
from tools.gear_recognize.retrieval import BodyRetriever, make_comparison_image, make_rerank_grid, should_expand_body_top18  # noqa: E402
from tools.gear_recognize.vlm_client import (  # noqa: E402
    VlmConfig,
    describe_feet_v25,
    describe_hands_v25,
    describe_head_v25,
    describe_legs_v21,
    describe_query_v25,
    load_vlm_config,
    rerank_3x3,
    rerank_feet_grid,
    rerank_hands_grid,
    rerank_head_grid,
    rerank_legs_3x3,
)


def _describe_with_retry(
    call_fn: Callable[[str | None], dict[str, Any]],
    check_fn: Callable[[Any], str | None],
    slot_enums: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    feedback: str | None = None
    last_err = ""
    last_parsed: Any = None
    for _ in range(3):
        resp = call_fn(feedback)
        try:
            parsed = _normalize_raw_vlm_desc(parse_json_object(resp["content"]), enum_sets=slot_enums)
        except Exception as exc:  # noqa: BLE001
            parsed, err = None, f"JSON 解析失败: {exc}"
        else:
            last_parsed = parsed
            try:
                err = check_fn(parsed)
            except Exception as exc:  # noqa: BLE001
                err = f"Schema 校验异常: {exc}"
        if err is None and parsed is not None:
            return parsed
        last_err = str(err)
        feedback = last_err
    if last_parsed is not None:
        degraded = fallback_soft_enums(last_parsed, slot_enums)
        if check_fn(degraded) is None:
            return degraded
    raise RuntimeError(f"VLM Query 描述连续失败：{last_err}")


def _rerank_with_retry(call_fn: Callable[[], dict[str, Any]], topn: int = 9) -> list[dict[str, Any]]:
    last_err = ""
    for _ in range(2):
        resp = call_fn()
        try:
            parsed = parse_top3(resp["content"])
            err = check_top3(parsed, topn=topn)
        except Exception as exc:  # noqa: BLE001
            parsed, err = None, f"JSON 解析失败: {exc}"
        if err is None and parsed is not None:
            return parsed["top3"]
        last_err = str(err)
    raise RuntimeError(f"VLM 视觉精排连续失败：{last_err}")


def _load_group_alias_map(index_dir: Path | None) -> dict[str, list[dict[str, Any]]]:
    if index_dir is None:
        return {}
    gpath = index_dir / "groups.json"
    if not gpath.is_file():
        return {}
    groups = json.loads(gpath.read_text(encoding="utf-8"))
    return {
        f"e{int(g['sid']):04d}_m{int(g['mask']):03x}": list(g.get("aliases") or [])
        for g in groups
    }


def _format_top3(picks: list[dict[str, Any]], cands: list[dict[str, Any]], index_dir: Path | None = None) -> list[dict[str, Any]]:
    by_id = {c["id"]: c for c in cands}
    marketable, craftable = load_item_meta(index_dir.parent) if index_dir is not None else (set(), set())
    alias_map = _load_group_alias_map(index_dir)
    out = []
    for rank, pick in enumerate(picks, 1):
        c = by_id[int(pick["id"])]
        gkey = str(c["group_key"])
        g_aliases = alias_map.get(gkey) or []
        flags = item_flags(int(c["item_id"]), int(c.get("dye_count") or 0), marketable, craftable)
        g_flags = annotate_group_flags(g_aliases, marketable, craftable) if g_aliases else {
            "group_marketable": flags["marketable"],
            "group_craftable": flags["craftable"],
        }
        same_cnt = max(0, len(g_aliases) - 1) if g_aliases else len(c.get("aliases") or [])
        out.append({
            "rank": rank,
            "item_id": c["item_id"],
            "name": c["name"],
            "group_key": gkey,
            "variant_id": c["variant_id"],
            "aliases": c["aliases"],
            "dyeable": c["dyeable"],
            "dye_count": c["dye_count"],
            "max_dye_count": c["max_dye_count"],
            "marketable": flags["marketable"],
            "craftable": flags["craftable"],
            "group_marketable": g_flags["group_marketable"],
            "group_craftable": g_flags["group_craftable"],
            "same_model_count": same_cnt,
            "reason": str(pick["reason"]).strip(),
            "rrf_score": c["rrf_score"],
        })
    return out


def _dye_hints(cands: list[dict[str, Any]]) -> list[str]:
    return [f"{c['id']}:{'可染(' + str(c['max_dye_count']) + '槽)' if c['dyeable'] else '不可染'}" for c in cands]


def recognize_body(image_path: Path, index_dir: Path, models_dir: Path, out_dir: Path,
                   vcfg: VlmConfig, return_qdoc: bool = False, rerank_mode: str = "auto") -> dict[str, Any]:
    """端到端识别 BODY 上衣并返回结构化结果与对比图路径（支持按置信度条件扩展 Top-18）。"""
    t0 = time.time()
    ts = int(t0 * 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gear_rec_") as tmp:
        work = Path(tmp)
        views = crop_body_views(image_path, models_dir, work)
        raw_desc = _describe_with_retry(
            lambda fb: describe_query_v25([views["full_path"], views["body_path"]], vcfg, feedback=fb),
            check_desc,
            slot_enums=SLOT_ENUM_SETS["body"],
        )
        qdoc = clean_structure(raw_desc)
        cands, rrf_meta = BodyRetriever(index_dir).retrieve_topn(
            qdoc, views["body_path"], views["torso_path"],
            models_dir / "facebook--dinov3-vitb16-pretrain-lvd1689m",
            topn=18, return_meta=True,
        )
        crops_dir = index_dir / "front_crops"
        expand = (rerank_mode == "two_stage_18") or (
            rerank_mode == "auto" and should_expand_body_top18(cands, rrf_meta)
        )
        if expand and len(cands) > 9:
            top3 = _two_stage_rerank(
                views["body_path"], crops_dir, work, cands, "two_stage_18", vcfg,
                make_rerank_grid, rerank_3x3, index_dir=index_dir,
            )
            rerank_expanded = True
        else:
            top9 = cands[:9]
            grid_path = make_rerank_grid([c["variant_id"] for c in top9], crops_dir, work / "grid_3x3.jpg")
            picks = _rerank_with_retry(
                lambda: rerank_3x3(views["body_path"], grid_path, vcfg, topn=len(top9), dye_hints=_dye_hints(top9)),
                topn=len(top9),
            )
            top3 = _format_top3(picks, top9, index_dir=index_dir)
            rerank_expanded = False
        body_saved = out_dir / f"gear_body_{ts}.png"
        body_saved.write_bytes(views["body_path"].read_bytes())
        cmp_saved = make_comparison_image(body_saved, top3, crops_dir, out_dir / f"gear_compare_{ts}.png")
        res: dict[str, Any] = {
            "ok": True, "slot": "body", "image": str(image_path), "vlm_backend": vcfg.backend,
            "pose_fallback": views["pose_fallback"], "perceived_gender": qdoc.get("perceived_gender", "unknown"),
            "query_summary": qdoc.get("summary", ""), "comparison_image": str(cmp_saved),
            "body_crop": str(body_saved), "top3": top3, "rerank_expanded": rerank_expanded,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        if return_qdoc:
            res["_qdoc"] = qdoc
        return res


def _resolve_body_prior(image_path: Path, body_index: Path, models_dir: Path, out_dir: Path,
                        vcfg: VlmConfig) -> tuple[dict[str, Any] | None, Path | None, str]:
    """前置识别 BODY 上衣并附带 EQP 物理占位信息作为下游参考；失败或缺索引时安全降级。"""
    if not (body_index / "emb_dinov3.npz").is_file():
        return None, None, ""
    try:
        res = recognize_body(image_path, body_index, models_dir, out_dir, vcfg, return_qdoc=True)
        top1 = (res.get("top3") or [None])[0]
        if not res.get("ok") or not top1:
            return None, None, ""
        gk, vid = top1.get("group_key", ""), top1["variant_id"]
        crop_path = body_index / "front_crops" / f"{vid}.jpg"
        meta, desc = slot_meta_and_desc(body_index, gk, vid)
        summary = format_body_summary(desc)
        prior = {"name": top1["name"], "group_key": gk, "variant_id": vid, "summary": summary, "meta": meta, "desc": desc}
        return prior, (crop_path if crop_path.is_file() else None), summary
    except Exception:  # noqa: BLE001
        return None, None, ""


def recognize_legs(image_path: Path, index_dir: Path, models_dir: Path, out_dir: Path,
                   vcfg: VlmConfig, body_index_dir: Path | None = None,
                   precomputed_body: tuple[dict[str, Any] | None, Path | None, str] | None = None) -> dict[str, Any]:
    """端到端识别 LEGS 下装（内置 BODY 素模软先验与全遮挡门控）。"""
    t0 = time.time()
    ts = int(t0 * 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    body_dir = body_index_dir or (index_dir.parent / "body")
    body_prior, body_crop, body_summary = precomputed_body if precomputed_body is not None else _resolve_body_prior(
        image_path, body_dir, models_dir, out_dir, vcfg,
    )
    occ_reason = check_slot_occupied((body_prior or {}).get("meta"), "dwn")
    if occ_reason:
        return occupied_result("legs", image_path, vcfg, occ_reason, (body_prior or {}).get("name", ""))
    with tempfile.TemporaryDirectory(prefix="gear_legs_") as tmp:
        work = Path(tmp)
        views = crop_legs_views(image_path, models_dir, work)
        imgs = [views["full_path"], views["legs_path"]] + ([body_crop] if body_crop else [])
        raw_desc = _describe_with_retry(
            lambda fb: describe_legs_v21(imgs, vcfg, body_summary=body_summary, feedback=fb),
            check_desc_legs,
            slot_enums=SLOT_ENUM_SETS["legs"],
        )
        qdoc = clean_structure_legs(raw_desc)
        legs_saved = out_dir / f"gear_legs_{ts}.png"
        legs_saved.write_bytes(views["legs_path"].read_bytes())

        occ = qdoc.get("occlusion_state", "")
        if occ == "fully_occluded" or qdoc.get("garment_form") == "无法判断":
            return {
                "ok": True, "slot": "legs", "occluded": True, "occlusion_state": occ,
                "image": str(image_path), "vlm_backend": vcfg.backend,
                "pose_fallback": views["pose_fallback"], "perceived_gender": qdoc.get("perceived_gender", "unknown"),
                "query_summary": qdoc.get("summary", ""), "body_prior": body_prior,
                "legs_crop": str(legs_saved), "top3": [],
                "message": "下装被上衣长裙/长袍遮挡，无法可靠辨识", "elapsed_sec": round(time.time() - t0, 2),
            }

        retriever = LegsRetriever(index_dir)
        cands = retriever.retrieve_topn(
            qdoc, views["legs_path"], views["core_path"],
            models_dir / "facebook--dinov3-vitb16-pretrain-lvd1689m",
            topn=18,
        )
        crops_dir = index_dir / "front_crops"
        top3 = _two_stage_rerank(
            views["legs_path"], crops_dir, work, cands, retriever.rerank_mode, vcfg,
            make_feet_grid,
            lambda q_crop, grid, cfg, cols=3, rows=3, topn=9, dye_hints=None: rerank_legs_3x3(
                q_crop, grid, cfg, cols=cols, rows=rows, topn=topn, dye_hints=dye_hints,
                body_crop=body_crop, body_summary=body_summary,
            ),
            index_dir=index_dir,
        )
        cmp_saved = make_comparison_image(legs_saved, top3, crops_dir, out_dir / f"gear_compare_legs_{ts}.png")
        return {
            "ok": True, "slot": "legs", "occluded": False, "occlusion_state": occ,
            "image": str(image_path), "vlm_backend": vcfg.backend,
            "pose_fallback": views["pose_fallback"], "perceived_gender": qdoc.get("perceived_gender", "unknown"),
            "query_summary": qdoc.get("summary", ""), "body_prior": body_prior,
            "comparison_image": str(cmp_saved), "legs_crop": str(legs_saved),
            "top3": top3, "elapsed_sec": round(time.time() - t0, 2),
        }


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FF14 装备外观识别 CLI")
    for flag in ("--image", "--index-dir", "--models-dir", "--out-dir"): ap.add_argument(flag, required=True)
    for flag, dflt in (("--slot", "body"), ("--body-index-dir", ""), ("--vlm-backend", "api"), ("--cred-file", ""), ("--api-base-url", ""), ("--api-model", ""), ("--api-key", ""), ("--local-qwen-url", "http://127.0.0.1:8083/v1"), ("--local-qwen-model", "qwen4-35b-a3b-heretic")): ap.add_argument(flag, default=dflt)
    ap.add_argument("--timeout-sec", type=int, default=120)
    return ap


def _grid_rerank_subset(query_crop: Path, crops_dir: Path, work: Path, name: str,
                        cands: list[dict[str, Any]], vcfg: VlmConfig, cols: int, rows: int,
                        grid_fn: Callable[..., Path], rerank_fn: Callable[..., dict[str, Any]]) -> list[dict[str, Any]]:
    local = [{**c, "id": pos} for pos, c in enumerate(cands, 1)]
    grid = grid_fn([c["variant_id"] for c in local], crops_dir, work / f"{name}.jpg", cols, rows)
    picks = _rerank_with_retry(
        lambda: rerank_fn(query_crop, grid, vcfg, cols=cols, rows=rows, topn=len(local), dye_hints=_dye_hints(local)),
        topn=len(local),
    )
    by_id = {c["id"]: c for c in local}
    return [{**by_id[int(p["id"])], "reason": str(p["reason"]).strip()} for p in picks]


def _two_stage_rerank(query_crop: Path, crops_dir: Path, work: Path, cands: list[dict[str, Any]],
                      rerank_mode: str, vcfg: VlmConfig,
                      grid_fn: Callable[..., Path], rerank_fn: Callable[..., dict[str, Any]],
                      index_dir: Path | None = None) -> list[dict[str, Any]]:
    if len(cands) > 9 and rerank_mode == "two_stage_18":
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(_grid_rerank_subset, query_crop, crops_dir, work, "grid_s1a", cands[:9], vcfg, 3, 3, grid_fn, rerank_fn)
            fb = ex.submit(_grid_rerank_subset, query_crop, crops_dir, work, "grid_s1b", cands[9:18], vcfg, 3, 3, grid_fn, rerank_fn)
            finalists = fa.result() + fb.result()
        picks = _grid_rerank_subset(query_crop, crops_dir, work, "grid_s2", finalists, vcfg, 3, 2, grid_fn, rerank_fn)
    else:
        picks = _grid_rerank_subset(query_crop, crops_dir, work, "grid_3x3", cands[:9], vcfg, 3, 3, grid_fn, rerank_fn)
    return _format_top3(picks, [{**c, "id": c["id"]} for c in picks], index_dir=index_dir)


def recognize_feet(image_path: Path, index_dir: Path, models_dir: Path, out_dir: Path, vcfg: VlmConfig) -> dict[str, Any]:
    """端到端识别 FEET 鞋靴（内置低信息量全遮挡门控与 v2 两阶段视觉精排）。"""
    t0 = time.time()
    ts = int(t0 * 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gear_feet_") as tmp:
        work = Path(tmp)
        views = crop_feet_views(image_path, models_dir, work)
        raw_desc = _describe_with_retry(
            lambda fb: describe_feet_v25([views["full_path"], views["feet_path"]], vcfg, feedback=fb),
            check_desc_feet,
            slot_enums=SLOT_ENUM_SETS["feet"],
        )
        qdoc = clean_structure_feet(raw_desc)
        feet_saved = out_dir / f"gear_feet_{ts}.png"
        feet_saved.write_bytes(views["feet_path"].read_bytes())

        occ = qdoc.get("occlusion_state", "")
        if occ == "fully_occluded" or qdoc.get("footwear_form") == "无法判断":
            reason = "鞋靴被长裙或前景完全遮挡，画面信息不足以可靠辨识"
            return {
                "ok": True, "slot": "feet", "occluded": True, "hard_to_identify": True,
                "hard_to_identify_reason": reason, "occlusion_state": occ,
                "image": str(image_path), "vlm_backend": vcfg.backend,
                "pose_fallback": views["pose_fallback"], "perceived_gender": qdoc.get("perceived_gender", "unknown"),
                "query_summary": qdoc.get("summary", ""), "feet_crop": str(feet_saved),
                "top3": [], "message": reason, "elapsed_sec": round(time.time() - t0, 2),
            }

        retriever = FeetRetriever(index_dir)
        cands = retriever.retrieve_topn(qdoc, views["core_path"], models_dir / "facebook--dinov3-vitb16-pretrain-lvd1689m", topn=18)
        crops_dir = index_dir / "front_crops"
        top3 = _two_stage_rerank(views["feet_path"], crops_dir, work, cands, retriever.rerank_mode, vcfg, make_feet_grid, rerank_feet_grid, index_dir=index_dir)
        cmp_saved = make_comparison_image(feet_saved, top3, crops_dir, out_dir / f"gear_compare_feet_{ts}.png")
        return {
            "ok": True, "slot": "feet", "occluded": False, "hard_to_identify": False,
            "occlusion_state": occ, "image": str(image_path), "vlm_backend": vcfg.backend,
            "pose_fallback": views["pose_fallback"], "perceived_gender": qdoc.get("perceived_gender", "unknown"),
            "query_summary": qdoc.get("summary", ""), "comparison_image": str(cmp_saved),
            "feet_crop": str(feet_saved), "top3": top3, "elapsed_sec": round(time.time() - t0, 2),
        }


def recognize_head(image_path: Path, index_dir: Path, models_dir: Path, out_dir: Path, vcfg: VlmConfig) -> dict[str, Any]:
    """端到端识别 HEAD 头饰（内置未佩戴/隐藏门控与并行两阶段视觉精排）。"""
    t0 = time.time()
    ts = int(t0 * 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gear_head_") as tmp:
        work = Path(tmp)
        views = crop_head_views(image_path, models_dir, work)
        raw_desc = _describe_with_retry(
            lambda fb: describe_head_v25([views["full_path"], views["head_path"]], vcfg, feedback=fb),
            check_desc_head,
            slot_enums=SLOT_ENUM_SETS["head"],
        )
        qdoc = clean_structure_head(raw_desc)
        head_saved = out_dir / f"gear_head_{ts}.png"
        head_saved.write_bytes(views["head_path"].read_bytes())

        vis = qdoc.get("visibility_state", "")
        if vis == "none_or_hidden" or qdoc.get("headgear_form") == "无头饰或无法判断":
            reason = "未检测到明显头饰（可能未佩戴或已隐藏头部装备）"
            return {
                "ok": True, "slot": "head", "occluded": True, "hard_to_identify": True,
                "hard_to_identify_reason": reason, "visibility_state": vis,
                "image": str(image_path), "vlm_backend": vcfg.backend,
                "pose_fallback": views["pose_fallback"], "perceived_gender": qdoc.get("perceived_gender", "unknown"),
                "query_summary": qdoc.get("summary", ""), "head_crop": str(head_saved),
                "top3": [], "message": reason, "elapsed_sec": round(time.time() - t0, 2),
            }

        retriever = HeadRetriever(index_dir)
        cands = retriever.retrieve_topn(qdoc, views["core_path"], models_dir / "facebook--dinov3-vitb16-pretrain-lvd1689m", topn=18)
        crops_dir = index_dir / "front_crops"
        top3 = _two_stage_rerank(views["head_path"], crops_dir, work, cands, retriever.rerank_mode, vcfg, make_head_grid, rerank_head_grid, index_dir=index_dir)
        cmp_saved = make_comparison_image(head_saved, top3, crops_dir, out_dir / f"gear_compare_head_{ts}.png")
        return {
            "ok": True, "slot": "head", "occluded": False, "hard_to_identify": False,
            "visibility_state": vis, "image": str(image_path), "vlm_backend": vcfg.backend,
            "pose_fallback": views["pose_fallback"], "perceived_gender": qdoc.get("perceived_gender", "unknown"),
            "query_summary": qdoc.get("summary", ""), "comparison_image": str(cmp_saved),
            "head_crop": str(head_saved), "top3": top3, "elapsed_sec": round(time.time() - t0, 2),
        }


def recognize_hands(image_path: Path, index_dir: Path, models_dir: Path, out_dir: Path,
                    vcfg: VlmConfig, body_index_dir: Path | None = None,
                    precomputed_body: tuple[dict[str, Any] | None, Path | None, str] | None = None) -> dict[str, Any]:
    """端到端识别 HANDS 手部装备（BODY 袖长先验 + 双手定位 + 门控 + 纯文字先验精排）。"""
    t0 = time.time()
    ts = int(t0 * 1000)
    out_dir.mkdir(parents=True, exist_ok=True)
    body_dir = body_index_dir or (index_dir.parent / "body")
    body_prior, body_crop, body_summary = precomputed_body if precomputed_body is not None else _resolve_body_prior(
        image_path, body_dir, models_dir, out_dir, vcfg,
    )
    occ_reason = check_slot_occupied((body_prior or {}).get("meta"), "glv")
    if occ_reason:
        return occupied_result("hands", image_path, vcfg, occ_reason, (body_prior or {}).get("name", ""))
    with tempfile.TemporaryDirectory(prefix="gear_hands_") as tmp:
        work = Path(tmp)
        views = crop_hands_views(image_path, models_dir, work, vcfg)
        imgs = [views["full_path"], views["hands_path"]] + ([body_crop] if body_crop else [])
        raw_desc = _describe_with_retry(
            lambda fb: describe_hands_v25(imgs, vcfg, body_summary=body_summary, feedback=fb),
            check_desc_hands,
            slot_enums=SLOT_ENUM_SETS["hands"],
        )
        qdoc = clean_structure_hands(raw_desc)
        hands_saved = out_dir / f"gear_hands_{ts}.png"
        hands_saved.write_bytes(views["hands_path"].read_bytes())
        vis = qdoc.get("visibility_state", "")
        if vis in ("occluded", "too_small_or_cropped", "none_or_hidden") or qdoc.get("handwear_form") == "无手部装备或无法判断":
            reason = {
                "none_or_hidden": "未检测到明显手部装备（可能未佩戴或已隐藏手部装备）",
                "occluded": "手部装备被袖子、武器或前景遮挡，画面信息不足以可靠辨识",
                "too_small_or_cropped": "手腕至指尖区域过小或裁切不完整，难以可靠辨识",
            }.get(vis, "手部装备可见信息不足，难以可靠辨识")
            return {
                "ok": True, "slot": "hands", "occluded": True, "hard_to_identify": True,
                "hard_to_identify_reason": reason, "visibility_state": vis,
                "image": str(image_path), "vlm_backend": vcfg.backend, "locator": views.get("locator"),
                "pose_fallback": views["pose_fallback"], "perceived_gender": qdoc.get("perceived_gender", "unknown"),
                "query_summary": qdoc.get("summary", ""), "body_prior": body_prior,
                "hands_crop": str(hands_saved), "top3": [], "message": reason, "elapsed_sec": round(time.time() - t0, 2),
            }
        retriever = HandsRetriever(index_dir)
        cands = retriever.retrieve_topn(qdoc, views["core_path"], models_dir / "facebook--dinov3-vitb16-pretrain-lvd1689m", topn=18)
        crops_dir = index_dir / "front_crops"
        # HANDS v2 消融最优：精排仅传文字袖型先验，不附 BODY 图 3 以减少干扰
        rr_fn = lambda hp, gp, vc, **kw: rerank_hands_grid(hp, gp, vc, body_crop=None, body_summary=body_summary, **kw)
        top3 = _two_stage_rerank(views["hands_path"], crops_dir, work, cands, retriever.rerank_mode, vcfg, make_hands_grid, rr_fn, index_dir=index_dir)
        cmp_saved = make_comparison_image(hands_saved, top3, crops_dir, out_dir / f"gear_compare_hands_{ts}.png")
        return {
            "ok": True, "slot": "hands", "occluded": False, "hard_to_identify": False,
            "visibility_state": vis, "image": str(image_path), "vlm_backend": vcfg.backend,
            "locator": views.get("locator"), "pose_fallback": views["pose_fallback"],
            "perceived_gender": qdoc.get("perceived_gender", "unknown"),
            "query_summary": qdoc.get("summary", ""), "body_prior": body_prior,
            "comparison_image": str(cmp_saved), "hands_crop": str(hands_saved), "top3": top3, "elapsed_sec": round(time.time() - t0, 2),
        }


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        slot = args.slot.strip().lower()
        if slot not in ("body", "legs", "feet", "head", "hands", "outfit"):
            raise ValueError(f"暂未启用部位 {args.slot}，当前支持 body/legs/feet/head/hands/outfit")
        vcfg = load_vlm_config(
            backend=args.vlm_backend, cred_file=args.cred_file, base_url=args.api_base_url,
            model=args.api_model, api_key=args.api_key, local_url=args.local_qwen_url,
            local_model=args.local_qwen_model, timeout_sec=args.timeout_sec,
        )
        img, idir, mdir, odir = Path(args.image), Path(args.index_dir), Path(args.models_dir), Path(args.out_dir)
        bdir = Path(args.body_index_dir) if args.body_index_dir.strip() else None
        if slot == "outfit":
            res = recognize_outfit(img, idir, mdir, odir, vcfg)
        elif slot == "body":
            res = recognize_body(img, idir, mdir, odir, vcfg)
        elif slot == "legs":
            res = recognize_legs(img, idir, mdir, odir, vcfg, body_index_dir=bdir)
        elif slot == "feet":
            res = recognize_feet(img, idir, mdir, odir, vcfg)
        elif slot == "hands":
            res = recognize_hands(img, idir, mdir, odir, vcfg, body_index_dir=bdir)
        else:
            res = recognize_head(img, idir, mdir, odir, vcfg)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
