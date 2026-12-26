"""FEET 生产检索引擎：v2 抗透视权重 + 紧裁灰度 DINOv3 三路 RRF + Top-N 拼图。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .feet_prompts import (
    CORE_REGIONS_FEET,
    REGIONS_FEET,
    clean_structure_feet,
    core_text_feet,
    region_text_feet,
    unified_text_feet,
)
from .prompts import primary_families, undyeable_color_compatible
from .retrieval import CharIndex, _DINO_LOCK, _load_font, encode_query_text_cpu, load_dinov3_cpu, suppress_qdoc_regions

DEFAULT_REGION_W = {
    "toe_vamp": 1.0,
    "instep_ankle": 1.5,
    "heel_sole": 0.25,
    "shaft_calf": 1.3,
    "cuff_knee": 1.1,
    "back_heel": 0.30,
}
DEFAULT_CORE_W = {"toe_vamp": 1.0, "instep_ankle": 1.6}
DEFAULT_WEIGHTS = {"text_full": 1.2, "text_core": 0.5, "dinov3_gray_core": 0.90}


def encode_query_dinov3_core_cpu(core_path: Path, dinov3_dir: Path) -> np.ndarray:
    """用 CPU DINOv3 仅编码单张紧裁鞋区灰度图（单例缓存，比三路全编码快 3 倍）。"""
    import torch

    proc, model = load_dinov3_cpu(dinov3_dir)
    gray_im = Image.open(core_path).convert("L").convert("RGB")
    inputs = proc(images=[gray_im], return_tensors="pt")
    with _DINO_LOCK, torch.inference_mode():
        out = model(**inputs)
        feats = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
        vec = torch.nn.functional.normalize(feats.float(), dim=-1).numpy()[0].astype(np.float32)
    return vec


def make_feet_grid(
    variant_ids: list[str],
    crops_dir: Path,
    dest: Path,
    cols: int = 3,
    rows: int = 3,
    tile: tuple[int, int] = (420, 600),
) -> Path:
    """拼装带黑底黄字编号 1~N 的候选渲染网格（支持 3×3 与 3×2）。"""
    canvas = Image.new("RGB", (cols * tile[0], rows * tile[1]), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(26)
    for idx, vid in enumerate(variant_ids[: cols * rows]):
        row, col = divmod(idx, cols)
        x0, y0 = col * tile[0], row * tile[1]
        src = Image.open(crops_dir / f"{vid}.jpg").convert("RGB")
        if src.size != tile:
            fit = ImageOps.contain(src, tile, Image.Resampling.LANCZOS)
            bg = Image.new("RGB", tile, (255, 255, 255))
            bg.paste(fit, ((tile[0] - fit.width) // 2, (tile[1] - fit.height) // 2))
            src = bg
        canvas.paste(src, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile[0] - 1, y0 + tile[1] - 1], outline=(75, 75, 75), width=3)
        draw.rectangle([x0 + 3, y0 + 3, x0 + 55, y0 + 43], fill=(22, 22, 22))
        draw.text((x0 + 11, y0 + 2), str(idx + 1), fill=(255, 220, 80), font=font)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, quality=92, subsampling=0)
    return dest


def _coverage_penalty_feet(
    qdoc: dict[str, Any],
    cdescs: list[dict[str, Any]],
    idxs: list[int],
) -> float:
    """基于靴筒高度（非对称：仅防高筒→低帮真矛盾）与显式 toe_coverage 施加遮挡门控惩罚。

    说明：FF14 存在大量连体长袜高跟鞋及被裙裤遮住靴筒的长靴，Q=低帮 vs DB=过膝
    往往属于视觉可见范围差异而非装备矛盾，因此仅在 Q=及膝或过膝 且 DB=低帮 时惩罚。
    """
    mult = 1.0
    if not idxs:
        return mult
    q_sh = qdoc.get("shaft_height", "")
    if qdoc.get("occlusion_state") == "clear" and q_sh == "及膝或过膝":
        if all(cdescs[j].get("shaft_height") == "低帮(脚踝以下)" for j in idxs):
            mult *= 0.70
    q_tv_st = ((qdoc.get("regions") or {}).get("toe_vamp") or {}).get("status", "")
    q_tc = qdoc.get("toe_coverage", "")
    if q_tv_st == "present" and q_tc in ("全包鞋头", "露脚趾或鱼嘴"):
        opp_tc = "露脚趾或鱼嘴" if q_tc == "全包鞋头" else "全包鞋头"
        if all(cdescs[j].get("toe_coverage") == opp_tc for j in idxs):
            mult *= 0.70
    return mult


class FeetRetriever:
    """加载 data/gear_index/feet 执行 FEET v2 三路 RRF + 不可染软惩罚检索。"""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        manifest_path = index_dir / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        self.use_coarse = bool(self.manifest.get("use_coarse_tags", False))
        self.rrf_k = float(self.manifest.get("rrf_k", 15.0))
        self.rerank_mode = str(self.manifest.get("rerank_mode", "two_stage_18"))
        self.region_w = {**DEFAULT_REGION_W, **(self.manifest.get("region_weights") or {})}
        self.core_w = {**DEFAULT_CORE_W, **(self.manifest.get("core_weights") or {})}
        self.weights = {**DEFAULT_WEIGHTS, **(self.manifest.get("weights") or {})}
        # 双集（ours_79 + ours_100）离线消融验证：FEET 在靴筒遮挡场景下视觉远强于文本，
        # 将旧索引默认 0.9 提升至 1.3 可让 ours_100 R@9 +7 / R@18 +10 且 ours_79 零回退。
        if float(self.weights.get("dinov3_gray_core", 0.0)) == 0.9:
            self.weights["dinov3_gray_core"] = 1.3

        self.variants: list[dict[str, Any]] = json.loads((index_dir / "variants.json").read_text(encoding="utf-8"))
        self.groups = {"e%04d_m%03x" % (g["sid"], g["mask"]): g for g in json.loads((index_dir / "groups.json").read_text(encoding="utf-8"))}

        desc_map: dict[str, dict[str, Any]] = {}
        with (index_dir / "descriptions.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    desc_map[rec["key"]] = clean_structure_feet(rec["description"])
        self.cdescs = [desc_map[v["variant_id"]] for v in self.variants]

        bge = np.load(index_dir / "emb_bge_m3.npz")
        vis = np.load(index_dir / "emb_dinov3.npz")
        emb_key = "db_coarse" if (self.use_coarse and "db_coarse" in bge) else "db_plain"
        self.db_cross = bge[emb_key].astype(np.float32)
        self.db_reg = bge["db_reg"].astype(np.float32)
        self.db_gray_core = vis["db_gray_core"].astype(np.float32)

        self.ti_full = CharIndex([unified_text_feet(d, self.use_coarse) for d in self.cdescs])
        self.ti_core = CharIndex([core_text_feet(d) for d in self.cdescs])
        self.genders = np.array([v["gender"] for v in self.variants])
        self.ug = sorted({v["group_key"] for v in self.variants})
        g2i = {g: i for i, g in enumerate(self.ug)}
        self.gidx = np.array([g2i[v["group_key"]] for v in self.variants])
        self.by_group: dict[str, list[int]] = defaultdict(list)
        for idx, v in enumerate(self.variants):
            self.by_group[v["group_key"]].append(idx)
        self.group_max_dye = {gk: max((int(a.get("dye_count") or 0) for a in grp["aliases"]), default=0) for gk, grp in self.groups.items()}

    def _pick_representative(self, gkey: str, best_j: int, qdoc: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        grp = self.groups[gkey]
        rep_id = self.variants[best_j]["representative_item_id"]
        default_item = next((a for a in grp["aliases"] if a["item_id"] == rep_id), grp["aliases"][0])
        q_pf = primary_families(qdoc.get("color_layout"))
        db_pf = primary_families(self.cdescs[best_j].get("color_layout"))
        appears_dyed = bool(q_pf and db_pf and not (q_pf & db_pf))
        if appears_dyed and self.group_max_dye.get(gkey, 0) > 0:
            chosen = max(grp["aliases"], key=lambda a: (int(a.get("dye_count") or 0), -int(a["item_id"])))
            return chosen, True
        return default_item, appears_dyed

    def _text_scores(
        self,
        qdoc: dict[str, Any],
        q_cross: np.ndarray,
        q_regs: dict[int, np.ndarray],
        region_scale: dict[str, float] | None = None,
        suppress_regions: set[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        qeff = suppress_qdoc_regions(qdoc, suppress_regions)
        emb = self.db_cross @ q_cross
        lex = self.ti_full.score_all(unified_text_feet(qeff, self.use_coarse))
        nd = len(self.variants)
        rn, rd = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        cn, cd = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        rscale = region_scale or {}
        sup = suppress_regions or set()
        for ri, reg in enumerate(REGIONS_FEET):
            if reg in sup:
                continue
            qv = q_regs.get(ri)
            if qv is None:
                continue
            scale = float(rscale.get(reg, 1.0))
            if scale <= 0.0:
                continue
            dm = np.array([c["regions"][reg].get("status") == "present" and bool(region_text_feet(c, reg)) for c in self.cdescs])
            cos = (self.db_reg[:, ri] @ qv) * dm
            w = float(self.region_w[reg]) * scale
            rn += w * cos
            rd += w * dm
            if reg in CORE_REGIONS_FEET:
                cw = float(self.core_w[reg]) * scale
                cn += cw * cos
                cd += cw * dm
        reg_sc = np.divide(rn, rd, out=np.zeros(nd, dtype=np.float32), where=rd > 0)
        core_reg = np.divide(cn, cd, out=np.zeros(nd, dtype=np.float32), where=cd > 0)
        full_sc = 0.40 * lex + 0.30 * emb + 0.30 * reg_sc
        core_sc = 0.45 * self.ti_core.score_all(core_text_feet(qeff)) + 0.55 * core_reg
        pg = qdoc.get("perceived_gender", "unknown")
        if pg != "unknown":
            bonus = ((self.genders == pg) | (self.genders == "unisex")).astype(np.float32) * 0.02
            full_sc += bonus
            core_sc += bonus
        return full_sc, core_sc

    def retrieve_from_features(
        self,
        qdoc: dict[str, Any],
        q_cross: np.ndarray,
        q_regs: dict[int, np.ndarray],
        q_gc: np.ndarray,
        topn: int = 18,
        region_scale: dict[str, float] | None = None,
        suppress_regions: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """复用已编码特征执行 FEET v2 三路 RRF 检索（供 Stage 4 零 Query 重排复用）。"""
        text_full, text_core = self._text_scores(
            qdoc, q_cross, q_regs, region_scale=region_scale, suppress_regions=suppress_regions,
        )
        s_gc = self.db_gray_core @ q_gc

        w = self.weights
        rrf = np.zeros(len(self.ug), dtype=np.float64)
        for weight, vec in ((float(w["text_full"]), text_full), (float(w["text_core"]), text_core), (float(w["dinov3_gray_core"]), s_gc)):
            best = np.full(len(self.ug), -1e9, dtype=np.float64)
            for j, val in enumerate(vec):
                gi = self.gidx[j]
                if val > best[gi]:
                    best[gi] = float(val)
            for rk, gi in enumerate(np.argsort(-best, kind="stable"), 1):
                rrf[gi] += weight / (self.rrf_k + rk)

        q_layout = qdoc.get("color_layout")
        for gi, gkey in enumerate(self.ug):
            idxs = self.by_group[gkey]
            if self.group_max_dye.get(gkey, 0) == 0 and not any(undyeable_color_compatible(q_layout, self.cdescs[j].get("color_layout")) for j in idxs):
                rrf[gi] *= 0.65
            rrf[gi] *= _coverage_penalty_feet(qdoc, self.cdescs, idxs)

        order = np.argsort(-rrf, kind="stable")[:topn]
        out: list[dict[str, Any]] = []
        for pos, gi in enumerate(order, 1):
            gkey = self.ug[gi]
            best_j = max(self.by_group[gkey], key=lambda j: float(text_full[j]) + 0.3 * float(s_gc[j]))
            grp = self.groups[gkey]
            rep_item, appears_dyed = self._pick_representative(gkey, best_j, qdoc)
            max_dye = self.group_max_dye.get(gkey, 0)
            aliases = [a["name"] for a in grp["aliases"] if a["name"] != rep_item["name"]]
            out.append({
                "id": pos,
                "group_key": gkey,
                "variant_id": self.variants[best_j]["variant_id"],
                "item_id": rep_item["item_id"],
                "name": rep_item["name"],
                "aliases": aliases[:8],
                "dyeable": max_dye > 0,
                "dye_count": int(rep_item.get("dye_count") or 0),
                "max_dye_count": max_dye,
                "appears_dyed": appears_dyed,
                "rrf_score": round(float(rrf[gi]), 6),
            })
        return out

    def retrieve_topn(
        self,
        qdoc: dict[str, Any],
        core_path: Path,
        dinov3_dir: Path,
        topn: int = 18,
        region_scale: dict[str, float] | None = None,
        suppress_regions: set[str] | None = None,
        return_features: bool = False,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
        """执行 FEET v2 三路 RRF + Layer 1 染色兼容惩罚，返回 Top-N 候选列表。"""
        q_cross, q_regs = encode_query_text_cpu(
            qdoc,
            regions=REGIONS_FEET,
            unified_fn=lambda d: unified_text_feet(d, self.use_coarse),
            region_fn=region_text_feet,
        )
        q_gc = encode_query_dinov3_core_cpu(core_path, dinov3_dir)
        out = self.retrieve_from_features(
            qdoc, q_cross, q_regs, q_gc, topn=topn,
            region_scale=region_scale, suppress_regions=suppress_regions,
        )
        if return_features:
            return out, {"q_cross": q_cross, "q_regs": q_regs, "q_gc": q_gc}
        return out
