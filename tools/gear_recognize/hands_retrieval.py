"""HANDS 生产检索引擎：五路 RRF（文本双路 + 灰度/彩色 DINOv3）+ 三层染色感知 + Top-N 拼图。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .feet_retrieval import make_feet_grid
from .hands_prompts import (
    CORE_REGIONS_HANDS,
    REGIONS_HANDS,
    clean_structure_hands,
    core_text_hands,
    region_text_hands,
    unified_text_hands,
)
from .prompts import primary_families, undyeable_color_compatible
from .retrieval import CharIndex, _DINO_LOCK, encode_query_text_cpu, load_dinov3_cpu, suppress_qdoc_regions

DEFAULT_REGION_W = {
    "cuff_wrist": 1.2,
    "back_hand": 1.4,
    "fingers": 1.4,
    "forearm_guard": 0.4,
    "knuckles_armor": 1.1,
    "straps_dangles": 0.7,
}
DEFAULT_CORE_W = {"cuff_wrist": 1.2, "back_hand": 1.4, "fingers": 1.4, "knuckles_armor": 1.1}
DEFAULT_WEIGHTS = {"text_full": 1.2, "text_core": 0.5, "dinov3_gray_core": 0.90}


def encode_query_dinov3_triplet(image_path: Path, dinov3_dir: Path) -> dict[str, np.ndarray]:
    """单次加载 DINOv3（单例缓存），同时编码 RGB 全图与灰度全图（灰度核心复用其向量）。"""
    import torch
    from PIL import Image

    proc, model = load_dinov3_cpu(dinov3_dir)
    rgb = Image.open(image_path).convert("RGB")
    gray = rgb.convert("L").convert("RGB")
    inputs = proc(images=[rgb, gray], return_tensors="pt")
    with _DINO_LOCK, torch.inference_mode():
        out = model(**inputs)
        feats = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
        vecs = torch.nn.functional.normalize(feats.float(), dim=-1).numpy().astype(np.float32)
    return {"gray_full": vecs[1], "gray_core": vecs[1], "rgb_full": vecs[0]}


def make_hands_grid(
    variant_ids: list[str],
    crops_dir: Path,
    dest: Path,
    cols: int = 3,
    rows: int = 3,
) -> Path:
    """拼装 HANDS 480×480 方图候选编号网格（支持 3×3 与 3×2）。"""
    return make_feet_grid(variant_ids, crops_dir, dest, cols=cols, rows=rows, tile=(480, 480))


def _coverage_penalty_hands(
    qdoc: dict[str, Any],
    cdescs: list[dict[str, Any]],
    idxs: list[int],
) -> float:
    """基于手指包覆度与手背/手指缺省状态施加遮挡门控的结构矛盾惩罚。"""
    q_rs = qdoc.get("regions") or {}
    q_fg_st = (q_rs.get("fingers") or {}).get("status", "")
    q_bh_st = (q_rs.get("back_hand") or {}).get("status", "")
    q_fc = qdoc.get("finger_coverage", "")
    mult = 1.0
    if q_fg_st != "occluded" and q_fc in ("不包裹手指", "全指包裹"):
        opp = "全指包裹" if q_fc == "不包裹手指" else "不包裹手指"
        if idxs and all(cdescs[j].get("finger_coverage") == opp for j in idxs):
            mult *= 0.65
    if q_bh_st == "absent" and q_fg_st == "absent":
        if idxs and all(
            ((cdescs[j].get("regions") or {}).get("back_hand") or {}).get("status") == "present"
            and ((cdescs[j].get("regions") or {}).get("fingers") or {}).get("status") == "present"
            for j in idxs
        ):
            mult *= 0.85
    return mult


class HandsRetriever:
    """加载 data/gear_index/hands 执行 HANDS 三路 RRF + 不可染软惩罚检索。"""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        manifest_path = index_dir / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        self.use_coarse = bool(self.manifest.get("use_coarse_tags", True))
        self.rrf_k = float(self.manifest.get("rrf_k", 15.0))
        self.rerank_mode = str(self.manifest.get("rerank_mode", "two_stage_18"))
        self.region_w = {**DEFAULT_REGION_W, **(self.manifest.get("region_weights") or {})}
        self.core_w = {**DEFAULT_CORE_W, **(self.manifest.get("core_weights") or {})}
        self.weights = {**DEFAULT_WEIGHTS, **(self.manifest.get("weights") or {})}

        self.variants: list[dict[str, Any]] = json.loads((index_dir / "variants.json").read_text(encoding="utf-8"))
        self.groups = {
            "e%04d_m%03x" % (g["sid"], g["mask"]): g
            for g in json.loads((index_dir / "groups.json").read_text(encoding="utf-8"))
        }

        desc_map: dict[str, dict[str, Any]] = {}
        with (index_dir / "descriptions.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    desc_map[rec.get("key") or rec["variant_id"]] = clean_structure_hands(rec["description"])
        self.cdescs = [desc_map[v["variant_id"]] for v in self.variants]

        bge = np.load(index_dir / "emb_bge_m3.npz")
        vis = np.load(index_dir / "emb_dinov3.npz")
        emb_key = "db_coarse" if (self.use_coarse and "db_coarse" in bge) else "db_plain"
        if emb_key == "db_plain":
            self.use_coarse = False
        self.db_cross = bge[emb_key].astype(np.float32)
        self.db_reg = bge["db_reg"].astype(np.float32)
        self.db_gray_core = vis["db_gray_core"].astype(np.float32)
        self.db_gray_full = vis["db_gray_full"].astype(np.float32) if "db_gray_full" in vis else self.db_gray_core
        self.db_rgb_full = vis["db_rgb_full"].astype(np.float32) if "db_rgb_full" in vis else self.db_gray_core

        self.ti_full = CharIndex([unified_text_hands(d, self.use_coarse) for d in self.cdescs])
        self.ti_core = CharIndex([core_text_hands(d, self.use_coarse) for d in self.cdescs])
        self.genders = np.array([v["gender"] for v in self.variants])
        self.ug = sorted({v["group_key"] for v in self.variants})
        g2i = {g: i for i, g in enumerate(self.ug)}
        self.gidx = np.array([g2i[v["group_key"]] for v in self.variants])
        self.by_group: dict[str, list[int]] = defaultdict(list)
        for idx, v in enumerate(self.variants):
            self.by_group[v["group_key"]].append(idx)
        self.group_max_dye = {
            gk: max((int(a.get("dye_count") or 0) for a in grp["aliases"]), default=0)
            for gk, grp in self.groups.items()
        }

    def _pick_representative(self, gkey: str, best_j: int, qdoc: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """明显染过色且组内存在可染版时自动优选可染别名。"""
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
        lex = self.ti_full.score_all(unified_text_hands(qeff, self.use_coarse))
        nd = len(self.variants)
        rn, rd = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        cn, cd = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        rscale = region_scale or {}
        sup = suppress_regions or set()
        for ri, reg in enumerate(REGIONS_HANDS):
            if reg in sup:
                continue
            qv = q_regs.get(ri)
            if qv is None:
                continue
            scale = float(rscale.get(reg, 1.0))
            if scale <= 0.0:
                continue
            dm = np.array([c["regions"][reg].get("status") == "present" and bool(region_text_hands(c, reg)) for c in self.cdescs])
            cos = (self.db_reg[:, ri] @ qv) * dm
            w = float(self.region_w[reg]) * scale
            rn += w * cos
            rd += w * dm
            if reg in CORE_REGIONS_HANDS:
                cw = float(self.core_w[reg]) * scale
                cn += cw * cos
                cd += cw * dm
        reg_sc = np.divide(rn, rd, out=np.zeros(nd, dtype=np.float32), where=rd > 0)
        core_reg = np.divide(cn, cd, out=np.zeros(nd, dtype=np.float32), where=cd > 0)
        full_sc = 0.40 * lex + 0.30 * emb + 0.30 * reg_sc
        core_sc = 0.45 * self.ti_core.score_all(core_text_hands(qeff, self.use_coarse)) + 0.55 * core_reg
        pg = qdoc.get("perceived_gender", "unknown")
        if pg != "unknown":
            bonus = ((self.genders == pg) | (self.genders == "unisex")).astype(np.float32) * 0.02
            full_sc += bonus
            core_sc += bonus
        return full_sc, core_sc

    def retrieve_topn(
        self,
        qdoc: dict[str, Any],
        image_path: Path,
        dinov3_dir: Path,
        topn: int = 18,
        region_scale: dict[str, float] | None = None,
        suppress_regions: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """执行 HANDS 五路 RRF + Layer 1 染色兼容惩罚，返回 Top-N 候选列表。"""
        q_cross, q_regs = encode_query_text_cpu(
            qdoc,
            regions=REGIONS_HANDS,
            unified_fn=lambda d: unified_text_hands(d, self.use_coarse),
            region_fn=region_text_hands,
        )
        text_full, text_core = self._text_scores(
            qdoc, q_cross, q_regs, region_scale=region_scale, suppress_regions=suppress_regions,
        )
        qv = encode_query_dinov3_triplet(image_path, dinov3_dir)
        s_gf = self.db_gray_full @ qv["gray_full"]
        s_gc = self.db_gray_core @ qv["gray_core"]
        s_rgb = self.db_rgb_full @ qv["rgb_full"]

        w = self.weights
        rrf = np.zeros(len(self.ug), dtype=np.float64)
        for weight, vec in (
            (float(w.get("text_full", 0)), text_full),
            (float(w.get("text_core", 0)), text_core),
            (float(w.get("dinov3_gray_full", 0)), s_gf),
            (float(w.get("dinov3_gray_core", 0)), s_gc),
            (float(w.get("dinov3_rgb_full", 0)), s_rgb),
        ):
            if weight <= 0:
                continue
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
            rrf[gi] *= _coverage_penalty_hands(qdoc, self.cdescs, idxs)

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
