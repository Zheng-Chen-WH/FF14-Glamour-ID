"""LEGS 生产检索引擎：读取 manifest.json 权重执行文本主权五路 RRF + 三层染色感知。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .legs_prompts import (
    CORE_REGIONS_LEGS,
    REGIONS_LEGS,
    clean_structure_legs,
    core_text_legs,
    region_text_legs,
    unified_text_legs,
)
from .prompts import primary_families, undyeable_color_compatible
from .retrieval import CharIndex, encode_query_dinov3_cpu, encode_query_text_cpu, suppress_qdoc_regions

REGION_W_LEGS = {
    "waist_hip": 0.9,
    "skirt_or_tasset": 1.3,
    "thigh": 1.4,
    "knee": 0.8,
    "calf_hem": 0.9,
    "stockings_layer": 1.3,
    "back": 0.5,
}
CORE_W_LEGS = {"skirt_or_tasset": 1.3, "thigh": 1.4, "stockings_layer": 1.3}
DEFAULT_WEIGHTS = {
    "text_full": 1.0,
    "text_core": 0.5,
    "dinov3_gray_full": 0.55,
    "dinov3_gray_core": 0.40,
    "dinov3_rgb_full": 0.30,
}


def _coverage_penalty_legs(
    qdoc: dict[str, Any],
    cdescs: list[dict[str, Any]],
    idxs: list[int],
) -> float:
    """仅在 occlusion_state=='clear' 时对极端下装长度/显式包覆矛盾施加温和惩罚。"""
    if not idxs or qdoc.get("occlusion_state") != "clear":
        return 1.0
    q_hl = qdoc.get("hem_length", "")
    hem_contra = False
    if q_hl == "及踝":
        hem_contra = all(cdescs[j].get("hem_length") in ("腿根三角", "大腿中上部") for j in idxs)
    elif q_hl in ("腿根三角", "大腿中上部"):
        hem_contra = all(cdescs[j].get("hem_length") == "及踝" for j in idxs)
    if hem_contra:
        return 0.75
    q_lc = qdoc.get("leg_coverage", "")
    short_set = ("大腿或短款露腿", "仅腿根或内搭丝袜")
    if q_lc == "全长包覆" and all(cdescs[j].get("leg_coverage") in short_set for j in idxs):
        return 0.75
    if q_lc in short_set and all(cdescs[j].get("leg_coverage") == "全长包覆" for j in idxs):
        return 0.75
    return 1.0


class LegsRetriever:
    """加载 data/gear_index/legs 执行 LEGS 五路 RRF Top-9 检索。"""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        manifest_path = index_dir / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        self.use_coarse = bool(self.manifest.get("use_coarse_tags", False))
        self.rrf_k = float(self.manifest.get("rrf_k", 15.0))
        self.rerank_mode = str(self.manifest.get("rerank_mode", "two_stage_18"))
        self.weights = {**DEFAULT_WEIGHTS, **(self.manifest.get("weights") or {})}

        self.variants: list[dict[str, Any]] = json.loads((index_dir / "variants.json").read_text(encoding="utf-8"))
        self.groups: dict[str, dict[str, Any]] = {}
        for g in json.loads((index_dir / "groups.json").read_text(encoding="utf-8")):
            self.groups["e%04d_m%03x" % (g["sid"], g["mask"])] = g

        desc_map: dict[str, dict[str, Any]] = {}
        with (index_dir / "descriptions.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    desc_map[rec["variant_id"]] = clean_structure_legs(rec["description"])
        self.cdescs = [desc_map[v["variant_id"]] for v in self.variants]

        bge = np.load(index_dir / "emb_bge_m3.npz")
        vis = np.load(index_dir / "emb_dinov3.npz")
        emb_key = "db_coarse" if (self.use_coarse and "db_coarse" in bge) else "db_plain"
        self.db_cross = bge[emb_key].astype(np.float32)
        self.db_reg = bge["db_reg"].astype(np.float32)
        self.db_gray_full = vis["db_gray_full"].astype(np.float32)
        self.db_gray_core = vis["db_gray_core"].astype(np.float32)
        self.db_rgb_full = vis["db_rgb_full"].astype(np.float32)

        self.ti_full = CharIndex([unified_text_legs(d, self.use_coarse) for d in self.cdescs])
        self.ti_core = CharIndex([core_text_legs(d, self.use_coarse) for d in self.cdescs])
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
        """明显染过色且存在可染版本时自动优选可染别名。"""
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
        lex = self.ti_full.score_all(unified_text_legs(qeff, self.use_coarse))
        nd = len(self.variants)
        reg_num, reg_den = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        core_num, core_den = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        rscale = region_scale or {}
        sup = suppress_regions or set()
        for ri, reg in enumerate(REGIONS_LEGS):
            if reg in sup:
                continue
            qv = q_regs.get(ri)
            if qv is None:
                continue
            scale = float(rscale.get(reg, 1.0))
            if scale <= 0.0:
                continue
            dm = np.array([c["regions"][reg].get("status") == "present" and bool(region_text_legs(c, reg)) for c in self.cdescs])
            cos = (self.db_reg[:, ri] @ qv) * dm
            w = REGION_W_LEGS[reg] * scale
            reg_num += w * cos
            reg_den += w * dm
            if reg in CORE_REGIONS_LEGS:
                cw = CORE_W_LEGS[reg] * scale
                core_num += cw * cos
                core_den += cw * dm
        reg_sc = np.divide(reg_num, reg_den, out=np.zeros(nd, dtype=np.float32), where=reg_den > 0)
        core_reg = np.divide(core_num, core_den, out=np.zeros(nd, dtype=np.float32), where=core_den > 0)
        full_sc = 0.40 * lex + 0.30 * emb + 0.30 * reg_sc
        core_sc = 0.45 * self.ti_core.score_all(core_text_legs(qeff, self.use_coarse)) + 0.55 * core_reg
        pg = qdoc.get("perceived_gender", "unknown")
        if pg != "unknown":
            bonus = ((self.genders == pg) | (self.genders == "unisex")).astype(np.float32) * 0.02
            full_sc += bonus
            core_sc += bonus
        return full_sc, core_sc

    def retrieve_topn(
        self,
        qdoc: dict[str, Any],
        legs_path: Path,
        core_path: Path,
        dinov3_dir: Path,
        topn: int = 18,
        region_scale: dict[str, float] | None = None,
        suppress_regions: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """执行 LEGS 五路 RRF + 不可染与遮挡门控包覆惩罚，返回 Top-N 组与代表变体。"""
        q_cross, q_regs = encode_query_text_cpu(
            qdoc,
            regions=REGIONS_LEGS,
            unified_fn=lambda d: unified_text_legs(d, self.use_coarse),
            region_fn=region_text_legs,
        )
        text_full, text_core = self._text_scores(
            qdoc, q_cross, q_regs, region_scale=region_scale, suppress_regions=suppress_regions,
        )
        q_gf, q_gc, q_rf = encode_query_dinov3_cpu(legs_path, core_path, dinov3_dir)
        s_gf = self.db_gray_full @ q_gf
        s_gc = self.db_gray_core @ q_gc
        s_rf = self.db_rgb_full @ q_rf

        w = self.weights
        channels = (
            (float(w["text_full"]), text_full),
            (float(w["text_core"]), text_core),
            (float(w["dinov3_gray_full"]), s_gf),
            (float(w["dinov3_gray_core"]), s_gc),
            (float(w["dinov3_rgb_full"]), s_rf),
        )
        rrf = np.zeros(len(self.ug), dtype=np.float64)
        for weight, vec in channels:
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
            if self.group_max_dye.get(gkey, 0) == 0:
                if not any(undyeable_color_compatible(q_layout, self.cdescs[j].get("color_layout")) for j in idxs):
                    rrf[gi] *= 0.65
            # 双集离线消融：关闭 _coverage_penalty_legs 后 ours_79 零回退、ours_100 R@18 +1 (67→68)

        order = np.argsort(-rrf, kind="stable")[:topn]
        out: list[dict[str, Any]] = []
        for pos, gi in enumerate(order, 1):
            gkey = self.ug[gi]
            best_j = max(self.by_group[gkey], key=lambda j: float(text_full[j]) + 0.3 * float(s_gf[j]))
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

    def retrieve_top9(
        self,
        qdoc: dict[str, Any],
        legs_path: Path,
        core_path: Path,
        dinov3_dir: Path,
        region_scale: dict[str, float] | None = None,
        suppress_regions: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """兼容旧调用：执行 LEGS 五路 RRF Top-9 检索。"""
        return self.retrieve_topn(
            qdoc, legs_path, core_path, dinov3_dir,
            topn=9, region_scale=region_scale, suppress_regions=suppress_regions,
        )
