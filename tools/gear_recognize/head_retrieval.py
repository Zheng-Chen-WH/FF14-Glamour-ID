"""HEAD 生产检索引擎：GrayCoreOnly_NoCoarse 三路 RRF + 三层染色感知 + Top-N 拼图。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .feet_retrieval import encode_query_dinov3_core_cpu, make_feet_grid
from .head_prompts import (
    CORE_REGIONS_HEAD,
    REGIONS_HEAD,
    clean_structure_head,
    core_text_head,
    region_text_head,
    unified_text_head,
)
from .prompts import primary_families, undyeable_color_compatible
from .retrieval import CharIndex, encode_query_text_cpu

DEFAULT_REGION_W = {
    "crown_top": 1.3,
    "brim_visor": 1.1,
    "forehead_temple": 1.2,
    "eyes_face": 1.3,
    "side_ears": 1.1,
    "back_veil": 0.6,
}
DEFAULT_CORE_W = {"crown_top": 1.3, "forehead_temple": 1.2, "eyes_face": 1.3, "brim_visor": 1.1}
DEFAULT_WEIGHTS = {"text_full": 1.2, "text_core": 0.5, "dinov3_gray_core": 0.90}


def make_head_grid(
    variant_ids: list[str],
    crops_dir: Path,
    dest: Path,
    cols: int = 3,
    rows: int = 3,
) -> Path:
    """拼装 HEAD 480×480 方图候选编号网格（支持 3×3 与 3×2）。"""
    return make_feet_grid(variant_ids, crops_dir, dest, cols=cols, rows=rows, tile=(480, 480))


class HeadRetriever:
    """加载 data/gear_index/head 执行 HEAD 三路 RRF + 不可染软惩罚检索。"""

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
                    desc_map[rec.get("key") or rec["variant_id"]] = clean_structure_head(rec["description"])
        self.cdescs = [desc_map[v["variant_id"]] for v in self.variants]

        bge = np.load(index_dir / "emb_bge_m3.npz")
        vis = np.load(index_dir / "emb_dinov3.npz")
        emb_key = "db_coarse" if (self.use_coarse and "db_coarse" in bge) else "db_plain"
        self.db_cross = bge[emb_key].astype(np.float32)
        self.db_reg = bge["db_reg"].astype(np.float32)
        self.db_gray_core = vis["db_gray_core"].astype(np.float32)

        self.ti_full = CharIndex([unified_text_head(d, self.use_coarse) for d in self.cdescs])
        self.ti_core = CharIndex([core_text_head(d, self.use_coarse) for d in self.cdescs])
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

    def _text_scores(self, qdoc: dict[str, Any], q_cross: np.ndarray, q_regs: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        emb = self.db_cross @ q_cross
        lex = self.ti_full.score_all(unified_text_head(qdoc, self.use_coarse))
        nd = len(self.variants)
        rn, rd = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        cn, cd = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        for ri, reg in enumerate(REGIONS_HEAD):
            qv = q_regs.get(ri)
            if qv is None:
                continue
            dm = np.array([c["regions"][reg].get("status") == "present" and bool(region_text_head(c, reg)) for c in self.cdescs])
            cos = (self.db_reg[:, ri] @ qv) * dm
            w = float(self.region_w[reg])
            rn += w * cos
            rd += w * dm
            if reg in CORE_REGIONS_HEAD:
                cw = float(self.core_w[reg])
                cn += cw * cos
                cd += cw * dm
        reg_sc = np.divide(rn, rd, out=np.zeros(nd, dtype=np.float32), where=rd > 0)
        core_reg = np.divide(cn, cd, out=np.zeros(nd, dtype=np.float32), where=cd > 0)
        full_sc = 0.40 * lex + 0.30 * emb + 0.30 * reg_sc
        core_sc = 0.45 * self.ti_core.score_all(core_text_head(qdoc, self.use_coarse)) + 0.55 * core_reg
        pg = qdoc.get("perceived_gender", "unknown")
        if pg != "unknown":
            bonus = ((self.genders == pg) | (self.genders == "unisex")).astype(np.float32) * 0.02
            full_sc += bonus
            core_sc += bonus
        return full_sc, core_sc

    def retrieve_topn(self, qdoc: dict[str, Any], core_path: Path, dinov3_dir: Path, topn: int = 18) -> list[dict[str, Any]]:
        """执行 HEAD 三路 RRF + Layer 1 染色兼容惩罚，返回 Top-N 候选列表。"""
        q_cross, q_regs = encode_query_text_cpu(
            qdoc,
            regions=REGIONS_HEAD,
            unified_fn=lambda d: unified_text_head(d, self.use_coarse),
            region_fn=region_text_head,
        )
        text_full, text_core = self._text_scores(qdoc, q_cross, q_regs)
        s_gc = self.db_gray_core @ encode_query_dinov3_core_cpu(core_path, dinov3_dir)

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
            if self.group_max_dye.get(gkey, 0) == 0 and not any(undyeable_color_compatible(q_layout, self.cdescs[j].get("color_layout")) for j in self.by_group[gkey]):
                rrf[gi] *= 0.65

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
