"""方案 B 生产检索引擎：CPU BGE-M3 + 汉字 2-3-gram + 单模型 DINOv3（batch=3）五路 RRF + 拼图。"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .prompts import (
    CORE_REGIONS,
    REGIONS,
    clean_structure,
    core_text,
    primary_families,
    region_text,
    undyeable_color_compatible,
    unified_text,
)

REGION_W = {"collar": 1.2, "shoulders": 1.2, "front": 1.2, "sleeves": 1.2,
            "cuffs": 0.8, "waist": 0.6, "hem": 0.6, "back": 0.5}
CORE_W = {"collar": 1.2, "shoulders": 1.0, "front": 1.4, "waist": 0.8}
FONT_PATHS = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
_BGE_LOCK = threading.Lock()
_BGE_CACHE: tuple[Any, Any] | None = None
_DINO_LOCK = threading.Lock()
_DINO_CACHE: dict[str, tuple[Any, Any]] = {}


def suppress_qdoc_regions(qdoc: dict[str, Any], suppress_regions: set[str] | None) -> dict[str, Any]:
    """返回浅拷贝后的 qdoc，将受 EQP 抑制的分区置为 occluded 以免污染全文词法匹配。"""
    if not suppress_regions:
        return qdoc
    eff = copy.deepcopy(qdoc)
    regs = eff.get("regions") or {}
    for reg in suppress_regions:
        if reg in regs:
            regs[reg]["status"] = "occluded"
            regs[reg]["style"] = ""
            regs[reg]["features"] = []
    if eff.get("distinctive"):
        eff["distinctive"] = [d for d in eff["distinctive"] if d.get("region") not in suppress_regions]
    return eff


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _grams(text: str) -> Counter:
    cleaned = re.sub(r"[^\w]+", "", str(text).lower())
    out: Counter = Counter()
    for n in (2, 3):
        out.update(cleaned[i : i + n] for i in range(max(0, len(cleaned) - n + 1)))
    return out


class CharIndex:
    """DB 侧拟合 IDF 的字符 2-3-gram TF-IDF 索引。"""

    def __init__(self, texts: list[str]) -> None:
        counts = [_grams(t) for t in texts]
        df: Counter = Counter()
        for c in counts:
            df.update(c.keys())
        self.idf = {g: math.log((len(texts) + 1) / (v + 1)) + 1 for g, v in df.items()}
        self.vecs = [self._to_vec(c) for c in counts]

    def _to_vec(self, counts: Counter) -> dict[str, float]:
        vec = {g: (1 + math.log(n)) * self.idf.get(g, 0.0) for g, n in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {g: v / norm for g, v in vec.items()}

    def score_all(self, query_str: str) -> np.ndarray:
        qv = self._to_vec(_grams(query_str))
        return np.array([sum(qv[g] * dv[g] for g in qv if g in dv) for dv in self.vecs], dtype=np.float32)


def _load_bge_cpu():
    """线程安全单例加载 CPU BGE-M3；支持 GEAR_RECOGNIZE_BGE_DIR 指向离线 fp16 safetensors 目录。"""
    global _BGE_CACHE
    with _BGE_LOCK:
        if _BGE_CACHE is not None:
            return _BGE_CACHE
        import torch
        from transformers import AutoModel, AutoTokenizer

        bge_src = os.environ.get("GEAR_RECOGNIZE_BGE_DIR", "").strip() or "BAAI/bge-m3"
        try:
            tok = AutoTokenizer.from_pretrained(bge_src, local_files_only=True)
            model = AutoModel.from_pretrained(bge_src, local_files_only=True, dtype=torch.float32).eval()
        except OSError as exc:
            if bge_src != "BAAI/bge-m3":
                raise RuntimeError(f"离线 BGE-M3 模型目录不可用或缺少文件：{bge_src}（{exc}）") from exc
            tok = AutoTokenizer.from_pretrained(bge_src)
            model = AutoModel.from_pretrained(bge_src, dtype=torch.float32).eval()
        _BGE_CACHE = (tok, model)
        return _BGE_CACHE


def load_dinov3_cpu(dinov3_dir: Path) -> tuple[Any, Any]:
    """进程内线程安全单例加载 CPU DINOv3，避免多槽位协同重复加载权重。"""
    key = str(Path(dinov3_dir).resolve())
    with _DINO_LOCK:
        cached = _DINO_CACHE.get(key)
        if cached is not None:
            return cached
        from transformers import AutoImageProcessor, AutoModel

        proc = AutoImageProcessor.from_pretrained(key, local_files_only=True)
        model = AutoModel.from_pretrained(key, local_files_only=True).eval()
        _DINO_CACHE[key] = (proc, model)
        return _DINO_CACHE[key]


def encode_query_text_cpu(
    qdoc: dict[str, Any],
    regions: tuple[str, ...] = REGIONS,
    unified_fn: Any = unified_text,
    region_fn: Any = region_text,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """在 CPU 上单次前向编码 Query 的全文与 present 分区 BGE-M3 CLS 向量。"""
    import torch

    tok, model = _load_bge_cpu()
    items: list[tuple[int, str]] = [(-1, unified_fn(qdoc) or "空白")]
    for ri, reg in enumerate(regions):
        txt = region_fn(qdoc, reg)
        if txt:
            items.append((ri, txt))
    batch = tok([x[1] for x in items], padding=True, truncation=True, max_length=512, return_tensors="pt")
    with _BGE_LOCK, torch.inference_mode():
        feats = model(**batch).last_hidden_state[:, 0].float()
        feats = torch.nn.functional.normalize(feats, dim=-1).numpy()
    q_cross = feats[0]
    q_regs = {ri: feats[pos] for pos, (ri, _) in enumerate(items[1:], 1)}
    return q_cross, q_regs


def encode_query_dinov3_cpu(body_path: Path, torso_path: Path, dinov3_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用单个 343 MB DINOv3 在一次 batch=3 内同时输出灰全/灰躯干/彩全向量。"""
    import torch

    proc, model = load_dinov3_cpu(dinov3_dir)
    rgb_full = Image.open(body_path).convert("RGB")
    gray_full = rgb_full.convert("L").convert("RGB")
    gray_torso = Image.open(torso_path).convert("L").convert("RGB")
    inputs = proc(images=[gray_full, gray_torso, rgb_full], return_tensors="pt")
    with _DINO_LOCK, torch.inference_mode():
        out = model(**inputs)
        feats = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
        feats = torch.nn.functional.normalize(feats.float(), dim=-1).numpy()
    return feats[0], feats[1], feats[2]


def should_expand_body_top18(cands: list[dict[str, Any]], meta: dict[str, Any] | None) -> bool:
    """判断 BODY 是否值得从 Top-9 扩展至两段 Top-18 重排。

    依据 176 图（ours_79 + ours_100）离线特征分析：7 个 R@9→R@18 增益样本
    全部存在文本/视觉 Top-1 分歧（text_vis_disagree=True），其中 6/7 的 top1_rrf <= 0.1178。
    """
    if len(cands) <= 9 or not meta:
        return False
    return bool(meta.get("text_vis_disagree", False)) and float(meta.get("top1_rrf", 1.0)) < 0.120


class BodyRetriever:
    """加载 data/gear_index/body 执行五路 RRF Top-9 检索。"""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.variants: list[dict[str, Any]] = json.loads((index_dir / "variants.json").read_text(encoding="utf-8"))
        self.groups: dict[str, dict[str, Any]] = {}
        for g in json.loads((index_dir / "groups.json").read_text(encoding="utf-8")):
            self.groups["e%04d_m%03x" % (g["sid"], g["mask"])] = g

        desc_map: dict[str, dict[str, Any]] = {}
        with (index_dir / "descriptions.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    desc_map[rec["variant_id"]] = clean_structure(rec["description"])
        self.cdescs = [desc_map[v["variant_id"]] for v in self.variants]

        bge = np.load(index_dir / "emb_bge_m3.npz")
        vis = np.load(index_dir / "emb_dinov3.npz")
        self.db_cross = bge["db_cross"].astype(np.float32)
        self.db_reg = bge["db_reg"].astype(np.float32)
        self.db_gray_full = vis["db_gray_full"].astype(np.float32)
        self.db_gray_torso = vis["db_gray_torso"].astype(np.float32)
        self.db_rgb_full = vis["db_rgb_full"].astype(np.float32)

        self.ti_full = CharIndex([unified_text(d) for d in self.cdescs])
        self.ti_core = CharIndex([core_text(d) for d in self.cdescs])
        self.genders = np.array([v["gender"] for v in self.variants])
        self.ug = sorted({v["group_key"] for v in self.variants})
        g2i = {g: i for i, g in enumerate(self.ug)}
        self.gidx = np.array([g2i[v["group_key"]] for v in self.variants])
        self.by_group: dict[str, list[int]] = defaultdict(list)
        for idx, v in enumerate(self.variants):
            self.by_group[v["group_key"]].append(idx)
        self.group_max_dye = {
            gkey: max((int(a.get("dye_count", 0)) for a in grp["aliases"]), default=0)
            for gkey, grp in self.groups.items()
        }

    def _pick_representative(self, gkey: str, best_j: int, qdoc: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """在同模组内选最贴合的代表道具名：明显染过色且存在可染版本时优先选可染版。"""
        grp = self.groups[gkey]
        rep_id = self.variants[best_j]["representative_item_id"]
        default_item = next((a for a in grp["aliases"] if a["item_id"] == rep_id), grp["aliases"][0])
        q_pf = primary_families(qdoc.get("color_layout"))
        db_pf = primary_families(self.cdescs[best_j].get("color_layout"))
        appears_dyed = bool(q_pf and db_pf and not (q_pf & db_pf))
        if appears_dyed and self.group_max_dye.get(gkey, 0) > 0:
            chosen = max(grp["aliases"], key=lambda a: (int(a.get("dye_count", 0)), -int(a["item_id"])))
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
        lex = self.ti_full.score_all(unified_text(qeff))
        nd = len(self.variants)
        reg_num, reg_den = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        core_num, core_den = np.zeros(nd, dtype=np.float32), np.zeros(nd, dtype=np.float32)
        rscale = region_scale or {}
        sup = suppress_regions or set()
        for ri, reg in enumerate(REGIONS):
            if reg in sup:
                continue
            qv = q_regs.get(ri)
            if qv is None:
                continue
            scale = float(rscale.get(reg, 1.0))
            if scale <= 0.0:
                continue
            dm = np.array([c["regions"][reg].get("status") == "present" and bool(region_text(c, reg)) for c in self.cdescs])
            cos = (self.db_reg[:, ri] @ qv) * dm
            w = REGION_W[reg] * scale
            reg_num += w * cos
            reg_den += w * dm
            if reg in CORE_REGIONS:
                cw = CORE_W[reg] * scale
                core_num += cw * cos
                core_den += cw * dm
        reg_sc = np.divide(reg_num, reg_den, out=np.zeros(nd, dtype=np.float32), where=reg_den > 0)
        core_reg = np.divide(core_num, core_den, out=np.zeros(nd, dtype=np.float32), where=core_den > 0)
        full_sc = 0.40 * lex + 0.30 * emb + 0.30 * reg_sc
        core_sc = 0.45 * self.ti_core.score_all(core_text(qeff)) + 0.55 * core_reg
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
        q_gf: np.ndarray,
        q_gt: np.ndarray,
        q_rf: np.ndarray,
        region_scale: dict[str, float] | None = None,
        suppress_regions: set[str] | None = None,
        channel_scale: dict[str, float] | None = None,
        text_quota: int = 2,
        topn: int = 9,
        return_meta: bool = False,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
        """复用已编码特征执行 BODY 五路 RRF 检索（支持 Top-18 与低置信度诊断元数据）。"""
        text_full, text_core = self._text_scores(
            qdoc, q_cross, q_regs, region_scale=region_scale, suppress_regions=suppress_regions,
        )
        s_gf = self.db_gray_full @ q_gf
        s_gt = self.db_gray_torso @ q_gt
        s_rf = self.db_rgb_full @ q_rf
        cs = channel_scale or {}
        channels = (
            (1.0 * float(cs.get("text_full", 1.0)), text_full),
            (0.5 * float(cs.get("text_core", 1.0)), text_core),
            (0.7 * float(cs.get("dinov3_gray_full", 1.0)), s_gf),
            (0.5 * float(cs.get("dinov3_gray_torso", 1.0)), s_gt),
            (0.2 * float(cs.get("dinov3_rgb_full", 1.0)), s_rf),
        )
        rrf = np.zeros(len(self.ug), dtype=np.float64)
        ch_top1: dict[int, int] = {}
        for idx_ch, (weight, vec) in enumerate(channels):
            if weight <= 0:
                continue
            best = np.full(len(self.ug), -1e9, dtype=np.float64)
            for j, val in enumerate(vec):
                gi = self.gidx[j]
                if val > best[gi]:
                    best[gi] = float(val)
            ord_ch = np.argsort(-best, kind="stable")
            if len(ord_ch) > 0:
                ch_top1[idx_ch] = int(ord_ch[0])
            for rk, gi in enumerate(ord_ch, 1):
                rrf[gi] += weight / (15.0 + rk)

        q_layout = qdoc.get("color_layout")
        pen = np.ones(len(self.ug), dtype=np.float64)
        for gi, gkey in enumerate(self.ug):
            if self.group_max_dye.get(gkey, 0) == 0:
                if not any(undyeable_color_compatible(q_layout, self.cdescs[j].get("color_layout")) for j in self.by_group[gkey]):
                    pen[gi] = 0.65
        rrf *= pen

        want = max(9, int(topn))
        full_order = [int(gi) for gi in np.argsort(-rrf, kind="stable")[:want]]
        order = list(full_order[:9])
        quota = max(0, int(text_quota))
        if quota > 0 and len(self.ug) > 0:
            tf_best = np.full(len(self.ug), -1e9, dtype=np.float64)
            for j, val in enumerate(text_full):
                gi = self.gidx[j]
                if val > tf_best[gi]:
                    tf_best[gi] = float(val)
            tf_best *= pen
            tf_top = [int(gi) for gi in np.argsort(-tf_best, kind="stable")[:quota]]
            for gi in reversed(tf_top):
                if gi not in order and order:
                    order.pop()
                    order.append(gi)
        if int(topn) > 9:
            for gi in full_order:
                if len(order) >= int(topn):
                    break
                if gi not in order:
                    order.append(gi)
        else:
            order = order[: int(topn)]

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
                "dye_count": int(rep_item.get("dye_count", 0)),
                "max_dye_count": max_dye,
                "appears_dyed": appears_dyed,
                "rrf_score": round(float(rrf[gi]), 6),
            })
        if return_meta:
            top1_rrf = float(rrf[full_order[0]]) if full_order else 0.0
            top2_rrf = float(rrf[full_order[1]]) if len(full_order) > 1 else 0.0
            meta = {
                "top1_rrf": round(top1_rrf, 6),
                "top2_rrf": round(top2_rrf, 6),
                "ratio12": round(top1_rrf / max(top2_rrf, 1e-9), 4) if top2_rrf > 0 else 999.0,
                "text_vis_disagree": (0 in ch_top1 and 2 in ch_top1 and ch_top1[0] != ch_top1[2]),
            }
            return out, meta
        return out

    def retrieve_topn(
        self,
        qdoc: dict[str, Any],
        body_path: Path,
        torso_path: Path,
        dinov3_dir: Path,
        topn: int = 18,
        region_scale: dict[str, float] | None = None,
        suppress_regions: set[str] | None = None,
        channel_scale: dict[str, float] | None = None,
        text_quota: int = 2,
        return_meta: bool = False,
        return_features: bool = False,
    ) -> Any:
        """执行 5 路方案 B 融合检索，返回 Top-N 组与代表变体（可选返回诊断元数据或特征）。"""
        q_cross, q_regs = encode_query_text_cpu(qdoc)
        q_gf, q_gt, q_rf = encode_query_dinov3_cpu(body_path, torso_path, dinov3_dir)
        res = self.retrieve_from_features(
            qdoc, q_cross, q_regs, q_gf, q_gt, q_rf,
            region_scale=region_scale, suppress_regions=suppress_regions,
            channel_scale=channel_scale, text_quota=text_quota,
            topn=topn, return_meta=return_meta,
        )
        if return_features:
            feats = {"q_cross": q_cross, "q_regs": q_regs, "q_gf": q_gf, "q_gt": q_gt, "q_rf": q_rf}
            if return_meta:
                return res[0], res[1], feats
            return res, feats
        return res

    def retrieve_top9(
        self,
        qdoc: dict[str, Any],
        body_path: Path,
        torso_path: Path,
        dinov3_dir: Path,
        region_scale: dict[str, float] | None = None,
        suppress_regions: set[str] | None = None,
        channel_scale: dict[str, float] | None = None,
        return_features: bool = False,
        text_quota: int = 2,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
        """执行 5 路方案 B 融合检索，返回 Top-9 组与代表变体（向后兼容包装）。"""
        return self.retrieve_topn(
            qdoc, body_path, torso_path, dinov3_dir,
            topn=9, region_scale=region_scale, suppress_regions=suppress_regions,
            channel_scale=channel_scale, text_quota=text_quota,
            return_features=return_features,
        )


def make_rerank_grid(variant_ids: list[str], crops_dir: Path, dest: Path, cols: int = 3, rows: int = 3) -> Path:
    """拼装带黑底黄字编号 1~N 的正面渲染网格（默认 3×3，兼容 3×2 两阶段淘汰赛）。"""
    tile = (420, 600)
    limit = cols * rows
    canvas = Image.new("RGB", (cols * tile[0], rows * tile[1]), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(26)
    for idx, vid in enumerate(variant_ids[:limit]):
        row, col = divmod(idx, cols)
        x0, y0 = col * tile[0], row * tile[1]
        canvas.paste(Image.open(crops_dir / f"{vid}.jpg").convert("RGB"), (x0, y0))
        draw.rectangle([x0, y0, x0 + tile[0] - 1, y0 + tile[1] - 1], outline=(75, 75, 75), width=3)
        draw.rectangle([x0 + 3, y0 + 3, x0 + 55, y0 + 43], fill=(22, 22, 22))
        draw.text((x0 + 11, y0 + 2), str(idx + 1), fill=(255, 220, 80), font=font)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, quality=92, subsampling=0)
    return dest


def make_comparison_image(body_crop: Path, top3: list[dict[str, Any]], crops_dir: Path, dest: Path) -> Path:
    """生成「原图躯干 + Top-3 官方模型渲染」横排对比 PNG 供群友肉眼核验。"""
    tile_w, tile_h, header_h = 340, 480, 52
    canvas = Image.new("RGB", (tile_w * 4, tile_h + header_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(20)
    panels = [("待识别原图", body_crop)] + [
        (f"#{i + 1} {item['name']}"[:14], crops_dir / f"{item['variant_id']}.jpg")
        for i, item in enumerate(top3[:3])
    ]
    for col, (title, img_path) in enumerate(panels):
        x0 = col * tile_w
        im = Image.open(img_path).convert("RGB")
        im.thumbnail((tile_w - 8, tile_h - 8), Image.Resampling.LANCZOS)
        px = x0 + (tile_w - im.width) // 2
        py = header_h + (tile_h - im.height) // 2
        canvas.paste(im, (px, py))
        color = (140, 210, 255) if col == 0 else (255, 220, 100)
        draw.text((x0 + 12, 14), title, fill=color, font=font)
        if col > 0:
            draw.line([(x0, 0), (x0, tile_h + header_h)], fill=(65, 70, 80), width=2)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest
