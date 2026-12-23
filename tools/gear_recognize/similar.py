"""同模装备与相似版型平替检索引擎（复用 gear_index 五部位向量与 item_meta.json，零 VLM 成本）。"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.gear_recognize.feet_prompts import REGIONS_FEET, clean_structure_feet, region_text_feet, unified_text_feet  # noqa: E402
from tools.gear_recognize.hands_prompts import REGIONS_HANDS, clean_structure_hands, region_text_hands, unified_text_hands  # noqa: E402
from tools.gear_recognize.head_prompts import REGIONS_HEAD, clean_structure_head, region_text_head, unified_text_head  # noqa: E402
from tools.gear_recognize.item_meta import item_flags, load_item_meta  # noqa: E402
from tools.gear_recognize.legs_prompts import REGIONS_LEGS, clean_structure_legs, region_text_legs, unified_text_legs  # noqa: E402
from tools.gear_recognize.prompts import REGIONS, clean_structure, region_text, unified_text  # noqa: E402
from tools.gear_recognize.retrieval import CharIndex, _BGE_LOCK, _load_bge_cpu, _load_font  # noqa: E402

SLOTS = ("head", "body", "hands", "legs", "feet")
SLOT_NAMES = {"head": "头部", "body": "上衣", "hands": "手部", "legs": "下装", "feet": "鞋靴"}

SLOT_SPECS: dict[str, dict[str, Any]] = {
    "head": {
        "regions": REGIONS_HEAD,
        "region_w": {"crown_top": 1.3, "brim_visor": 1.1, "forehead_temple": 1.2, "eyes_face": 1.3, "side_ears": 1.1, "back_veil": 0.6},
        "clean": clean_structure_head,
        "unified": lambda d, uc: unified_text_head(d, uc),
        "region_text": region_text_head,
        "gray_keys": (("db_gray_core", 1.0),),
        "text_keys": ("db_plain", "db_coarse", "db_cross"),
    },
    "body": {
        "regions": REGIONS,
        "region_w": {"collar": 1.2, "shoulders": 1.2, "front": 1.2, "sleeves": 1.2, "cuffs": 0.8, "waist": 0.6, "hem": 0.6, "back": 0.5},
        "clean": clean_structure,
        "unified": lambda d, _uc: unified_text(d),
        "region_text": region_text,
        "gray_keys": (("db_gray_full", 0.6), ("db_gray_torso", 0.4)),
        "text_keys": ("db_cross", "db_plain", "db_coarse"),
    },
    "hands": {
        "regions": REGIONS_HANDS,
        "region_w": {"cuff_wrist": 1.2, "back_hand": 1.4, "fingers": 1.4, "forearm_guard": 0.4, "knuckles_armor": 1.1, "straps_dangles": 0.7},
        "clean": clean_structure_hands,
        "unified": lambda d, uc: unified_text_hands(d, uc),
        "region_text": region_text_hands,
        "gray_keys": (("db_gray_full", 0.6), ("db_gray_core", 0.4)),
        "text_keys": ("db_coarse", "db_plain", "db_cross"),
    },
    "legs": {
        "regions": REGIONS_LEGS,
        "region_w": {"waist_hip": 0.9, "skirt_or_tasset": 1.3, "thigh": 1.4, "knee": 0.8, "calf_hem": 1.3, "stockings_layer": 1.2, "back": 0.5},
        "clean": clean_structure_legs,
        "unified": lambda d, _uc: unified_text_legs(d),
        "region_text": region_text_legs,
        "gray_keys": (("db_gray_full", 0.6), ("db_gray_core", 0.4)),
        "text_keys": ("db_coarse", "db_plain", "db_cross"),
    },
    "feet": {
        "regions": REGIONS_FEET,
        "region_w": {"toe_vamp": 1.0, "instep_ankle": 1.5, "heel_sole": 0.35, "shaft_calf": 1.3, "cuff_knee": 1.1, "back_heel": 0.3},
        "clean": clean_structure_feet,
        "unified": lambda d, uc: unified_text_feet(d, uc),
        "region_text": region_text_feet,
        "gray_keys": (("db_gray_core", 1.0),),
        "text_keys": ("db_plain", "db_coarse", "db_cross"),
    },
}


def _group_key(g: dict[str, Any]) -> str:
    return f"e{int(g['sid']):04d}_m{int(g['mask']):03x}"


def _norm_filters(filters: dict[str, Any] | None) -> dict[str, bool]:
    raw = filters or {}
    return {
        "marketable_only": bool(raw.get("marketable_only")),
        "craftable_only": bool(raw.get("craftable_only")),
        "dyeable_only": bool(raw.get("dyeable_only")),
    }


def _alias_matches(item_id: int, dye_count: int, flt: dict[str, bool], mk: set[int], cr: set[int]) -> bool:
    if flt["marketable_only"] and int(item_id) not in mk:
        return False
    if flt["craftable_only"] and int(item_id) not in cr:
        return False
    if flt["dyeable_only"] and int(dye_count or 0) <= 0:
        return False
    return True


def _pick_alias(aliases: list[dict[str, Any]], pref_id: int, flt: dict[str, bool], mk: set[int], cr: set[int]) -> dict[str, Any] | None:
    pool = [a for a in aliases if _alias_matches(int(a["item_id"]), int(a.get("dye_count") or 0), flt, mk, cr)]
    if not pool:
        return None
    return max(
        pool,
        key=lambda a: (
            int(int(a["item_id"]) in mk),
            int(int(a["item_id"]) in cr),
            int(a.get("dye_count") or 0),
            int(int(a["item_id"]) == int(pref_id)),
            -int(a["item_id"]),
        ),
    )


def _macro_compat(slot: str, qd: dict[str, Any], cd: dict[str, Any]) -> float:
    """按槽位计算温和的宏观版型相容因子（不做性别/职业惩罚）。"""
    if slot == "legs":
        mult = 1.0
        qf, cf = str(qd.get("garment_form") or ""), str(cd.get("garment_form") or "")
        if qf and cf and qf != cf:
            mult *= 0.80
        qh, ch = str(qd.get("hem_length") or ""), str(cd.get("hem_length") or "")
        short_set = {"腿根三角", "大腿中上部"}
        if (qh == "及踝" and ch in short_set) or (ch == "及踝" and qh in short_set):
            mult *= 0.75
        return mult
    if slot == "body":
        ql, cl = str(qd.get("front_length") or ""), str(cd.get("front_length") or "")
        if (ql in ("及腰", "短款及肋") and cl in ("及膝", "及踝或过膝")) or (cl in ("及腰", "短款及肋") and ql in ("及膝", "及踝或过膝")):
            return 0.75
    if slot == "feet":
        qs, cs = str(qd.get("shaft_height") or ""), str(cd.get("shaft_height") or "")
        if {qs, cs} == {"低帮(脚踝以下)", "及膝或过膝"}:
            return 0.75
    if slot == "hands":
        qf, cf = str(qd.get("finger_coverage") or ""), str(cd.get("finger_coverage") or "")
        if {qf, cf} == {"不包裹手指", "全指包裹"}:
            return 0.80
    return 1.0


def _desc_summary(desc: dict[str, Any]) -> str:
    txt = str(desc.get("summary") or "").strip()
    if txt:
        return txt
    parts: list[str] = []
    for k in ("garment_form", "footwear_form", "headgear_form", "handwear_form", "front_length", "hem_length", "shaft_height"):
        val = str(desc.get(k) or "").strip()
        if val:
            parts.append(val)
    return " · ".join(parts)


def _query_terms(query: str) -> list[str]:
    raw = str(query or "").strip().lower()
    if not raw:
        return []
    tokens = [t for t in re.split(r"[\s,，、；;/|]+", raw) if t]
    out: list[str] = []
    for t in tokens:
        if t not in out:
            out.append(t)
    if len(tokens) == 1 and len(raw) >= 4:
        for i in range(0, len(raw) - 1, 2):
            sub = raw[i : i + 2]
            if sub not in out:
                out.append(sub)
    return out


class SlotSimilarData:
    """单个部位的只读向量与元数据索引，可复用常驻 Retriever 或按需从磁盘加载。"""

    def __init__(self, slot: str, index_dir: Path, retriever: Any | None = None) -> None:
        self.slot = slot
        self.index_dir = index_dir
        self.spec = SLOT_SPECS[slot]
        if retriever is not None:
            self.variants = list(retriever.variants)
            self.groups = dict(retriever.groups)
            self.cdescs = list(retriever.cdescs)
            self.db_cross = retriever.db_cross.astype(np.float32, copy=False)
            self.db_reg = retriever.db_reg.astype(np.float32, copy=False)
            self.ti_full = retriever.ti_full
            self.use_coarse = bool(getattr(retriever, "use_coarse", True))
            self.gray_mats = [
                (getattr(retriever, k).astype(np.float32, copy=False), w)
                for k, w in self.spec["gray_keys"]
                if hasattr(retriever, k)
            ]
        else:
            self._load_from_disk()
        self.unified_texts = [self.spec["unified"](d, self.use_coarse) for d in self.cdescs]
        self.by_group: dict[str, list[int]] = defaultdict(list)
        for idx, v in enumerate(self.variants):
            self.by_group[str(v["group_key"])].append(idx)
        self.present_mask = self._build_present_mask()
        self.item_to_group: dict[int, tuple[str, dict[str, Any]]] = {}
        for gk, grp in self.groups.items():
            for alias in grp.get("aliases") or []:
                self.item_to_group[int(alias["item_id"])] = (gk, alias)

    def _load_from_disk(self) -> None:
        manifest_path = self.index_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        self.use_coarse = bool(manifest.get("use_coarse_tags", self.slot in ("hands", "legs")))
        self.variants = json.loads((self.index_dir / "variants.json").read_text(encoding="utf-8"))
        self.groups = {_group_key(g): g for g in json.loads((self.index_dir / "groups.json").read_text(encoding="utf-8"))}
        clean_fn = self.spec["clean"]
        desc_map: dict[str, dict[str, Any]] = {}
        with (self.index_dir / "descriptions.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    desc_map[rec.get("key") or rec["variant_id"]] = clean_fn(rec["description"])
        self.cdescs = [desc_map[v["variant_id"]] for v in self.variants]
        bge = np.load(self.index_dir / "emb_bge_m3.npz")
        vis = np.load(self.index_dir / "emb_dinov3.npz")
        t_key = next((k for k in self.spec["text_keys"] if k in bge), bge.files[0])
        self.db_cross = bge[t_key].astype(np.float32)
        self.db_reg = bge["db_reg"].astype(np.float32)
        self.gray_mats = [(vis[k].astype(np.float32), w) for k, w in self.spec["gray_keys"] if k in vis]
        texts = [self.spec["unified"](d, self.use_coarse) for d in self.cdescs]
        self.ti_full = CharIndex(texts)

    def _build_present_mask(self) -> np.ndarray:
        regs = self.spec["regions"]
        rtxt_fn = self.spec["region_text"]
        mat = np.zeros((len(self.variants), len(regs)), dtype=np.float32)
        for j, d in enumerate(self.cdescs):
            rmap = d.get("regions") or {}
            for ri, reg in enumerate(regs):
                if (rmap.get(reg) or {}).get("status") == "present" and bool(rtxt_fn(d, reg)):
                    mat[j, ri] = 1.0
        return mat

    def gray_scores(self, q_idx: int) -> np.ndarray:
        if not self.gray_mats:
            return np.zeros(len(self.variants), dtype=np.float32)
        acc = np.zeros(len(self.variants), dtype=np.float32)
        wsum = 0.0
        for mat, w in self.gray_mats:
            acc += float(w) * (mat @ mat[q_idx])
            wsum += float(w)
        return acc / (wsum or 1.0)

    def region_scores(self, q_idx: int) -> np.ndarray:
        regs = self.spec["regions"]
        rw = self.spec["region_w"]
        nd = len(self.variants)
        num = np.zeros(nd, dtype=np.float32)
        den = np.zeros(nd, dtype=np.float32)
        for ri, reg in enumerate(regs):
            if self.present_mask[q_idx, ri] <= 0.0:
                continue
            w = float(rw.get(reg, 1.0))
            cos = (self.db_reg[:, ri] @ self.db_reg[q_idx, ri]) * self.present_mask[:, ri]
            num += w * cos
            den += w * self.present_mask[:, ri]
        return np.divide(num, den, out=np.zeros(nd, dtype=np.float32), where=den > 0)


def _encode_query_sentence(query: str) -> np.ndarray:
    import torch

    tok, model = _load_bge_cpu()
    enc = tok([str(query).strip()], padding=True, truncation=True, max_length=256, return_tensors="pt")
    with _BGE_LOCK, torch.inference_mode():
        cls = model(**enc).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls.float(), dim=-1).numpy()[0].astype(np.float32)


def _tag_line(item: dict[str, Any]) -> str:
    mk = "可交易" if item.get("marketable") else "不可交易"
    cr = "可制作" if item.get("craftable") else "不可制作"
    dy = f"可染{item.get('dye_count', 1)}" if item.get("dyeable") else "不可染"
    return f"{mk} · {cr} · {dy}"


def make_similar_comparison_image(
    panels: list[tuple[str, dict[str, Any], Path]],
    dest: Path,
) -> Path | None:
    """生成「原款 + Top-4 平替」或「Top-4 描述匹配」横排对比 PNG。"""
    if not panels:
        return None
    tile_w, tile_h, header_h, footer_h = 300, 420, 48, 38
    canvas = Image.new("RGB", (tile_w * len(panels), tile_h + header_h + footer_h), (24, 22, 19))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(18)
    f_tag = _load_font(14)
    for col, (title, item, img_path) in enumerate(panels):
        x0 = col * tile_w
        if img_path.is_file():
            with Image.open(img_path) as raw:
                im = ImageOps.contain(raw.convert("RGB"), (tile_w - 10, tile_h - 10), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + (tile_w - im.width) // 2, header_h + (tile_h - im.height) // 2))
        t_color = (116, 220, 255) if title.startswith("原款") else (240, 215, 151)
        draw.text((x0 + 10, 14), title[:15], fill=t_color, font=f_title)
        draw.text((x0 + 10, header_h + tile_h + 10), _tag_line(item), fill=(195, 185, 165), font=f_tag)
        if col > 0:
            draw.line([(x0, 0), (x0, tile_h + header_h + footer_h)], fill=(78, 65, 46), width=2)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest


class SimilarEngine:
    """双层检索主引擎：Layer 1 真·同模别名 + Layer 2 跨模型相似平替 + 自由描述检索。"""

    def __init__(
        self,
        index_root: Path,
        retrievers: dict[str, Any] | None = None,
        encode_fn: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self.index_root = Path(index_root)
        self._retrievers = retrievers or {}
        self._encode_fn = encode_fn or _encode_query_sentence
        self._slots: dict[str, SlotSimilarData] = {}
        self.marketable, self.craftable = load_item_meta(self.index_root)

    def _slot_data(self, slot: str) -> SlotSimilarData | None:
        if slot not in SLOTS:
            return None
        if slot in self._slots:
            return self._slots[slot]
        sdir = self.index_root / slot
        if not (sdir / "groups.json").is_file() or not (sdir / "emb_bge_m3.npz").is_file():
            return None
        data = SlotSimilarData(slot, sdir, retriever=self._retrievers.get(slot))
        self._slots[slot] = data
        return data

    def _iter_slots(self, slot: str = "all") -> list[SlotSimilarData]:
        s = str(slot or "all").strip().lower()
        targets = SLOTS if s in ("", "all") else (s,)
        return [d for name in targets if (d := self._slot_data(name)) is not None]

    def _build_entry(self, sd: SlotSimilarData, gk: str, vid: str, alias: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        iid = int(alias["item_id"])
        dc = int(alias.get("dye_count") or 0)
        flags = item_flags(iid, dc, self.marketable, self.craftable)
        grp_aliases = sd.groups[gk].get("aliases") or []
        entry: dict[str, Any] = {
            "item_id": iid,
            "name": str(alias.get("name") or ""),
            "slot": sd.slot,
            "slot_label": SLOT_NAMES[sd.slot],
            "group_key": gk,
            "variant_id": vid,
            "gender_lock": str(alias.get("gender_lock") or "none"),
            "same_model_count": max(0, len(grp_aliases) - 1),
            **flags,
        }
        if extra:
            entry.update(extra)
        return entry

    def suggest_items(self, query: str, slot: str = "all", limit: int = 20) -> list[dict[str, Any]]:
        """按装备名进行 1 字及空格多字段 AND 联想补全（精确>前缀>子串>多词包含）。"""
        q = str(query or "").strip().lower()
        if not q:
            return []
        tokens = [t for t in q.split() if t]
        exact, prefix, contains, multi = [], [], [], []
        seen: set[int] = set()
        for sd in self._iter_slots(slot):
            for gk, grp in sd.groups.items():
                vids = sd.by_group.get(gk) or []
                vid = sd.variants[vids[0]]["variant_id"] if vids else ""
                for alias in grp.get("aliases") or []:
                    iid = int(alias["item_id"])
                    if iid in seen:
                        continue
                    nl = str(alias.get("name") or "").lower()
                    if nl == q:
                        bucket = exact
                    elif nl.startswith(q):
                        bucket = prefix
                    elif q in nl:
                        bucket = contains
                    elif len(tokens) > 1 and all(t in nl for t in tokens):
                        bucket = multi
                    else:
                        continue
                    seen.add(iid)
                    bucket.append(self._build_entry(sd, gk, vid, alias))
        return (exact + prefix + contains + multi)[: max(1, int(limit))]

    def _resolve_target(
        self, slot: str, item_id: int, name: str, group_key: str, variant_id: str,
    ) -> tuple[SlotSimilarData, str, int, dict[str, Any]] | None:
        if slot in SLOTS and group_key:
            sd = self._slot_data(slot)
            if sd and group_key in sd.groups and sd.by_group.get(group_key):
                idxs = sd.by_group[group_key]
                qi = next((i for i in idxs if sd.variants[i]["variant_id"] == variant_id), idxs[0])
                aliases = sd.groups[group_key].get("aliases") or []
                alias = next((a for a in aliases if int(a["item_id"]) == int(item_id)), aliases[0])
                return sd, group_key, qi, alias
        if item_id > 0:
            for sd in self._iter_slots(slot):
                hit = sd.item_to_group.get(int(item_id))
                if hit:
                    gk, alias = hit
                    idxs = sd.by_group.get(gk) or []
                    if idxs:
                        return sd, gk, idxs[0], alias
        if name.strip():
            hits = self.suggest_items(name.strip(), slot=slot, limit=1)
            if hits:
                h = hits[0]
                sd = self._slot_data(h["slot"])
                if sd:
                    idxs = sd.by_group.get(h["group_key"]) or []
                    alias = next((a for a in sd.groups[h["group_key"]]["aliases"] if int(a["item_id"]) == h["item_id"]), None)
                    if idxs and alias:
                        return sd, h["group_key"], idxs[0], alias
        return None

    def find_similar_by_item(
        self,
        slot: str = "",
        item_id: int = 0,
        name: str = "",
        group_key: str = "",
        variant_id: str = "",
        filters: dict[str, Any] | None = None,
        limit: int = 12,
        out_dir: Path | None = None,
    ) -> dict[str, Any]:
        """查询目标装备的真·同模别名与跨模型相似版型平替。"""
        t0 = time.time()
        flt = _norm_filters(filters)
        resolved = self._resolve_target(slot, int(item_id or 0), name, group_key, variant_id)
        if resolved is None:
            return {"ok": False, "mode": "item", "not_found": True, "error": f"索引库中未找到装备：{name or item_id or group_key}"}
        sd, t_gk, q_idx, t_alias = resolved
        t_vid = sd.variants[q_idx]["variant_id"]
        target = self._build_entry(sd, t_gk, t_vid, t_alias, {"summary": _desc_summary(sd.cdescs[q_idx])})

        same_all = []
        for a in sd.groups[t_gk].get("aliases") or []:
            if int(a["item_id"]) == int(t_alias["item_id"]):
                continue
            same_all.append(self._build_entry(sd, t_gk, t_vid, a))
        same_filtered = [x for x in same_all if _alias_matches(x["item_id"], x["dye_count"], flt, self.marketable, self.craftable)]
        same_filtered.sort(key=lambda x: (-int(x["marketable"]), -int(x["craftable"]), -int(x["dye_count"]), int(x["item_id"])))

        s_reg = sd.region_scores(q_idx)
        s_vis = sd.gray_scores(q_idx)
        s_lex = sd.ti_full.score_all(sd.unified_texts[q_idx])
        nd = len(sd.variants)
        rrf = np.zeros(nd, dtype=np.float32)
        for weight, vec in ((1.2, s_reg), (0.9, s_vis), (0.5, s_lex)):
            for rk, j in enumerate(np.argsort(-vec, kind="stable"), 1):
                rrf[j] += weight / (15.0 + rk)

        best_by_group: dict[str, tuple[float, int]] = {}
        for j in range(nd):
            gk = str(sd.variants[j]["group_key"])
            if gk == t_gk:
                continue
            sc = float(rrf[j]) * _macro_compat(sd.slot, sd.cdescs[q_idx], sd.cdescs[j])
            prev = best_by_group.get(gk)
            if prev is None or sc > prev[0]:
                best_by_group[gk] = (sc, j)

        similar: list[dict[str, Any]] = []
        for gk, (sc, j) in sorted(best_by_group.items(), key=lambda kv: -kv[1][0]):
            rep_id = int(sd.variants[j].get("representative_item_id") or 0)
            chosen = _pick_alias(sd.groups[gk].get("aliases") or [], rep_id, flt, self.marketable, self.craftable)
            if chosen is None:
                continue
            raw_sim = 0.50 * float(s_reg[j]) + 0.40 * float(s_vis[j]) + 0.10 * float(s_lex[j])
            sim_pct = int(max(0, min(99, round(raw_sim * 100))))
            similar.append(self._build_entry(
                sd, gk, sd.variants[j]["variant_id"], chosen,
                {"similarity_pct": sim_pct, "rrf_score": round(sc, 6), "summary": _desc_summary(sd.cdescs[j])},
            ))
            if len(similar) >= max(1, int(limit)):
                break

        cmp_path = ""
        if out_dir is not None and similar:
            crops = sd.index_dir / "front_crops"
            panels = [(f"原款 {target['name']}", target, crops / f"{t_vid}.jpg")]
            for idx_p, item in enumerate(similar[:4], 1):
                panels.append((f"#{idx_p} {item['name']}", item, crops / f"{item['variant_id']}.jpg"))
            saved = make_similar_comparison_image(panels, Path(out_dir) / f"gear_similar_{int(time.time() * 1000)}.png")
            cmp_path = str(saved) if saved else ""

        return {
            "ok": True,
            "mode": "item",
            "slot": sd.slot,
            "filters": flt,
            "target": target,
            "same_model_total": len(same_all),
            "same_model": same_filtered,
            "similar": similar,
            "comparison_image": cmp_path,
            "elapsed_sec": round(time.time() - t0, 3),
        }

    def search_by_description(
        self,
        query: str,
        slot: str = "all",
        filters: dict[str, Any] | None = None,
        limit: int = 12,
        out_dir: Path | None = None,
    ) -> dict[str, Any]:
        """按自由中文特征描述跨槽位检索匹配装备（分区最大语义 + 全文 + 词法）。"""
        t0 = time.time()
        q = str(query or "").strip()
        if not q:
            return {"ok": False, "mode": "desc", "error": "查询描述不能为空"}
        flt = _norm_filters(filters)
        q_vec = self._encode_fn(q)
        terms = _query_terms(q)
        ranked: list[tuple[float, SlotSimilarData, str, int, dict[str, Any]]] = []
        for sd in self._iter_slots(slot):
            s_max_reg = np.max(np.einsum("nrk,k->nr", sd.db_reg, q_vec), axis=1)
            s_full = sd.db_cross @ q_vec
            s_lex = sd.ti_full.score_all(q)
            best_by_g: dict[str, tuple[float, int]] = {}
            for j, v in enumerate(sd.variants):
                gk = str(v["group_key"])
                hay = sd.unified_texts[j].lower()
                bonus = 0.08 * sum(1 for t in terms if t in hay)
                if any(t in n.lower() for n in (v.get("alias_names") or []) for t in terms if len(t) >= 2):
                    bonus += 0.10
                sc = 0.45 * float(s_max_reg[j]) + 0.25 * float(s_full[j]) + 0.30 * float(s_lex[j]) + bonus
                prev = best_by_g.get(gk)
                if prev is None or sc > prev[0]:
                    best_by_g[gk] = (sc, j)
            for gk, (sc, j) in best_by_g.items():
                rep_id = int(sd.variants[j].get("representative_item_id") or 0)
                chosen = _pick_alias(sd.groups[gk].get("aliases") or [], rep_id, flt, self.marketable, self.craftable)
                if chosen is not None:
                    ranked.append((sc, sd, gk, j, chosen))

        ranked.sort(key=lambda r: -r[0])
        results: list[dict[str, Any]] = []
        for sc, sd, gk, j, chosen in ranked[: max(1, int(limit))]:
            pct = int(max(0, min(99, round(sc * 100))))
            results.append(self._build_entry(
                sd, gk, sd.variants[j]["variant_id"], chosen,
                {"similarity_pct": pct, "score": round(sc, 4), "summary": _desc_summary(sd.cdescs[j])},
            ))

        cmp_path = ""
        if out_dir is not None and results:
            panels = []
            for idx_p, item in enumerate(results[:4], 1):
                cpath = self.index_root / item["slot"] / "front_crops" / f"{item['variant_id']}.jpg"
                panels.append((f"#{idx_p} {item['name']}", item, cpath))
            saved = make_similar_comparison_image(panels, Path(out_dir) / f"gear_desc_{int(time.time() * 1000)}.png")
            cmp_path = str(saved) if saved else ""

        return {
            "ok": True,
            "mode": "desc",
            "query": q,
            "slot": slot or "all",
            "filters": flt,
            "results": results,
            "comparison_image": cmp_path,
            "elapsed_sec": round(time.time() - t0, 3),
        }

    def find_similar_auto(
        self,
        query: str = "",
        item_id: int = 0,
        slot: str = "all",
        group_key: str = "",
        variant_id: str = "",
        filters: dict[str, Any] | None = None,
        limit: int = 12,
        out_dir: Path | None = None,
    ) -> dict[str, Any]:
        """自动判断走装备名同模平替还是自由描述特征检索。"""
        if item_id > 0 or group_key:
            return self.find_similar_by_item(slot=slot, item_id=item_id, name=query, group_key=group_key, variant_id=variant_id, filters=filters, limit=limit, out_dir=out_dir)
        q = str(query or "").strip()
        if q:
            hits = self.suggest_items(q, slot=slot, limit=3)
            if hits and (hits[0]["name"].lower() == q.lower() or (len(q) >= 2 and len(hits) == 1 and hits[0]["name"].lower().startswith(q.lower()))):
                return self.find_similar_by_item(slot=hits[0]["slot"], item_id=hits[0]["item_id"], filters=filters, limit=limit, out_dir=out_dir)
        return self.search_by_description(q, slot=slot, filters=filters, limit=limit, out_dir=out_dir)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FF14 同模装备与相似版型平替检索 CLI")
    ap.add_argument("--mode", default="auto", choices=("auto", "item", "desc", "suggest"))
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--slot", default="all")
    ap.add_argument("--item-id", type=int, default=0)
    ap.add_argument("--name", default="")
    ap.add_argument("--group-key", default="")
    ap.add_argument("--variant-id", default="")
    ap.add_argument("--query", default="")
    ap.add_argument("--marketable-only", action="store_true")
    ap.add_argument("--craftable-only", action="store_true")
    ap.add_argument("--dyeable-only", action="store_true")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--out-dir", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.models_dir:
        bge_dir = Path(args.models_dir) / "BAAI--bge-m3"
        if bge_dir.is_dir():
            os.environ["GEAR_RECOGNIZE_BGE_DIR"] = str(bge_dir)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        engine = SimilarEngine(Path(args.index_dir))
        flt = {
            "marketable_only": args.marketable_only,
            "craftable_only": args.craftable_only,
            "dyeable_only": args.dyeable_only,
        }
        out_dir = Path(args.out_dir) if args.out_dir.strip() else None
        q = args.query or args.name
        if args.mode == "suggest":
            res = {"ok": True, "mode": "suggest", "items": engine.suggest_items(q, slot=args.slot, limit=args.limit)}
        elif args.mode == "item":
            res = engine.find_similar_by_item(slot=args.slot, item_id=args.item_id, name=args.name or q, group_key=args.group_key, variant_id=args.variant_id, filters=flt, limit=args.limit, out_dir=out_dir)
        elif args.mode == "desc":
            res = engine.search_by_description(q, slot=args.slot, filters=flt, limit=args.limit, out_dir=out_dir)
        else:
            res = engine.find_similar_auto(query=q, item_id=args.item_id, slot=args.slot, group_key=args.group_key, variant_id=args.variant_id, filters=flt, limit=args.limit, out_dir=out_dir)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
