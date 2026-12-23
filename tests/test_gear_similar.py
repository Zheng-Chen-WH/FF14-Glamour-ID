"""同模装备与相似版型平替检索、元数据生成离线单元测试。"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tools.gear_recognize import item_meta, pack_item_meta, similar


def _make_dummy_crop(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 96), color).save(path)


def _norm(vec: list[float]) -> np.ndarray:
    arr = np.array(vec, dtype=np.float32)
    return arr / (np.linalg.norm(arr) or 1.0)


def _build_synth_index(root: Path) -> None:
    """构造含 legs（3 组）和 body（1 组）的极小离线合成索引。"""
    legs = root / "legs"
    (legs / "front_crops").mkdir(parents=True)
    legs_groups = [
        {
            "group_key": "e0100_m3ff", "sid": 100, "mask": 0x3FF, "scope": "unisex", "archetype": "长裤",
            "aliases": [
                {"item_id": 1001, "name": "测试喇叭裤", "dye_count": 0, "gender_lock": "none"},
                {"item_id": 1002, "name": "测试喇叭裤（复制品）", "dye_count": 1, "gender_lock": "none"},
                {"item_id": 1003, "name": "测试喇叭裤·改", "dye_count": 2, "gender_lock": "female"},
            ],
            "in_sample_ids": [], "contains_gold": False, "variants": ["e0100_m3ff_U"],
        },
        {
            "group_key": "e0200_m3ff", "sid": 200, "mask": 0x3FF, "scope": "unisex", "archetype": "长裤",
            "aliases": [
                {"item_id": 2001, "name": "平替微喇男裤", "dye_count": 1, "gender_lock": "male"},
            ],
            "in_sample_ids": [], "contains_gold": False, "variants": ["e0200_m3ff_M"],
        },
        {
            "group_key": "e0300_m3ff", "sid": 300, "mask": 0x3FF, "scope": "unisex", "archetype": "短裤",
            "aliases": [
                {"item_id": 3001, "name": "短款热裤", "dye_count": 0, "gender_lock": "female"},
            ],
            "in_sample_ids": [], "contains_gold": False, "variants": ["e0300_m3ff_F"],
        },
    ]
    legs_variants = [
        {"variant_id": "e0100_m3ff_U", "group_key": "e0100_m3ff", "gender": "unisex", "representative_item_id": 1001, "alias_names": ["测试喇叭裤", "测试喇叭裤（复制品）"]},
        {"variant_id": "e0200_m3ff_M", "group_key": "e0200_m3ff", "gender": "male", "representative_item_id": 2001, "alias_names": ["平替微喇男裤"]},
        {"variant_id": "e0300_m3ff_F", "group_key": "e0300_m3ff", "gender": "female", "representative_item_id": 3001, "alias_names": ["短款热裤"]},
    ]
    def _legs_desc(form: str, hem: str, calf: str, summary: str) -> dict:
        return {
            "garment_form": form, "hem_length": hem, "occlusion_state": "clear",
            "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "黑", "secondary_colors": []},
            "regions": {r: {"status": "present" if r == "calf_hem" else "absent", "style": calf if r == "calf_hem" else "", "features": []} for r in similar.REGIONS_LEGS},
            "distinctive": [], "summary": summary, "perceived_gender": "unisex",
        }
    legs_descs = [
        {"variant_id": "e0100_m3ff_U", "description": _legs_desc("长裤", "及踝", "小腿至裤脚为喇叭形", "高腰喇叭长裤")},
        {"variant_id": "e0200_m3ff_M", "description": _legs_desc("长裤", "及踝", "小腿外扩微喇裤脚", "微喇长裤")},
        {"variant_id": "e0300_m3ff_F", "description": _legs_desc("短裤", "大腿中上部", "无小腿裤脚", "超短热裤")},
    ]
    (legs / "groups.json").write_text(json.dumps(legs_groups, ensure_ascii=False), encoding="utf-8")
    (legs / "variants.json").write_text(json.dumps(legs_variants, ensure_ascii=False), encoding="utf-8")
    (legs / "descriptions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in legs_descs), encoding="utf-8")
    dim = 4
    n_reg = len(similar.REGIONS_LEGS)
    db_reg = np.zeros((3, n_reg, dim), dtype=np.float32)
    db_reg[0, 4] = _norm([1, 0, 0, 0])
    db_reg[1, 4] = _norm([0.95, 0.2, 0, 0])
    db_reg[2, 4] = _norm([0, 0, 1, 0])
    db_cross = np.stack([_norm([1, 0, 0, 0]), _norm([0.9, 0.3, 0, 0]), _norm([0, 0, 1, 0])])
    db_gray = np.stack([_norm([1, 0, 0, 0]), _norm([0.92, 0.2, 0, 0]), _norm([0, 1, 0, 0])])
    np.savez(legs / "emb_bge_m3.npz", db_coarse=db_cross, db_plain=db_cross, db_reg=db_reg)
    np.savez(legs / "emb_dinov3.npz", db_gray_full=db_gray, db_gray_core=db_gray)
    for vid, c in (("e0100_m3ff_U", (80, 80, 120)), ("e0200_m3ff_M", (90, 90, 130)), ("e0300_m3ff_F", (140, 80, 80))):
        _make_dummy_crop(legs / "front_crops" / f"{vid}.jpg", c)

    # body 不带 group_key 字段，校验兼容性
    body = root / "body"
    (body / "front_crops").mkdir(parents=True)
    body_groups = [
        {
            "sid": 500, "mask": 0x3FF, "scope": "unisex",
            "aliases": [{"item_id": 5001, "name": "实验外套", "dye_count": 1, "gender_lock": "none"}],
            "in_sample_ids": [], "contains_gold": False, "variants": ["e0500_m3ff_U"],
        }
    ]
    body_variants = [{"variant_id": "e0500_m3ff_U", "group_key": "e0500_m3ff", "gender": "unisex", "representative_item_id": 5001, "alias_names": ["实验外套"]}]
    bdesc = {
        "front_length": "及腰", "back_extension": "无", "hem_boundary_certain": True,
        "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "黑", "secondary_colors": []},
        "regions": {r: {"status": "present" if r == "collar" else "absent", "style": "立领" if r == "collar" else "", "features": []} for r in similar.REGIONS},
        "distinctive": [], "summary": "立领短款外套", "perceived_gender": "unisex",
    }
    (body / "groups.json").write_text(json.dumps(body_groups, ensure_ascii=False), encoding="utf-8")
    (body / "variants.json").write_text(json.dumps(body_variants, ensure_ascii=False), encoding="utf-8")
    (body / "descriptions.jsonl").write_text(json.dumps({"variant_id": "e0500_m3ff_U", "description": bdesc}, ensure_ascii=False), encoding="utf-8")
    b_reg = np.zeros((1, len(similar.REGIONS), dim), dtype=np.float32)
    b_reg[0, 0] = _norm([0, 0, 0, 1])
    b_vec = np.stack([_norm([0, 0, 0, 1])])
    np.savez(body / "emb_bge_m3.npz", db_cross=b_vec, db_reg=b_reg)
    np.savez(body / "emb_dinov3.npz", db_gray_full=b_vec, db_gray_torso=b_vec)
    _make_dummy_crop(body / "front_crops" / "e0500_m3ff_U.jpg", (50, 90, 90))

    # 生成 item_meta.json（通过测试用 SQLite DB，不碰真实 data/）
    db_file = root / "test_market.db"
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE items(id INTEGER PRIMARY KEY, marketable INTEGER)")
    con.execute("CREATE TABLE recipes(id INTEGER PRIMARY KEY, item_id INTEGER)")
    con.executemany("INSERT INTO items VALUES(?, ?)", [(1001, 0), (1002, 1), (1003, 0), (2001, 1), (3001, 0), (5001, 1)])
    con.executemany("INSERT INTO recipes VALUES(?, ?)", [(1, 1002), (2, 2001)])
    con.commit()
    con.close()
    pack_item_meta.build_item_meta(root, version="7.4-v5", db_path=db_file)
    item_meta.clear_cache()


class TestGearSimilar(unittest.TestCase):
    def test_pack_and_load_item_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synth_index(root)
            mk, cr = item_meta.load_item_meta(root)
            self.assertEqual(mk, {1002, 2001, 5001})
            self.assertEqual(cr, {1002, 2001})
            self.assertEqual(item_meta.read_item_meta_version(root), "7.4-v5")
            missing_mk, missing_cr = item_meta.load_item_meta(root / "no_such")
            self.assertEqual((missing_mk, missing_cr), (set(), set()))

    def test_suggest_same_model_similar_and_no_gender_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synth_index(root)
            eng = similar.SimilarEngine(root, encode_fn=lambda _q: _norm([1, 0, 0, 0]))
            hits = eng.suggest_items("喇叭裤", slot="all", limit=10)
            self.assertEqual(hits[0]["item_id"], 1001)
            self.assertEqual(len(hits), 3)
            multi = eng.suggest_items("喇叭 复制", slot="all", limit=10)
            self.assertEqual([h["item_id"] for h in multi], [1002])

            res = eng.find_similar_by_item(slot="legs", item_id=1001, out_dir=root / "out")
            self.assertTrue(res["ok"])
            self.assertEqual(res["same_model_total"], 2)
            # 可交易+可制作优先排在前面
            self.assertEqual(res["same_model"][0]["item_id"], 1002)
            self.assertTrue(res["same_model"][0]["marketable"])
            self.assertTrue(res["same_model"][0]["craftable"])
            # 性别不同（male）的相似平替不被过滤掉
            self.assertEqual(res["similar"][0]["item_id"], 2001)
            self.assertEqual(res["similar"][0]["gender_lock"], "male")
            self.assertTrue(Path(res["comparison_image"]).is_file())

            # 仅可交易 + 仅可染色筛选
            res_f = eng.find_similar_by_item(
                slot="legs", item_id=1001,
                filters={"marketable_only": True, "dyeable_only": True},
            )
            self.assertEqual([x["item_id"] for x in res_f["same_model"]], [1002])
            self.assertEqual([x["item_id"] for x in res_f["similar"]], [2001])

    def test_search_by_description_cross_slot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synth_index(root)
            eng = similar.SimilarEngine(root, encode_fn=lambda _q: _norm([1, 0, 0, 0]))
            res = eng.search_by_description("喇叭裤", slot="all", filters={"marketable_only": True}, limit=5)
            self.assertTrue(res["ok"])
            self.assertEqual(res["results"][0]["item_id"], 1002)
            self.assertEqual(res["results"][0]["slot"], "legs")
            self.assertTrue(all(x["marketable"] for x in res["results"]))

if __name__ == "__main__":
    unittest.main()
