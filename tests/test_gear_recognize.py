"""gear_recognize 单测：提示词清洗、检索、裁剪、EQP 冲突与离线审计（全离线）。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from tools.gear_recognize import (  # noqa: E402
    audit_db,
    cropper,
    feet_prompts,
    feet_retrieval,
    hands_retrieval,
    hands_cropper,
    hands_prompts,
    head_prompts,
    head_retrieval,
    legs_prompts,
    legs_retrieval,
    prompts,
    retrieval,
    vlm_client,
)


class GearRecognizeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.img = Path(self._tmp.name) / "shot.png"
        self.img.write_bytes(b"fake-png")

    def tearDown(self) -> None:
        self._tmp.cleanup()


    def test_prompts_cleaning_and_validation(self) -> None:
        self.assertEqual(prompts.clean_text("墨绿金属链条搭配红色高立领"), "金属链条搭配高立领")
        desc = {
            "front_length": "及腰",
            "back_extension": "无",
            "hem_boundary_certain": True,
            "color_layout": {"pattern_type": "纯色", "metal_accent": "银色", "primary_color": "黑色", "secondary_colors": []},
            "regions": {r: {"status": "present", "style": "红色高立领", "features": ["黑色滚边"]} for r in prompts.REGIONS},
            "distinctive": [{"region": "collar", "text": "金属扣", "structural_count": "两枚"}],
            "summary": "黑色修身短夹克",
            "perceived_gender": "female",
        }
        self.assertIsNone(prompts.check_desc(desc))
        cleaned = prompts.clean_structure(desc)
        self.assertEqual(cleaned["summary"], "修身短夹克")
        self.assertEqual(cleaned["regions"]["collar"]["style"], "高立领")
        parsed = prompts.parse_top3("```json\n{\"top3\":[{\"id\":1,\"reason\":\"领口一致\"},{\"id\":2,\"reason\":\"接近\"},{\"id\":3,\"reason\":\"备选\"}]}\n```")
        self.assertIsNone(prompts.check_top3(parsed, topn=9))

    def test_dye_color_matching_and_smart_rep(self) -> None:
        white_blue = {"primary_color": "白色", "secondary_colors": ["浅蓝色"]}
        blue_white = {"primary_color": "深蓝", "secondary_colors": ["白", "棕"]}
        red_dark = {"primary_color": "深红", "secondary_colors": ["黑"]}
        self.assertTrue(prompts.undyeable_color_compatible(white_blue, blue_white))
        self.assertFalse(prompts.undyeable_color_compatible(white_blue, red_dark))
        self.assertTrue(prompts.undyeable_color_compatible({"primary_color": "无法判断", "secondary_colors": []}, red_dark))

        # Test smart representative picks dyeable version when appears_dyed=True
        fake = retrieval.BodyRetriever.__new__(retrieval.BodyRetriever)
        fake.groups = {"e0889_m3ff": {"aliases": [
            {"item_id": 46514, "name": "王国传奇精准外袍", "dye_count": 0},
            {"item_id": 46591, "name": "改良型王国传奇精准外袍", "dye_count": 2},
        ]}}
        fake.variants = [{"representative_item_id": 46514}]
        fake.cdescs = [{"color_layout": red_dark}]
        fake.group_max_dye = {"e0889_m3ff": 2}
        rep, dyed = fake._pick_representative("e0889_m3ff", 0, {"color_layout": white_blue})
        self.assertTrue(dyed)
        self.assertEqual(rep["name"], "改良型王国传奇精准外袍")
        self.assertEqual(rep["dye_count"], 2)

        # Verify rerank_3x3 appends dye_hints into user payload
        seen: dict = {}
        with mock.patch("tools.gear_recognize.vlm_client._post_chat", side_effect=lambda cfg, payload: seen.update(payload) or {"choices": [{"message": {"content": '{"top3":[{"id":1,"reason":"a"},{"id":2,"reason":"b"},{"id":3,"reason":"c"}]}'}, "finish_reason": "stop"}]}):
            vlm_client.rerank_3x3(self.img, self.img, vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"), dye_hints=["1:可染(2槽)", "3:不可染"])
        self.assertIn("各候选染色属性：1:可染(2槽)，3:不可染", seen["messages"][1]["content"][-1]["text"])

    def test_legs_prompts_and_retriever(self) -> None:
        self.assertEqual(prompts.clean_text("浅蓝色过膝袜配银色金属链"), "过膝袜配金属链")
        desc = {
            "garment_form": "超短裤或三角裤",
            "hem_length": "大腿中上部",
            "inner_legwear": "过膝袜或长筒袜",
            "occlusion_state": "both_occluded",
            "color_layout": {"pattern_type": "纯色", "metal_accent": "金色", "primary_color": "黑色", "secondary_colors": ["白"]},
            "regions": {r: {"status": "present", "style": "黑色紧身短裤", "features": ["白色袜口"]} for r in legs_prompts.REGIONS_LEGS},
            "distinctive": [{"region": "thigh", "text": "金色金属腿环", "structural_count": "1"}],
            "summary": "黑色短裤配白色长袜",
            "perceived_gender": "female",
        }
        self.assertIsNone(legs_prompts.check_desc_legs(desc))
        cleaned = legs_prompts.clean_structure_legs(desc)
        self.assertEqual(cleaned["summary"], "短裤配长袜")
        self.assertEqual(cleaned["regions"]["thigh"]["style"], "紧身短裤")
        self.assertIn("金属腿环", legs_prompts.unified_text_legs(cleaned))
        self.assertIn("紧身短裤", legs_prompts.core_text_legs(cleaned))

        # Test LegsRetriever smart dyeable alias pick and rerank_legs_3x3 with body_crop
        fake = legs_retrieval.LegsRetriever.__new__(legs_retrieval.LegsRetriever)
        fake.groups = {"e0694_m3ff": {"aliases": [
            {"item_id": 34030, "name": "明星打底裤", "dye_count": 0},
            {"item_id": 34099, "name": "改良型明星打底裤", "dye_count": 2},
        ]}}
        fake.variants = [{"representative_item_id": 34030}]
        fake.cdescs = [{"color_layout": {"primary_color": "深红", "secondary_colors": []}}]
        fake.group_max_dye = {"e0694_m3ff": 2}
        rep, dyed = fake._pick_representative("e0694_m3ff", 0, {"color_layout": {"primary_color": "纯白", "secondary_colors": []}})
        self.assertTrue(dyed)
        self.assertEqual(rep["name"], "改良型明星打底裤")

        seen_legs: dict = {}
        with mock.patch("tools.gear_recognize.vlm_client._post_chat", side_effect=lambda cfg, payload: seen_legs.update(payload) or {"choices": [{"message": {"content": '{"top3":[{"id":1,"reason":"a"},{"id":2,"reason":"b"},{"id":3,"reason":"c"}]}'}, "finish_reason": "stop"}]}):
            vlm_client.rerank_legs_3x3(
                self.img, self.img,
                vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"),
                dye_hints=["1:可染(2槽)"], body_crop=self.img, body_summary="front_length=及踝",
            )
        self.assertEqual(len(seen_legs["messages"][1]["content"]), 4)
        self.assertIn("front_length=及踝", seen_legs["messages"][1]["content"][-1]["text"])

    def test_feet_prompts_and_cropper(self) -> None:
        desc = {
            "footwear_form": "低帮鞋或浅口鞋",
            "shaft_height": "低帮(脚踝以下)",
            "heel_sole": "细高跟或坡跟",
            "occlusion_state": "clear",
            "color_layout": {"pattern_type": "双色拼接", "metal_accent": "银色", "primary_color": "黑色", "secondary_colors": ["白"]},
            "regions": {
                **{r: {"status": "present", "style": "黑色鞋面", "features": ["特征"]} for r in feet_prompts.REGIONS_FEET},
                "heel_sole": {"status": "present", "style": "细高跟配红底", "features": ["薄前掌底"]},
            },
            "distinctive": [{"region": "instep_ankle", "text": "脚背裸露配翡翠宝石坠饰", "structural_count": "1"}],
            "summary": "黑色浅口鞋配脚背宝石坠与细高跟",
            "perceived_gender": "female",
        }
        self.assertIsNone(feet_prompts.check_desc_feet(desc))
        cleaned = feet_prompts.clean_structure_feet(desc)
        self.assertEqual(cleaned["summary"], "浅口鞋配脚背宝石坠与细高跟")
        core_txt = feet_prompts.core_text_feet(cleaned)
        self.assertIn("鞋面", core_txt)
        self.assertNotIn("细高跟", core_txt)

        kps = [(0.0, 0.0, 0.0)] * 17
        kps[13], kps[14] = (450.0, 1200.0, 0.9), (600.0, 1200.0, 0.9)
        kps[15], kps[16] = (420.0, 1700.0, 0.95), (640.0, 1700.0, 0.95)
        fbox, fb = cropper.feet_box_from_keypoints(kps, (1000, 2000))
        cbox = cropper.feet_core_box_from_keypoints(kps, (1000, 2000), fbox)
        self.assertFalse(fb)
        self.assertLess(fbox[1], 1200)
        self.assertGreater(fbox[3], 1900)
        self.assertGreater(cbox[1], 1300)
        self.assertLess(cbox[1], 1450)

    def test_feet_retriever_layer1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "feet"
            idx.mkdir()
            (idx / "front_crops").mkdir()
            (idx / "manifest.json").write_text('{"slot":"feet","groups":2,"variants":2}', encoding="utf-8")
            groups = [
                {"sid": 1, "mask": 0, "aliases": [{"item_id": 1001, "name": "不可染红鞋", "dye_count": 0}]},
                {"sid": 2, "mask": 0, "aliases": [{"item_id": 2001, "name": "可染靴", "dye_count": 2}]},
            ]
            variants = [
                {"variant_id": "e0001_m000_U", "group_key": "e0001_m000", "gender": "unisex", "representative_item_id": 1001},
                {"variant_id": "e0002_m000_U", "group_key": "e0002_m000", "gender": "unisex", "representative_item_id": 2001},
            ]
            (idx / "groups.json").write_text(json.dumps(groups, ensure_ascii=False), encoding="utf-8")
            (idx / "variants.json").write_text(json.dumps(variants, ensure_ascii=False), encoding="utf-8")
            base_regs = {r: {"status": "present", "style": "尖头鞋面", "features": ["踝带", "垂饰"]} for r in feet_prompts.REGIONS_FEET}
            d1 = {"footwear_form": "低帮鞋或浅口鞋", "shaft_height": "低帮(脚踝以下)", "heel_sole": "平底或薄底", "occlusion_state": "clear",
                  "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "深红", "secondary_colors": []},
                  "regions": base_regs, "distinctive": [], "summary": "鞋", "perceived_gender": "female"}
            d2 = {**d1, "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "纯黑", "secondary_colors": []}}
            (idx / "descriptions.jsonl").write_text(
                "\n".join(json.dumps({"key": k, "description": d}, ensure_ascii=False) for k, d in (("e0001_m000_U", d1), ("e0002_m000_U", d2))),
                encoding="utf-8",
            )
            vec = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float16)
            reg_vec = np.broadcast_to(vec[:, None, :], (2, len(feet_prompts.REGIONS_FEET), 2)).copy()
            np.savez_compressed(idx / "emb_bge_m3.npz", db_plain=vec, db_reg=reg_vec)
            np.savez_compressed(idx / "emb_dinov3.npz", db_gray_core=vec)

            ret = feet_retrieval.FeetRetriever(idx)
            q_vec = np.array([1.0, 0.0], dtype=np.float32)
            with mock.patch("tools.gear_recognize.feet_retrieval.encode_query_text_cpu", return_value=(q_vec, {i: q_vec for i in range(len(feet_prompts.REGIONS_FEET))})), \
                 mock.patch("tools.gear_recognize.feet_retrieval.encode_query_dinov3_core_cpu", return_value=q_vec):
                cands = ret.retrieve_topn(d2, self.img, idx, topn=2)
            self.assertEqual(len(cands), 2)
            self.assertEqual(cands[0]["group_key"], "e0002_m000")
            self.assertGreater(cands[0]["rrf_score"], cands[1]["rrf_score"])

    def test_head_prompts_and_cropper(self) -> None:
        desc = {
            "headgear_form": "头花发卡或蝴蝶结",
            "mount_position": "单侧或双侧鬓角",
            "coverage_scope": "细小贴身点缀",
            "visibility_state": "clear",
            "color_layout": {"pattern_type": "纯色", "metal_accent": "金色", "primary_color": "红色", "secondary_colors": []},
            "regions": {
                **{r: {"status": "absent", "style": "", "features": []} for r in head_prompts.REGIONS_HEAD},
                "side_ears": {"status": "present", "style": "红色五瓣花簇", "features": ["金色花蕊", "红色垂带"]},
                "crown_top": {"status": "present", "style": "细窄金色发箍", "features": []},
            },
            "distinctive": [{"region": "side_ears", "text": "红色侧边花朵发饰", "structural_count": "1"}],
            "summary": "红色侧边花朵发饰配细发箍",
            "perceived_gender": "female",
        }
        self.assertIsNone(head_prompts.check_desc_head(desc))
        cleaned = head_prompts.clean_structure_head(desc)
        self.assertEqual(cleaned["summary"], "侧边花朵发饰配细发箍")
        self.assertIn("五瓣花簇", head_prompts.unified_text_head(cleaned))
        self.assertIn("发箍", head_prompts.core_text_head(cleaned))
        self.assertNotIn("五瓣花簇", head_prompts.core_text_head(cleaned))

        kps = [(0.0, 0.0, 0.0)] * 17
        kps[0] = (500.0, 260.0, 0.95)
        kps[1], kps[2] = (470.0, 230.0, 0.9), (530.0, 230.0, 0.9)
        kps[3], kps[4] = (430.0, 250.0, 0.8), (570.0, 250.0, 0.8)
        kps[5], kps[6] = (380.0, 440.0, 0.9), (620.0, 440.0, 0.9)
        hbox, fb = cropper.head_box_from_keypoints(kps, (1000, 1400))
        cbox = cropper.head_core_box_from_keypoints(kps, (1000, 1400), hbox)
        self.assertFalse(fb)
        self.assertLess(hbox[1], 230)
        self.assertGreater(hbox[3], 440)
        self.assertGreaterEqual(cbox[0], hbox[0])
        self.assertLessEqual(cbox[2], hbox[2])
        self.assertLess(cbox[3], hbox[3])

    def test_head_retriever_layer1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "head"
            idx.mkdir()
            (idx / "front_crops").mkdir()
            (idx / "manifest.json").write_text('{"slot":"head","groups":2,"variants":2,"rerank_mode":"two_stage_18"}', encoding="utf-8")
            groups = [
                {"sid": 1, "mask": 0, "aliases": [{"item_id": 1001, "name": "不可染红帽", "dye_count": 0}]},
                {"sid": 2, "mask": 0, "aliases": [
                    {"item_id": 2001, "name": "原版帽", "dye_count": 0},
                    {"item_id": 2002, "name": "改良型可染帽", "dye_count": 2},
                ]},
            ]
            variants = [
                {"variant_id": "e0001_m000_U", "group_key": "e0001_m000", "gender": "unisex", "representative_item_id": 1001},
                {"variant_id": "e0002_m000_U", "group_key": "e0002_m000", "gender": "unisex", "representative_item_id": 2001},
            ]
            (idx / "groups.json").write_text(json.dumps(groups, ensure_ascii=False), encoding="utf-8")
            (idx / "variants.json").write_text(json.dumps(variants, ensure_ascii=False), encoding="utf-8")
            base_regs = {r: {"status": "present", "style": "宽檐礼帽", "features": ["帽带", "徽章"]} for r in head_prompts.REGIONS_HEAD}
            d1 = {"headgear_form": "帽子或贝雷军帽", "mount_position": "包覆头顶", "coverage_scope": "全包覆或大帽檐", "visibility_state": "clear",
                  "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "深红", "secondary_colors": []},
                  "regions": base_regs, "distinctive": [], "summary": "礼帽", "perceived_gender": "female"}
            d2 = {**d1, "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "纯白", "secondary_colors": []}}
            (idx / "descriptions.jsonl").write_text(
                "\n".join(json.dumps({"key": k, "description": d}, ensure_ascii=False) for k, d in (("e0001_m000_U", d1), ("e0002_m000_U", d2))),
                encoding="utf-8",
            )
            vec = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float16)
            reg_vec = np.broadcast_to(vec[:, None, :], (2, len(head_prompts.REGIONS_HEAD), 2)).copy()
            np.savez_compressed(idx / "emb_bge_m3.npz", db_plain=vec, db_reg=reg_vec)
            np.savez_compressed(idx / "emb_dinov3.npz", db_gray_core=vec)

            ret = head_retrieval.HeadRetriever(idx)
            q_vec = np.array([1.0, 0.0], dtype=np.float32)
            q_blue = {**d1, "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "宝蓝", "secondary_colors": []}}
            with mock.patch("tools.gear_recognize.head_retrieval.encode_query_text_cpu", return_value=(q_vec, {i: q_vec for i in range(len(head_prompts.REGIONS_HEAD))})), \
                 mock.patch("tools.gear_recognize.head_retrieval.encode_query_dinov3_core_cpu", return_value=q_vec):
                cands = ret.retrieve_topn(q_blue, self.img, idx, topn=2)
            self.assertEqual(len(cands), 2)
            self.assertEqual(cands[0]["group_key"], "e0002_m000")
            self.assertGreater(cands[0]["rrf_score"], cands[1]["rrf_score"])
            self.assertEqual(cands[0]["name"], "改良型可染帽")
            self.assertTrue(cands[0]["appears_dyed"])

        seen_head: dict = {}
        with mock.patch("tools.gear_recognize.vlm_client._post_chat", side_effect=lambda cfg, payload: seen_head.update(payload) or {"choices": [{"message": {"content": '{"top3":[{"id":1,"reason":"a"},{"id":2,"reason":"b"},{"id":3,"reason":"c"}]}'}, "finish_reason": "stop"}]}):
            vlm_client.rerank_head_grid(
                self.img, self.img,
                vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"),
                cols=3, rows=2, topn=6, dye_hints=["1:可染(2槽)", "2:不可染"],
            )
        self.assertIn("各格染色能力：1:可染(2槽)；2:不可染", seen_head["messages"][1]["content"][-1]["text"])

    def test_hands_prompts_and_cropper(self) -> None:
        desc = {
            "handwear_form": "半指或露指手套",
            "coverage_length": "延伸至前臂",
            "finger_coverage": "露指或半指",
            "visibility_state": "clear",
            "color_layout": {"pattern_type": "纯色", "metal_accent": "金色", "primary_color": "黑色", "secondary_colors": []},
            "regions": {
                **{r: {"status": "absent", "style": "", "features": []} for r in hands_prompts.REGIONS_HANDS},
                "back_hand": {"status": "present", "style": "黑色手背护片", "features": ["金色铆钉"]},
                "fingers": {"status": "present", "style": "露指指套", "features": []},
                "forearm_guard": {"status": "present", "style": "前臂蕾丝护筒", "features": ["交叉绑带"]},
            },
            "distinctive": [{"region": "back_hand", "text": "黑色手背护片", "structural_count": "1"}],
            "summary": "黑色露指长护臂",
            "perceived_gender": "female",
        }
        self.assertIsNone(hands_prompts.check_desc_hands(desc))
        cleaned = hands_prompts.clean_structure_hands(desc)
        self.assertEqual(cleaned["summary"], "露指长护臂")
        self.assertIn("前臂蕾丝护筒", hands_prompts.unified_text_hands(cleaned))
        self.assertNotIn("前臂蕾丝护筒", hands_prompts.core_text_hands(cleaned))

        kps = [(0.0, 0.0, 0.0)] * 17
        kps[7], kps[9] = (300.0, 500.0, 0.9), (350.0, 800.0, 0.9)
        kps[8], kps[10] = (650.0, 500.0, 0.3), (600.0, 850.0, 0.3)
        box, fallback = hands_cropper.hands_box_from_keypoints(kps, (1000, 1400))
        self.assertFalse(fallback)
        self.assertLessEqual(box[0], 350)
        self.assertLessEqual(box[1], 800)
        self.assertGreaterEqual(box[2], 350)
        self.assertGreaterEqual(box[3], 800)

        boxes = hands_cropper.hands_boxes_from_locator(
            {"hands": [
                {"side": "image_left", "box": [100, 200, 300, 400], "quality": 0.3},
                {"side": "image_right", "box": [500, 100, 700, 300], "quality": 0.8},
            ]},
            (1000, 2000),
        )
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0]["side"], "image_right")
        self.assertGreaterEqual(boxes[0]["box"][0], 0)
        self.assertLessEqual(boxes[0]["box"][2], 1000)

    def test_hands_retriever_layer1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "hands"
            idx.mkdir()
            (idx / "front_crops").mkdir()
            (idx / "manifest.json").write_text('{"slot":"hands","groups":2,"variants":2,"rerank_mode":"two_stage_18"}', encoding="utf-8")
            groups = [
                {"sid": 1, "mask": 0, "aliases": [{"item_id": 1001, "name": "不可染红手套", "dye_count": 0}]},
                {"sid": 2, "mask": 0, "aliases": [
                    {"item_id": 2001, "name": "原版手套", "dye_count": 0},
                    {"item_id": 2002, "name": "改良型可染手套", "dye_count": 2},
                ]},
            ]
            variants = [
                {"variant_id": "e0001_m000_U", "group_key": "e0001_m000", "gender": "unisex", "representative_item_id": 1001},
                {"variant_id": "e0002_m000_U", "group_key": "e0002_m000", "gender": "unisex", "representative_item_id": 2001},
            ]
            (idx / "groups.json").write_text(json.dumps(groups, ensure_ascii=False), encoding="utf-8")
            (idx / "variants.json").write_text(json.dumps(variants, ensure_ascii=False), encoding="utf-8")
            base_regs = {r: {"status": "present", "style": "露指手套", "features": ["金色铆钉"]} for r in hands_prompts.REGIONS_HANDS}
            d1 = {
                "handwear_form": "半指或露指手套", "coverage_length": "手腕至手背", "finger_coverage": "露指或半指",
                "visibility_state": "clear",
                "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "深红", "secondary_colors": []},
                "regions": base_regs, "distinctive": [], "summary": "露指手套", "perceived_gender": "female",
            }
            d2 = {**d1, "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "纯白", "secondary_colors": []}}
            (idx / "descriptions.jsonl").write_text(
                "\n".join(json.dumps({"key": k, "description": d}, ensure_ascii=False) for k, d in (("e0001_m000_U", d1), ("e0002_m000_U", d2))),
                encoding="utf-8",
            )
            vec = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float16)
            reg_vec = np.broadcast_to(vec[:, None, :], (2, len(hands_prompts.REGIONS_HANDS), 2)).copy()
            np.savez_compressed(idx / "emb_bge_m3.npz", db_plain=vec, db_coarse=vec, db_reg=reg_vec)
            np.savez_compressed(idx / "emb_dinov3.npz", db_gray_full=vec, db_gray_core=vec, db_rgb_full=vec)

            ret = hands_retrieval.HandsRetriever(idx)
            q_vec = np.array([1.0, 0.0], dtype=np.float32)
            q_blue = {**d1, "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "宝蓝", "secondary_colors": []}}
            with mock.patch("tools.gear_recognize.hands_retrieval.encode_query_text_cpu", return_value=(q_vec, {i: q_vec for i in range(len(hands_prompts.REGIONS_HANDS))})), \
                 mock.patch("tools.gear_recognize.hands_retrieval.encode_query_dinov3_triplet",
                            return_value={"gray_full": q_vec, "gray_core": q_vec, "rgb_full": q_vec}):
                cands = ret.retrieve_topn(q_blue, self.img, idx, topn=2)
            self.assertEqual(len(cands), 2)
            self.assertEqual(cands[0]["group_key"], "e0002_m000")
            self.assertEqual(cands[0]["name"], "改良型可染手套")
            self.assertGreater(cands[0]["rrf_score"], cands[1]["rrf_score"])
            self.assertTrue(cands[0]["appears_dyed"])

        seen_hands: dict = {}
        with mock.patch("tools.gear_recognize.vlm_client._post_chat", side_effect=lambda cfg, payload: seen_hands.update(payload) or {"choices": [{"message": {"content": '{"top3":[{"id":1,"reason":"a"},{"id":2,"reason":"b"},{"id":3,"reason":"c"}]}'}, "finish_reason": "stop"}]}):
            vlm_client.rerank_hands_grid(
                self.img, self.img,
                vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"),
                cols=3, rows=2, topn=6, dye_hints=["1:可染(2槽)", "2:不可染"],
            )
        self.assertIn("各格染色能力：1:可染(2槽)；2:不可染", seen_hands["messages"][1]["content"][-1]["text"])

    def test_hands_v2_nails_and_body_prior(self) -> None:
        from tools.gear_recognize import recognize

        desc = {
            "handwear_form": "美甲或甲片",
            "coverage_length": "仅手腕",
            "finger_coverage": "不包裹手指",
            "visibility_state": "clear",
            "color_layout": {"pattern_type": "渐变", "metal_accent": "无", "primary_color": "蓝色", "secondary_colors": ["白"]},
            "regions": {
                **{r: {"status": "absent", "style": "", "features": []} for r in hands_prompts.REGIONS_HANDS},
                "fingers": {"status": "present", "style": "加长尖甲美甲", "features": ["渐变甲片"]},
            },
            "distinctive": [{"region": "fingers", "text": "蓝色渐变加长甲片", "structural_count": "10"}],
            "summary": "蓝色渐变加长甲片",
            "perceived_gender": "female",
        }
        self.assertIsNone(hands_prompts.check_desc_hands(desc))
        self.assertIn("美甲或甲片", hands_prompts.HANDWEAR_FORMS)

        seen_desc: dict = {}
        with mock.patch("tools.gear_recognize.vlm_client._post_chat", side_effect=lambda cfg, payload: seen_desc.update(payload) or {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}):
            vlm_client.describe_hands_v25(
                [self.img, self.img, self.img],
                vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"),
                body_summary="sleeves=长袖蕾丝",
            )
        self.assertEqual(len(seen_desc["messages"][1]["content"]), 4)
        self.assertIn("sleeves=长袖蕾丝", seen_desc["messages"][1]["content"][-1]["text"])

        seen_rr: dict = {}
        with mock.patch("tools.gear_recognize.vlm_client._post_chat", side_effect=lambda cfg, payload: seen_rr.update(payload) or {"choices": [{"message": {"content": '{"top3":[{"id":1,"reason":"a"},{"id":2,"reason":"b"},{"id":3,"reason":"c"}]}'}, "finish_reason": "stop"}]}):
            vlm_client.rerank_hands_grid(
                self.img, self.img,
                vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"),
                body_crop=self.img, body_summary="sleeves=喇叭长袖",
            )
        self.assertEqual(len(seen_rr["messages"][1]["content"]), 4)
        self.assertIn("sleeves=喇叭长袖", seen_rr["messages"][1]["content"][-1]["text"])

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "body"
            (bdir / "front_crops").mkdir(parents=True)
            (bdir / "emb_dinov3.npz").write_bytes(b"stub")
            (bdir / "front_crops" / "e0001_m000_U.jpg").write_bytes(b"jpg")
            bdesc = {
                "variant_id": "e0001_m000_U",
                "description": {
                    "front_length": "及腰",
                    "back_extension": "无",
                    "regions": {
                        "sleeves": {"status": "present", "style": "长袖蕾丝"},
                        "waist": {"status": "present", "style": "收腰"},
                        "hem": {"status": "present", "style": "荷叶边"},
                    },
                },
            }
            (bdir / "descriptions.jsonl").write_text(json.dumps(bdesc, ensure_ascii=False) + "\n", encoding="utf-8")
            fake_body = {"ok": True, "top3": [{"name": "测试上衣", "variant_id": "e0001_m000_U"}]}
            with mock.patch("tools.gear_recognize.recognize.recognize_body", return_value=fake_body):
                prior, crop, summary = recognize._resolve_body_prior(
                    self.img, bdir, Path(tmp), Path(tmp),
                    vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"),
                )
            self.assertIsNotNone(prior)
            self.assertIsNotNone(crop)
            self.assertIn("sleeves=长袖蕾丝", summary)

    def test_eqp_conflict_rules_and_occupancy(self) -> None:
        from tools.gear_recognize import eqp_conflict

        top_occ = {"occupies_extra_slots": ["dwn"], "flags": {}}
        self.assertIsNotNone(eqp_conflict.check_slot_occupied(top_occ, "dwn"))
        self.assertIsNone(eqp_conflict.check_slot_occupied(top_occ, "glv"))
        top_no_hand = {"occupies_extra_slots": [], "flags": {"no_show_hand": True}}
        self.assertIsNotNone(eqp_conflict.check_slot_occupied(top_no_hand, "glv"))

        b2h = eqp_conflict.body_to_hands_effects({"flags": {"hide_long_gloves": True}, "hides": {"glv": ["atr_arm"]}})
        self.assertTrue(b2h["active"])
        self.assertEqual(b2h["region_scale"]["forearm_guard"], 0.0)
        self.assertEqual(b2h["suppress_regions"], set())

        h2b = eqp_conflict.hands_to_body_effects({"hides": {"top": ["atr_ude", "atr_hij"]}})
        self.assertTrue(h2b["active"])
        self.assertFalse(h2b["coarse_reweight"])
        self.assertEqual(h2b["region_scale"], {})

        b2f_no_eqp = eqp_conflict.body_to_feet_effects({"flags": {"hide_thighs": False}, "hides": {}}, {"front_length": "及踝"})
        self.assertFalse(b2f_no_eqp["active"])
        b2f = eqp_conflict.body_to_feet_effects({"flags": {"hide_thighs": True}, "hides": {"dwn": ["atr_mom"]}}, {"front_length": "及踝"})
        self.assertTrue(b2f["active"])
        self.assertEqual(b2f["region_scale"]["shaft_calf"], 0.3)

        bf2l = eqp_conflict.body_feet_to_legs_effects(
            {"hides": {"dwn": ["atr_kod"]}}, {}, {"hides": {"dwn": ["atr_hiz", "atr_sne"]}}, {},
        )
        self.assertTrue(bf2l["active"])
        self.assertEqual(bf2l["region_scale"]["calf_hem"], 0.0)
        self.assertEqual(bf2l["region_scale"]["knee"], 0.0)
        self.assertEqual(bf2l["suppress_regions"], {"calf_hem", "knee"})

        l2f = eqp_conflict.legs_to_feet_effects({"flags": {"hide_half_boot": True}, "hides": {"sho": ["atr_sh_b"]}}, {})
        self.assertTrue(l2f["active"])
        self.assertEqual(l2f["suppress_regions"], set())

    def test_suppress_qdoc_regions_and_hands_text_only_rerank(self) -> None:
        qdoc = {
            "regions": {
                "thigh": {"status": "present", "style": "紧身", "features": ["开衩"]},
                "calf_hem": {"status": "present", "style": "阔腿", "features": ["喇叭口"]},
            },
            "distinctive": [{"region": "calf_hem", "text": "喇叭口"}, {"region": "thigh", "text": "绑带"}],
        }
        same = retrieval.suppress_qdoc_regions(qdoc, set())
        self.assertIs(same, qdoc)
        sup = retrieval.suppress_qdoc_regions(qdoc, {"calf_hem"})
        self.assertEqual(sup["regions"]["calf_hem"]["status"], "occluded")
        self.assertEqual(sup["regions"]["calf_hem"]["style"], "")
        self.assertEqual(len(sup["distinctive"]), 1)
        self.assertEqual(qdoc["regions"]["calf_hem"]["status"], "present")

        seen: dict = {}
        with mock.patch("tools.gear_recognize.vlm_client._post_chat", side_effect=lambda cfg, payload: seen.update(payload) or {"choices": [{"message": {"content": '{"top3":[{"id":1,"reason":"a"},{"id":2,"reason":"b"},{"id":3,"reason":"c"}]}'}, "finish_reason": "stop"}]}):
            vlm_client.rerank_hands_grid(
                self.img, self.img,
                vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"),
                body_crop=None, body_summary="sleeves=长袖", conflict_hint="上衣长袖遮挡前臂",
            )
        self.assertEqual(len(seen["messages"][1]["content"]), 3)
        txt = seen["messages"][1]["content"][-1]["text"]
        self.assertIn("sleeves=长袖", txt)
        self.assertIn("上衣长袖遮挡前臂", txt)

    def test_outfit_two_stage_parallel_dag(self) -> None:
        from tools.gear_recognize import outfit, recognize

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx_root = root / "gear_index"
            for s in ("head", "body", "hands", "legs", "feet"):
                sd = idx_root / s
                (sd / "front_crops").mkdir(parents=True)
                for name in ("groups.json", "variants.json", "descriptions.jsonl", "emb_bge_m3.npz", "emb_dinov3.npz"):
                    (sd / name).write_text("{}", encoding="utf-8")
                (sd / "manifest.json").write_text('{"groups": 1, "variants": 1}', encoding="utf-8")
            (idx_root / "body" / "eqp_meta.json").write_text(
                json.dumps({"e0001_m3ff": {"sid": 1, "occupies_extra_slots": [], "hides": {}, "flags": {"no_show_hand": False, "no_show_leg": True}}}),
                encoding="utf-8",
            )

            order: list[str] = []
            seen_b_crops: dict[str, Path | None] = {}
            from PIL import Image

            ref_body_crop = idx_root / "body" / "front_crops" / "v1.jpg"
            Image.new("RGB", (8, 8), (200, 200, 200)).save(ref_body_crop)
            fake_shot_crop = root / "shot_body_crop.png"
            Image.new("RGB", (8, 8), (120, 120, 120)).save(fake_shot_crop)

            def mk_res(slot, name, gk, vid):
                extra = {"body_crop": str(fake_shot_crop)} if slot == "body" else {}
                return {"ok": True, "slot": slot, "occluded": False, "top3": [{"rank": 1, "name": name, "group_key": gk, "variant_id": vid}], **extra}

            with mock.patch.object(recognize, "recognize_head", side_effect=lambda *a, **k: order.append("head") or mk_res("head", "头饰", "e0009_m3ff", "v9")), \
                 mock.patch.object(recognize, "recognize_body", side_effect=lambda *a, **k: order.append("body") or mk_res("body", "上衣", "e0001_m3ff", "v1")), \
                 mock.patch.object(recognize, "recognize_feet", side_effect=lambda *a, **k: order.append("feet") or mk_res("feet", "长靴", "e0004_m3ff", "v4")), \
                 mock.patch.object(recognize, "recognize_hands", side_effect=lambda *a, **k: (order.append("hands"), seen_b_crops.update({"hands": k["precomputed_body"][1]}), mk_res("hands", "手套", "e0002_m3ff", "v2"))[2]), \
                 mock.patch.object(recognize, "recognize_legs", side_effect=lambda *a, **k: order.append("legs") or mk_res("legs", "长裤", "e0003_m3ff", "v3")):
                out = outfit.recognize_outfit(self.img, idx_root, root, root / "out", vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"))
            self.assertTrue(out["ok"])
            self.assertEqual(set(order[:3]), {"head", "body", "feet"})
            self.assertEqual(order[3:], ["hands"])
            self.assertEqual(seen_b_crops["hands"], ref_body_crop)
            self.assertTrue(out["slots"]["legs"]["occluded"])
            self.assertEqual({c["rule"] for c in out["conflicts"]}, {"BODY_OCCUPIES_LEGS"})
            self.assertTrue(Path(out["comparison_image"]).is_file())

    def test_coverage_penalties_occlusion_gated(self) -> None:
        # HANDS: finger_coverage extreme contradiction + absent back_hand/fingers vs present+present
        h_q_bare = {"finger_coverage": "不包裹手指", "regions": {"fingers": {"status": "absent"}, "back_hand": {"status": "absent"}}}
        h_db_full = [{"finger_coverage": "全指包裹", "regions": {"fingers": {"status": "present"}, "back_hand": {"status": "present"}}}]
        self.assertAlmostEqual(hands_retrieval._coverage_penalty_hands(h_q_bare, h_db_full, [0]), 0.65 * 0.85, places=6)
        h_q_occ = {"finger_coverage": "不包裹手指", "regions": {"fingers": {"status": "occluded"}, "back_hand": {"status": "absent"}}}
        self.assertEqual(hands_retrieval._coverage_penalty_hands(h_q_occ, h_db_full, [0]), 1.0)
        h_q_fc_only = {"finger_coverage": "不包裹手指", "regions": {"fingers": {"status": "present"}, "back_hand": {"status": "present"}}}
        self.assertAlmostEqual(hands_retrieval._coverage_penalty_hands(h_q_fc_only, h_db_full, [0]), 0.65, places=6)

        # FEET: 非对称靴筒惩罚（仅防高筒→低帮真矛盾，不误杀连体袜鞋/被遮长靴）+ 显式 toe_coverage
        f_q_low = {"occlusion_state": "clear", "shaft_height": "低帮(脚踝以下)", "toe_coverage": "全包鞋头", "regions": {"toe_vamp": {"status": "present"}}}
        f_db_knee_open = [{"shaft_height": "及膝或过膝", "toe_coverage": "露脚趾或鱼嘴"}]
        self.assertAlmostEqual(feet_retrieval._coverage_penalty_feet(f_q_low, f_db_knee_open, [0]), 0.70, places=6)
        f_q_tall = {"occlusion_state": "clear", "shaft_height": "及膝或过膝", "toe_coverage": "全包鞋头", "regions": {"toe_vamp": {"status": "present"}}}
        f_db_low_open = [{"shaft_height": "低帮(脚踝以下)", "toe_coverage": "露脚趾或鱼嘴"}]
        self.assertAlmostEqual(feet_retrieval._coverage_penalty_feet(f_q_tall, f_db_low_open, [0]), 0.70 * 0.70, places=6)
        f_db_legacy = [{"shaft_height": "小腿中段"}]
        self.assertEqual(feet_retrieval._coverage_penalty_feet(f_q_low, f_db_legacy, [0]), 1.0)
        f_q_sh_occ = {**f_q_tall, "occlusion_state": "shaft_occluded"}
        self.assertAlmostEqual(feet_retrieval._coverage_penalty_feet(f_q_sh_occ, f_db_low_open, [0]), 0.70, places=6)
        f_q_tv_occ = {**f_q_tall, "regions": {"toe_vamp": {"status": "occluded"}}}
        self.assertAlmostEqual(feet_retrieval._coverage_penalty_feet(f_q_tv_occ, f_db_low_open, [0]), 0.70, places=6)

        # LEGS: strictly clear-only
        l_q = {"occlusion_state": "clear", "hem_length": "及踝", "leg_coverage": "全长包覆"}
        l_db_short = [{"hem_length": "腿根三角", "leg_coverage": "大腿或短款露腿"}]
        self.assertAlmostEqual(legs_retrieval._coverage_penalty_legs(l_q, l_db_short, [0]), 0.75, places=6)
        l_db_lc_only = [{"hem_length": "及膝", "leg_coverage": "大腿或短款露腿"}]
        self.assertAlmostEqual(legs_retrieval._coverage_penalty_legs(l_q, l_db_lc_only, [0]), 0.75, places=6)
        for occ in ("lower_occluded", "both_occluded", "waist_occluded"):
            self.assertEqual(legs_retrieval._coverage_penalty_legs({**l_q, "occlusion_state": occ}, l_db_short, [0]), 1.0)

    def test_optional_coverage_schema_validation(self) -> None:
        base_f = {
            "footwear_form": "短靴或中筒靴", "shaft_height": "及踝短筒", "heel_sole": "平底或薄底",
            "occlusion_state": "clear",
            "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "黑", "secondary_colors": []},
            "regions": {r: {"status": "present", "style": "靴", "features": []} for r in feet_prompts.REGIONS_FEET},
            "distinctive": [], "summary": "短靴", "perceived_gender": "female",
        }
        self.assertIsNone(feet_prompts.check_desc_feet(base_f))
        self.assertIsNone(feet_prompts.check_desc_feet({**base_f, "toe_coverage": "全包鞋头"}))
        self.assertIsNotNone(feet_prompts.check_desc_feet({**base_f, "toe_coverage": "非法值"}))

        base_l = {
            "garment_form": "长裤", "hem_length": "及踝", "inner_legwear": "无(裸腿)",
            "occlusion_state": "clear",
            "color_layout": {"pattern_type": "纯色", "metal_accent": "无", "primary_color": "黑", "secondary_colors": []},
            "regions": {r: {"status": "present", "style": "裤", "features": []} for r in legs_prompts.REGIONS_LEGS},
            "distinctive": [], "summary": "长裤", "perceived_gender": "female",
        }
        self.assertIsNone(legs_prompts.check_desc_legs(base_l))
        self.assertIsNone(legs_prompts.check_desc_legs({**base_l, "leg_coverage": "无法判断"}))
        self.assertIsNotNone(legs_prompts.check_desc_legs({**base_l, "leg_coverage": "非法值"}))

    def test_audit_db_synthetic(self) -> None:
        head_res = audit_db.audit_slot_records("head", [
            {"variant_id": "e0001_m000_U", "group_key": "e0001_m000", "description": {
                "headgear_form": "帽子或贝雷军帽", "mount_position": "包覆头顶", "coverage_scope": "全包覆或大帽檐",
                "regions": {"eyes_face": {"status": "occluded", "style": "", "features": []}},
                "summary": "帽冠前中带单朵花饰",
            }},
        ], {"e0001_m000": "测试帽"})
        self.assertEqual(len(head_res["anomalies"]["eyes_face_occluded"]), 1)
        self.assertNotIn("asym_vague_no_lr", head_res["anomalies"])
        self.assertNotIn("vague_count", head_res["anomalies"])

        legs_res = audit_db.audit_slot_records("legs", [
            {"variant_id": "e0011_m000_U", "group_key": "e0011_m000", "description": {
                "occlusion_state": "clear", "inner_legwear": "不对称单侧袜或腿环",
                "summary": "双侧对称大腿外侧绑带",
                "regions": {"thigh": {"status": "present", "style": "大腿外侧绑带", "features": []}},
            }},
            {"variant_id": "e0012_m000_U", "group_key": "e0012_m000", "description": {
                "occlusion_state": "clear", "summary": "腿侧绑带",
                "regions": {"thigh": {"status": "present", "style": "腿侧绑带", "features": []}},
            }},
        ])
        self.assertEqual(len(legs_res["anomalies"]["generic_side_no_anchor"]), 1)
        self.assertEqual(legs_res["anomalies"]["generic_side_no_anchor"][0]["variant_id"], "e0012_m000_U")

        feet_res = audit_db.audit_slot_records("feet", [
            {"variant_id": "e0002_m000_U", "group_key": "e0002_m000", "description": {
                "occlusion_state": "clear", "footwear_form": "短靴或中筒靴", "shaft_height": "及踝短筒", "heel_sole": "平底或薄底",
                "regions": {"toe_vamp": {"status": "present", "style": "露趾开口", "features": []}},
            }},
        ], {"e0002_m000": "测试尖头鞋"})
        self.assertEqual(len(feet_res["anomalies"]["open_toe_name_conflict"]), 1)
        self.assertEqual(len(feet_res["anomalies"]["missing_toe_coverage"]), 1)

        hands_res = audit_db.audit_slot_records("hands", [
            {"variant_id": "e0003_m000_U", "group_key": "e0003_m000", "description": {
                "visibility_state": "clear", "handwear_form": "手甲或长护臂", "coverage_length": "延伸至前臂",
                "finger_coverage": "不包裹手指", "regions": {"fingers": {"status": "present", "style": "护片指套"}},
            }},
            # 腕环配美甲（手指不包裹但 fingers=present 描述美甲）不应误报
            {"variant_id": "e6114_m3ff_U", "group_key": "e6114_m3ff", "description": {
                "visibility_state": "clear", "handwear_form": "腕环手镯或腕饰", "coverage_length": "仅手腕",
                "finger_coverage": "不包裹手指", "regions": {"fingers": {"status": "present", "style": "明显上美甲", "features": ["无指套包裹"]}},
            }},
        ])
        self.assertEqual(len(hands_res["anomalies"]["finger_coverage_self_contradict"]), 1)
        self.assertEqual(hands_res["anomalies"]["finger_coverage_self_contradict"][0]["variant_id"], "e0003_m000_U")

    def test_all_slot_prompts_enforce_anatomical_orientation(self) -> None:
        all_prompts = (
            prompts.SYSTEM_V25,
            head_prompts.SYSTEM_HEAD_DB,
            head_prompts.SYSTEM_HEAD_QUERY,
            hands_prompts.SYSTEM_HANDS_DB,
            hands_prompts.SYSTEM_HANDS_QUERY,
            legs_prompts.SYSTEM_LEGS_DB,
            legs_prompts.SYSTEM_LEGS_QUERY_V21,
            feet_prompts.SYSTEM_FEET_DB,
            feet_prompts.SYSTEM_FEET_QUERY,
        )
        for text in all_prompts:
            self.assertIn("≥3 个", text)
            self.assertNotIn("佩戴者左侧", text)
            self.assertNotIn("1~6个", text)
        for text in (feet_prompts.SYSTEM_FEET_DB, feet_prompts.SYSTEM_FEET_QUERY):
            self.assertIn("外侧", text)
            self.assertNotIn("双脚对称", text)
            self.assertNotIn("内外双侧", text)

    def test_legs_rerank_grid_cols_rows(self) -> None:
        seen_legs: dict = {}
        with mock.patch("tools.gear_recognize.vlm_client._post_chat", side_effect=lambda cfg, payload: seen_legs.update(payload) or {"choices": [{"message": {"content": '{"top3":[{"id":1,"reason":"a"},{"id":2,"reason":"b"},{"id":3,"reason":"c"}]}'}, "finish_reason": "stop"}]}):
            vlm_client.rerank_legs_3x3(
                self.img, self.img,
                vlm_client.VlmConfig(backend="api", base_url="http://x", model="m", api_key="k"),
                topn=6, cols=3, rows=2, dye_hints=["1:可染(2槽)"],
            )
        self.assertIn("3列×2行", seen_legs["messages"][0]["content"])
        self.assertIn("6 个 LEGS 候选网格", seen_legs["messages"][1]["content"][-1]["text"])

    def test_describe_normalizes_list_enum_fields(self) -> None:
        from tools.gear_recognize import recognize

        raw = {
            "front_length": ["及腰"],
            "back_extension": ["无"],
            "hem_boundary_certain": True,
            "perceived_gender": ["female"],
            "color_layout": {"pattern_type": ["纯色"], "metal_accent": ["金色", "银色"]},
            "regions": {r: {"status": ["present"], "style": "s", "features": []} for r in prompts.REGIONS},
            "distinctive": [],
            "summary": "ok",
        }
        res = recognize._describe_with_retry(
            lambda _fb: {"content": json.dumps(raw, ensure_ascii=False)},
            prompts.check_desc,
        )
        self.assertEqual(res["front_length"], "及腰")
        self.assertEqual(res["color_layout"]["metal_accent"], "金色")
        self.assertEqual(res["regions"]["front"]["status"], "present")


if __name__ == "__main__":
    unittest.main()
