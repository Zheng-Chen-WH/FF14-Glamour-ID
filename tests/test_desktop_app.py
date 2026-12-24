"""desktop_app 与 retrieval 离线 BGE 加载回归测试。"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import tempfile
import threading
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from desktop_app import bootstrap as dboot
from desktop_app import config as dcfg
from desktop_app import publish_modelscope as pms
from desktop_app import updater as dupd
from desktop_app import updater_bin as dupd_bin
from desktop_app import version as dver
from desktop_app.version import DEFAULT_API_BASE_URL, DEFAULT_MODEL, DEFAULT_UPDATE_URL
from tools.gear_recognize import retrieval


class TestDesktopConfig(unittest.TestCase):
    def test_defaults_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"FF14_GLAMOUR_CONFIG_DIR": tmp}, clear=False):
                cfg = dcfg.load_config()
                self.assertEqual(cfg["api_base_url"], DEFAULT_API_BASE_URL)
                self.assertEqual(cfg["model"], DEFAULT_MODEL)
                self.assertEqual(cfg["update_url"], DEFAULT_UPDATE_URL)
                self.assertIn("Dendrobiumnobile/ff14-glamour-id-releases", cfg["update_url"])
                self.assertEqual(cfg["api_key"], "")
                self.assertFalse(dcfg.is_configured(cfg))

                cfg["api_key"] = "test-key-placeholder"
                cfg["update_url"] = "https://example.com/version.json"
                saved = dcfg.save_config(cfg)
                self.assertTrue(saved.is_file())
                loaded = dcfg.load_config()
                self.assertTrue(dcfg.is_configured(loaded))
                self.assertEqual(loaded["api_key"], "test-key-placeholder")
                self.assertEqual(loaded["update_url"], "https://example.com/version.json")

                cfg["update_url"] = "OFF"
                dcfg.save_config(cfg)
                self.assertEqual(dcfg.load_config()["update_url"], "off")

                cfg["update_url"] = ""
                dcfg.save_config(cfg)
                self.assertEqual(dcfg.load_config()["update_url"], DEFAULT_UPDATE_URL)

    def test_corrupted_config_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text("{bad json", encoding="utf-8")
            with mock.patch.dict(os.environ, {"FF14_GLAMOUR_CONFIG_DIR": tmp}, clear=False):
                cfg = dcfg.load_config()
                self.assertEqual(cfg["api_base_url"], DEFAULT_API_BASE_URL)
                self.assertEqual(cfg["model"], DEFAULT_MODEL)


class TestUpdater(unittest.TestCase):
    def test_version_compare(self) -> None:
        self.assertTrue(dupd.is_newer("1.0.1", "1.0.0"))
        self.assertTrue(dupd.is_newer("1.10.0", "1.2.9"))
        self.assertTrue(dupd.is_newer("7.4-v4", "7.4-v3"))
        self.assertFalse(dupd.is_newer("7.4-v3", "7.4-v3"))
        self.assertFalse(dupd.is_newer("1.0.0", "1.0.2"))

    def test_download_and_sha256_verify(self) -> None:
        payload = b"ff14-test-update-payload-123456"
        good_sha = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            srv_dir = Path(tmp) / "srv"
            srv_dir.mkdir()
            (srv_dir / "pkg.bin").write_bytes(payload)

            class QuietHandler(http.server.SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, directory=str(srv_dir), **kwargs)

                def log_message(self, format, *args):  # noqa: A002
                    pass

            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                url = f"http://127.0.0.1:{port}/pkg.bin"
                ok_dest = Path(tmp) / "ok.bin"
                dupd.download_and_verify(url, ok_dest, good_sha)
                self.assertEqual(ok_dest.read_bytes(), payload)

                bad_dest = Path(tmp) / "bad.bin"
                with self.assertRaises(ValueError):
                    dupd.download_and_verify(url, bad_dest, "0" * 64)
                self.assertFalse(bad_dest.exists())
                self.assertFalse(bad_dest.with_suffix(".bin.part").exists())
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_download_parallel_range_206_and_sha256(self) -> None:
        payload = bytes((i * 37) % 256 for i in range(4096))
        good_sha = hashlib.sha256(payload).hexdigest()

        class RangeHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    s_str, e_str = rng[6:].split("-", 1)
                    s = int(s_str)
                    e = int(e_str) if e_str else len(payload) - 1
                    chunk = payload[s : e + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):  # noqa: A002
                pass

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                url = f"http://127.0.0.1:{port}/chunked.bin"
                ok_dest = Path(tmp) / "ok.bin"
                bad_dest = Path(tmp) / "bad.bin"
                seen: list[tuple[int, int]] = []
                with mock.patch.object(dupd, "_RANGE_THRESHOLD_BYTES", 1024), mock.patch.object(dupd, "_CHUNK_BYTES", 512):
                    dupd.download_and_verify(url, ok_dest, good_sha, on_progress=lambda d, t: seen.append((d, t)), workers=4)
                    self.assertEqual(ok_dest.read_bytes(), payload)
                    self.assertTrue(any(d == len(payload) and t == len(payload) for d, t in seen))
                    with self.assertRaises(ValueError):
                        dupd.download_and_verify(url, bad_dest, "f" * 64, workers=4)
                self.assertFalse(bad_dest.exists())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_apply_index_update_atomic_swap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx_dir = root / "gear_index"
            (idx_dir / "body").mkdir(parents=True)
            (idx_dir / "body" / "marker.txt").write_text("old", encoding="utf-8")

            zpath = root / "new_idx.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("body/marker.txt", "new")

            dupd.apply_index_update(zpath, idx_dir, new_version="7.4-v4")
            self.assertEqual((idx_dir / "body" / "marker.txt").read_text(encoding="utf-8"), "new")
            ver = json.loads((idx_dir / "version.json").read_text(encoding="utf-8"))
            self.assertEqual(ver["index_version"], "7.4-v4")

    def test_apply_index_update_rollback_on_replace_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx_dir = root / "gear_index"
            (idx_dir / "body").mkdir(parents=True)
            (idx_dir / "body" / "marker.txt").write_text("keep-old", encoding="utf-8")

            zpath = root / "new_idx.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("body/marker.txt", "new")

            real_replace = os.replace
            calls = {"n": 0}

            def flaky_replace(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("模拟目录切换失败")
                return real_replace(src, dst)

            with mock.patch("desktop_app.updater.os.replace", side_effect=flaky_replace):
                with self.assertRaises(OSError):
                    dupd.apply_index_update(zpath, idx_dir, new_version="7.4-v5")
            self.assertEqual((idx_dir / "body" / "marker.txt").read_text(encoding="utf-8"), "keep-old")


class TestBgeLocalOverride(unittest.TestCase):
    def test_load_bge_uses_env_dir_fp32_offline(self) -> None:
        fake_tok = object()
        fake_model = mock.Mock()
        fake_model.eval.return_value = fake_model

        fake_transformers = mock.MagicMock()
        fake_transformers.AutoTokenizer.from_pretrained.return_value = fake_tok
        fake_transformers.AutoModel.from_pretrained.return_value = fake_model
        fake_torch = types.SimpleNamespace(float32="fp32_sentinel")

        old_cache = retrieval._BGE_CACHE
        retrieval._BGE_CACHE = None
        try:
            with mock.patch.dict(os.environ, {"GEAR_RECOGNIZE_BGE_DIR": r"C:\fake\bge-fp16"}, clear=False):
                with mock.patch.dict("sys.modules", {"torch": fake_torch, "transformers": fake_transformers}):
                    tok, mod = retrieval._load_bge_cpu()
            self.assertIs(tok, fake_tok)
            self.assertIs(mod, fake_model)
            fake_transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
                r"C:\fake\bge-fp16", local_files_only=True
            )
            fake_transformers.AutoModel.from_pretrained.assert_called_once_with(
                r"C:\fake\bge-fp16", local_files_only=True, dtype="fp32_sentinel"
            )
        finally:
            retrieval._BGE_CACHE = old_cache

    def test_load_bge_env_dir_missing_does_not_fallback_online(self) -> None:
        fake_transformers = mock.MagicMock()
        fake_transformers.AutoTokenizer.from_pretrained.side_effect = OSError("missing")
        fake_torch = types.SimpleNamespace(float32="fp32_sentinel")

        old_cache = retrieval._BGE_CACHE
        retrieval._BGE_CACHE = None
        try:
            with mock.patch.dict(os.environ, {"GEAR_RECOGNIZE_BGE_DIR": r"C:\missing\bge"}, clear=False):
                with mock.patch.dict("sys.modules", {"torch": fake_torch, "transformers": fake_transformers}):
                    with self.assertRaises(RuntimeError) as ctx:
                        retrieval._load_bge_cpu()
            self.assertIn("离线 BGE-M3", str(ctx.exception))
            self.assertEqual(fake_transformers.AutoTokenizer.from_pretrained.call_count, 1)
        finally:
            retrieval._BGE_CACHE = old_cache


class TestBootstrapAndPublish(unittest.TestCase):
    def test_missing_and_install_all_four_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "app"
            zdir = Path(tmp) / "zips"
            root.mkdir()
            zdir.mkdir()
            self.assertEqual(dboot.missing_assets(root), ["runtime", "bge_m3", "vision", "index"])

            rt_zip = zdir / "runtime.zip"
            with zipfile.ZipFile(rt_zip, "w") as zf:
                zf.writestr("runtime/python/python.exe", "py")
                zf.writestr("runtime/python/python312._pth", ".")
                zf.writestr("runtime/site-packages/torch/__init__.py", "")
            dboot.install_bootstrap_asset("runtime", rt_zip, root)
            self.assertEqual(dboot.missing_assets(root), ["bge_m3", "vision", "index"])

            bge_zip = zdir / "bge.zip"
            with zipfile.ZipFile(bge_zip, "w") as zf:
                zf.writestr("BAAI--bge-m3/model.safetensors", "w")
                zf.writestr("BAAI--bge-m3/tokenizer.json", "{}")
            dboot.install_bootstrap_asset("bge_m3", bge_zip, root)

            vis_zip = zdir / "vision.zip"
            with zipfile.ZipFile(vis_zip, "w") as zf:
                zf.writestr("facebook--dinov3-vitb16-pretrain-lvd1689m/config.json", "{}")
                zf.writestr("usyd-community--vitpose-base-simple/config.json", "{}")
            dboot.install_bootstrap_asset("vision", vis_zip, root)

            idx_zip = zdir / "index.zip"
            with zipfile.ZipFile(idx_zip, "w") as zf:
                for slot in ("head", "body", "hands", "legs", "feet"):
                    zf.writestr(f"{slot}/emb_dinov3.npz", "npz")
            dboot.install_bootstrap_asset("index", idx_zip, root, index_version="7.4-v3")
            self.assertEqual(dboot.missing_assets(root), [])

    def test_publish_modelscope_manifest_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "portable"
            rdir = Path(tmp) / "release"
            (pdir / "鉴别吧鲶鱼精.exe").parent.mkdir(parents=True)
            (pdir / "鉴别吧鲶鱼精.exe").write_bytes(b"exe")
            (pdir / "theme.qss").write_text("QWidget {}", encoding="utf-8")
            (pdir / "engine").mkdir()
            (pdir / "engine" / "worker.py").write_text("# worker", encoding="utf-8")
            (pdir / "runtime" / "python").mkdir(parents=True)
            (pdir / "runtime" / "python" / "python.exe").write_bytes(b"py")
            (pdir / "models" / "BAAI--bge-m3").mkdir(parents=True)
            (pdir / "models" / "BAAI--bge-m3" / "model.safetensors").write_bytes(b"bge")
            for m in pms.VISION_MODELS:
                (pdir / "models" / m).mkdir(parents=True)
                (pdir / "models" / m / "config.json").write_text("{}", encoding="utf-8")
            (pdir / "data" / "gear_index" / "body").mkdir(parents=True)
            (pdir / "data" / "gear_index" / "body" / "emb_dinov3.npz").write_bytes(b"idx")

            rdir.mkdir(parents=True, exist_ok=True)
            stale_files = (
                rdir / "app-v0.9.0.zip",
                rdir / "FF14幻化识别器-v0.9.0.exe",
                rdir / "鉴别吧鲶鱼精-v0.9.0.exe",
                rdir / "index-v7.4-v1.zip",
                rdir / "FF14GlamourID-v0.9.0-Lite.zip",
            )
            for sf in stale_files:
                sf.write_bytes(b"old")

            ver_path = pms.build_release(
                app_version="1.0.0",
                index_version="7.4-v3",
                repo="TestOrg/test-repo",
                portable_dir=pdir,
                release_dir=rdir,
            )
            for sf in stale_files:
                self.assertFalse(sf.exists(), f"旧文件未被清理：{sf.name}")
            for shared in ("runtime-cpu-v1.zip", "model-bge-m3-fp16.zip", "model-vision-v1.zip", "version.json"):
                self.assertTrue((rdir / shared).is_file(), f"共享文件丢失：{shared}")
            manifest = json.loads(ver_path.read_text(encoding="utf-8"))
            self.assertEqual(set(manifest["bootstrap"].keys()), {"runtime", "bge_m3", "vision", "index"})
            self.assertTrue(manifest["lite"]["url"].endswith("/鉴别吧鲶鱼精-v1.0.0.exe"))
            for key in ("app", "index", "lite"):
                self.assertIn("https://www.modelscope.cn/datasets/TestOrg/test-repo/resolve/master/", manifest[key]["url"])
                fname = manifest[key]["url"].rsplit("/", 1)[-1]
                self.assertEqual(dupd.sha256_file(rdir / fname), manifest[key]["sha256"])

    def test_resolve_data_root_and_engine_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.dict(os.environ, {"FF14_GLAMOUR_DATA_DIR": str(root / "env_dir")}, clear=False):
                self.assertEqual(dver.resolve_data_root({"data_dir": str(root / "cfg_dir")}), root / "env_dir")
            with mock.patch.dict(os.environ, {"FF14_GLAMOUR_DATA_DIR": ""}, clear=False):
                self.assertEqual(dver.resolve_data_root({"data_dir": str(root / "cfg_dir")}), root / "cfg_dir")

            fake_exe_dir = root / "desktop"
            fake_exe_dir.mkdir()
            with mock.patch.dict(os.environ, {"FF14_GLAMOUR_DATA_DIR": "", "LOCALAPPDATA": str(root / "local")}, clear=False):
                with mock.patch.object(dver.sys, "frozen", True, create=True):
                    with mock.patch.object(dver, "app_root", return_value=fake_exe_dir):
                        self.assertEqual(dver.resolve_data_root({}), root / "local" / dver.CONFIG_DIR_NAME)
                        (fake_exe_dir / "portable.flag").write_text("", encoding="utf-8")
                        self.assertEqual(dver.resolve_data_root({}), fake_exe_dir)

            src_eng = root / "src_engine"
            src_eng.mkdir()
            (src_eng / "worker.py").write_text("# w", encoding="utf-8")
            (src_eng / "updater_bin.py").write_text("# u", encoding="utf-8")
            target_root = root / "data_root"
            self.assertTrue(dver.ensure_engine_synced(target_root, src_engine=src_eng))
            self.assertTrue((target_root / "engine" / "worker.py").is_file())
            self.assertTrue((target_root / "engine" / "updater_bin.py").is_file())
            self.assertFalse(dver.ensure_engine_synced(target_root, src_engine=src_eng))

    def test_single_file_exe_extract_and_updater_bin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app_zip = root / "app.zip"
            with zipfile.ZipFile(app_zip, "w") as zf:
                zf.writestr("鉴别吧鲶鱼精.exe", b"new-exe-bytes")
            extracted = dupd.extract_app_update(app_zip, root / "stage")
            self.assertTrue(extracted.is_file())
            self.assertEqual(extracted.name, "鉴别吧鲶鱼精.exe")

            dst_exe = root / "desktop" / "鉴别吧鲶鱼精.exe"
            dst_exe.parent.mkdir(parents=True)
            dst_exe.write_bytes(b"old-exe-bytes")
            rc = dupd_bin.main(["--pid", "0", "--src", str(extracted), "--dst", str(dst_exe)])
            self.assertEqual(rc, 0)
            self.assertEqual(dst_exe.read_bytes(), b"new-exe-bytes")

    def test_setup_dialog_hides_update_url_and_keeps_default(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from desktop_app.setup_dialog import SetupDialog

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"FF14_GLAMOUR_CONFIG_DIR": tmp}, clear=False):
                dlg = SetupDialog(dcfg.default_config(), first_run=False)
                self.assertFalse(hasattr(dlg, "update_url_edit"))
                dlg.api_key_edit.setText("test-key-ui-hidden-update")
                dlg._on_save()
                saved = dcfg.load_config()
                self.assertEqual(saved["update_url"], DEFAULT_UPDATE_URL)
                self.assertEqual(saved["api_key"], "test-key-ui-hidden-update")
                dlg.close()

    def test_updater_clean_env_and_worker_index_version(self) -> None:
        from desktop_app import worker as dworker

        dirty = {
            "PATH": r"C:\Windows\System32;C:\Users\u\AppData\Local\Temp\_MEI12345;D:\bin",
            "_MEIPASS": r"C:\Users\u\AppData\Local\Temp\_MEI12345",
            "_MEIPASS2": r"C:\Users\u\AppData\Local\Temp\_MEI12345",
            "_meipass2": r"C:\Users\u\AppData\Local\Temp\_MEI12345",
            "_PYI_APPLICATION_HOME_DIR": r"C:\Users\u\AppData\Local\Temp\_MEI12345",
            "TCL_LIBRARY": r"C:\Users\u\AppData\Local\Temp\_MEI12345\tcl",
            "QT_PLUGIN_PATH": r"C:\Users\u\AppData\Local\Temp\_MEI12345\PySide6\plugins",
            "QML2_IMPORT_PATH": r"D:\Qt\qml",
            "PYTHONHOME": r"C:\Users\u\AppData\Local\Temp\_MEI12345",
            "SSL_CERT_FILE": r"C:\Users\u\AppData\Local\Temp\_MEI12345\certifi\cacert.pem",
            "KEEP_VAR": "ok",
        }
        cleaned = dupd_bin._clean_restart_env(dirty)
        for k in ("_MEIPASS", "_MEIPASS2", "_meipass2", "_PYI_APPLICATION_HOME_DIR", "TCL_LIBRARY", "QT_PLUGIN_PATH", "PYTHONHOME", "SSL_CERT_FILE"):
            self.assertNotIn(k, cleaned)
        self.assertNotIn("_MEI12345", cleaned["PATH"])
        self.assertEqual(cleaned["QML2_IMPORT_PATH"], r"D:\Qt\qml")
        self.assertEqual(cleaned["KEEP_VAR"], "ok")

        from desktop_app import main as dmain
        with tempfile.TemporaryDirectory() as tmp_qss:
            bdir = Path(tmp_qss) / "bundle"
            adir = Path(tmp_qss) / "app"
            bdir.mkdir()
            adir.mkdir()
            (bdir / "theme.qss").write_text("/* new-bundle */", encoding="utf-8")
            (adir / "theme.qss").write_text("/* stale-disk */", encoding="utf-8")
            with (
                mock.patch.object(dver.sys, "frozen", True, create=True),
                mock.patch.object(dver, "bundle_dir", return_value=bdir),
                mock.patch.object(dver, "app_root", return_value=adir),
            ):
                self.assertEqual(dmain._load_qss(), "/* new-bundle */")

        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp)
            # 无任何版本文件时不再硬编码回退 7.4-v3
            self.assertEqual(dworker._read_index_version(idx), "")
            (idx / "item_meta.json").write_text(json.dumps({"version": "7.4-v5"}), encoding="utf-8")
            self.assertEqual(dworker._read_index_version(idx), "7.4-v5")
            (idx / "version.json").write_text(json.dumps({"index_version": "7.4-v6"}), encoding="utf-8")
            self.assertEqual(dworker._read_index_version(idx), "7.4-v6")

    def test_main_window_sidebar_and_version_refresh(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from desktop_app.main_window import MainWindow

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            win = MainWindow(cfg=dcfg.default_config(), data_root=root, start_worker=False)
            self.assertEqual(win.pages.currentIndex(), 0)
            win.switch_to_similar_item("legs", {"item_id": 1001, "name": "测试喇叭裤"})
            self.assertEqual(win.pages.currentIndex(), 1)
            self.assertTrue(win.nav_similar.isChecked())
            win._on_index_updated("7.4-v9")
            self.assertIn("7.4-v9", win.version_lbl.text())
            self.assertIn("7.4-v9", win.windowTitle())
            win.close()

    def test_item_catalog_single_char_and_multi_token_search(self) -> None:
        from desktop_app.item_catalog import ItemCatalog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "legs").mkdir(parents=True)
            (root / "body").mkdir(parents=True)
            legs_groups = [
                {
                    "sid": 180, "mask": 0x3FF, "variants": ["e0180_m3ff_U"],
                    "aliases": [
                        {"item_id": 7201, "name": "亚拉戈高位治愈喇叭裤", "dye_count": 0, "gender_lock": "none"},
                        {"item_id": 13871, "name": "亚拉戈高位治愈喇叭裤（复制品）", "dye_count": 1, "gender_lock": "none"},
                    ],
                },
                {
                    "sid": 213, "mask": 0x3FF, "variants": ["e0213_m3ff_U"],
                    "aliases": [{"item_id": 9001, "name": "喇叭软甲裤", "dye_count": 1, "gender_lock": "none"}],
                },
            ]
            body_groups = [
                {
                    "sid": 50, "mask": 0x3FF, "variants": ["e0050_m3ff_U"],
                    "aliases": [{"item_id": 5001, "name": "亚拉戈治愈外套", "dye_count": 2, "gender_lock": "none"}],
                },
            ]
            (root / "legs" / "groups.json").write_text(json.dumps(legs_groups, ensure_ascii=False), encoding="utf-8")
            (root / "body" / "groups.json").write_text(json.dumps(body_groups, ensure_ascii=False), encoding="utf-8")
            (root / "item_meta.json").write_text(json.dumps({"marketable": [13871, 5001], "craftable": [13871]}), encoding="utf-8")

            cat = ItemCatalog(root)
            # 1 字起搜
            hits_1 = cat.search("喇", slot="all")
            self.assertEqual(len(hits_1), 3)
            self.assertEqual(hits_1[0]["name"], "喇叭软甲裤")
            # 空格多字段 AND 匹配（乱序也命中）
            hits_multi = cat.search("喇叭 亚拉戈", slot="all")
            self.assertEqual([h["item_id"] for h in hits_multi], [7201, 13871])
            self.assertTrue(hits_multi[1]["marketable"])
            self.assertTrue(hits_multi[1]["craftable"])
            self.assertEqual(hits_multi[1]["same_model_count"], 1)
            # 部位过滤
            hits_body = cat.search("亚拉戈", slot="body")
            self.assertEqual([h["item_id"] for h in hits_body], [5001])

    def test_main_window_starts_worker_after_ui_paint_delay(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from desktop_app import main_window as mwindow

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(mwindow, "QTimer") as timer:
                win = mwindow.MainWindow(cfg=dcfg.default_config(), data_root=Path(tmp), start_worker=True)
                timer.singleShot.assert_called_once_with(250, win.start_background_services)
                with mock.patch.object(win._worker, "start") as worker_start:
                    win.start_background_services()
                    win.start_background_services()
                    worker_start.assert_called_once()
                    timer.singleShot.assert_called_with(1500, win._silent_check_update)
                win.close()

    def test_slot_result_group_expand_and_thumb_preview(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QColor, QImage, QMouseEvent
        from PySide6.QtWidgets import QApplication, QPushButton
        from desktop_app import main_window as mwindow
        from desktop_app import result_cards as rc

        app = QApplication.instance() or QApplication([])

        def send_left_click(widget) -> None:
            pos = QPointF(widget.rect().center())
            ev_p = QMouseEvent(QMouseEvent.Type.MouseButtonPress, pos, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            ev_r = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, pos, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(widget, ev_p)
            QApplication.sendEvent(widget, ev_r)
            app.processEvents()

        def send_left_double_click(widget) -> None:
            pos = QPointF(widget.rect().center())
            ev_p = QMouseEvent(QMouseEvent.Type.MouseButtonPress, pos, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            ev_r = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, pos, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
            ev_d = QMouseEvent(QMouseEvent.Type.MouseButtonDblClick, pos, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(widget, ev_p)
            QApplication.sendEvent(widget, ev_r)
            QApplication.sendEvent(widget, ev_d)
            app.processEvents()

        with tempfile.TemporaryDirectory() as tmp:
            idx_root = Path(tmp) / "data" / "gear_index"
            crops = idx_root / "body" / "front_crops"
            crops.mkdir(parents=True)
            for vid, col in (("v1", "#c8a050"), ("v2", "#5090c8"), ("v3", "#70b880")):
                img = QImage(420, 600, QImage.Format.Format_RGB32)
                img.fill(QColor(col))
                self.assertTrue(img.save(str(crops / f"{vid}.jpg"), "JPG"))

            top3 = [
                {"rank": 1, "name": "装备一", "variant_id": "v1", "rrf_score": 0.15, "reason": "r1"},
                {"rank": 2, "name": "装备二", "variant_id": "v2", "rrf_score": 0.12, "reason": "r2"},
                {"rank": 3, "name": "装备三", "variant_id": "v3", "rrf_score": 0.10, "reason": "r3"},
            ]
            previews: list[tuple[Path, str]] = []
            similar_hits: list[tuple[str, dict]] = []

            group = rc.SlotResultGroup(
                "body",
                top3,
                idx_root,
                on_find_similar=lambda s, it: similar_hits.append((s, it)),
                on_preview=lambda p, t: previews.append((p, t)),
            )
            group.resize(680, 140)
            group.show()
            app.processEvents()

            self.assertFalse(group.is_expanded())
            self.assertFalse(group.alts_container.isVisible())
            self.assertEqual(len(group.alt_cards), 2)
            self.assertIn("展开 #2 #3", group.primary_card.expand_hint_lbl.text())

            # 折叠态单击 #1 缩略图：触发预览且不触发展开（双击事件也被安全吞掉）
            send_left_click(group.primary_card.thumb_label)
            self.assertEqual(len(previews), 1)
            self.assertEqual(previews[-1][0], crops / "v1.jpg")
            self.assertIn("装备一", previews[-1][1])
            self.assertFalse(group.is_expanded())
            self.assertEqual(group.primary_card.thumb_label.toolTip(), "点击查看大图")

            # 点击「找同模」「复制名称」按钮不会触发展开
            for btn in group.primary_card.findChildren(QPushButton):
                btn.click()
            app.processEvents()
            self.assertEqual(len(similar_hits), 1)
            self.assertFalse(group.is_expanded())

            # 点击 #1 卡片展开 #2 / #3
            send_left_click(group.primary_card)
            self.assertTrue(group.is_expanded())
            self.assertTrue(group.alts_container.isVisible())
            self.assertIn("收起备选", group.primary_card.expand_hint_lbl.text())

            # 展开态单击 #1、#2、#3 缩略图：均触发对应预览且不收起
            for expected_vid, lbl in (
                ("v1", group.primary_card.thumb_label),
                ("v2", group.alt_cards[0].thumb_label),
                ("v3", group.alt_cards[1].thumb_label),
            ):
                send_left_click(lbl)
                self.assertEqual(previews[-1][0], crops / f"{expected_vid}.jpg")
                self.assertTrue(group.is_expanded())

            # 再次点击 #1 卡片收起
            send_left_click(group.primary_card)
            self.assertFalse(group.is_expanded())
            self.assertFalse(group.alts_container.isVisible())
            group.close()

            # 仅 1 个候选时不可展开且无提示
            solo = rc.SlotResultGroup("body", top3[:1], idx_root)
            self.assertFalse(solo.primary_card._clickable)
            self.assertEqual(solo.primary_card.expand_hint_lbl.text(), "")
            self.assertTrue(solo.primary_card.expand_hint_lbl.isHidden())
            solo.close()

            # MainWindow 宽窗口下预览弹窗靠右侧弹出，避免遮挡左侧原图；顶部提示随结果显隐
            win = mwindow.MainWindow(cfg=dcfg.default_config(), data_root=Path(tmp), start_worker=False)
            win.move(100, 80)
            win.resize(1160, 760)
            win.show()
            app.processEvents()
            self.assertTrue(win.result_hint_lbl.isHidden())

            from PySide6.QtCore import QRect
            fake_screen = mock.Mock()
            fake_screen.availableGeometry.return_value = QRect(0, 0, 1920, 1080)
            with mock.patch.object(win, "screen", return_value=fake_screen):
                dlg = rc.ImagePreviewDialog(crops / "v2.jpg", title="[上衣] #2 装备二", parent=win)
                dlg.show()
                app.processEvents()
                self.assertTrue(dlg.canvas.has_image())
                self.assertFalse(dlg.canvas.pixmap().isNull())
                self.assertGreaterEqual(dlg.x(), win.x() + win.width() // 3)
                dlg.resize(700, 900)
                app.processEvents()
                accepted = {"ok": False}
                dlg.accepted.connect(lambda: accepted.__setitem__("ok", True))
                send_left_double_click(dlg.canvas)
                self.assertTrue(accepted["ok"])
                dlg.close()

            win._on_result_ready(
                "r1",
                {
                    "ok": True,
                    "slot": "outfit",
                    "elapsed_sec": 12.3,
                    "slots": {
                        "head": {"occluded": True, "message": "未检测到"},
                        "body": {"top3": top3},
                        "hands": {"occluded": True, "message": "被遮挡"},
                        "legs": {"top3": top3[:2]},
                        "feet": {"top3": top3[:1]},
                    },
                },
            )
            groups = win._results_host.findChildren(rc.SlotResultGroup)
            self.assertEqual(len(groups), 3)
            self.assertFalse(win.result_hint_lbl.isHidden())
            self.assertIn("展开 #2/#3", win.result_hint_lbl.text())

            win._on_result_ready("r2", {"ok": True, "slot": "body", "elapsed_sec": 3.2, "top3": top3})
            self.assertFalse(win.result_hint_lbl.isHidden())
            self.assertIn("点击素模缩略图", win.result_hint_lbl.text())

            win._on_result_ready("r3", {"ok": False, "error": "模拟失败"})
            self.assertTrue(win.result_hint_lbl.isHidden())
            win.close()

    def test_maintenance_log_mask_rotation_and_cache_prune(self) -> None:
        from desktop_app import maintenance as dmaint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            paste_dir = Path(tmp) / "paste"
            out_dir = root / "cache" / "outputs"
            out_dir.mkdir(parents=True)
            paste_dir.mkdir(parents=True)

            # sk-... 脱敏与日志超限滚动截断
            fake_key = "sk-" + "1234567890abcdef"
            lp = dmaint.append_log(root, "worker", f"Authorization: Bearer {fake_key} failed", max_bytes=200)
            self.assertIsNotNone(lp)
            txt = lp.read_text(encoding="utf-8")
            self.assertNotIn(fake_key, txt)
            self.assertIn("sk-***", txt)
            for i in range(25):
                dmaint.append_log(root, "worker", f"line-{i:02d}-" + "x" * 20, max_bytes=240)
            rotated = lp.read_text(encoding="utf-8")
            self.assertLess(lp.stat().st_size, 320)
            self.assertIn("line-24", rotated)

            # 65 个文件 -> 保留最新的 50 个
            for i in range(65):
                f1 = out_dir / f"cmp_{i:02d}.png"
                f1.write_bytes(b"img")
                os.utime(f1, (1000 + i, 1000 + i))
                f2 = paste_dir / f"paste_{i:02d}.png"
                f2.write_bytes(b"pst")
                os.utime(f2, (2000 + i, 2000 + i))

            deleted, freed = dmaint.prune_caches(root, keep_recent=50, paste_dir=paste_dir)
            self.assertEqual(deleted, 30)
            self.assertEqual(freed, 90)
            self.assertEqual(len(list(out_dir.iterdir())), 50)
            self.assertEqual(len(list(paste_dir.iterdir())), 50)
            self.assertFalse((out_dir / "cmp_00.png").exists())
            self.assertTrue((out_dir / "cmp_64.png").exists())

            # clear_all_caches 清空全部临时文件但保留 app.log
            dl_dir = root / "cache" / "downloads"
            dl_dir.mkdir(parents=True)
            (dl_dir / "pkg.zip").write_bytes(b"1234")
            deleted2, freed2 = dmaint.clear_all_caches(root, paste_dir=paste_dir)
            self.assertGreaterEqual(deleted2, 101)
            self.assertGreaterEqual(freed2, 304)
            self.assertTrue(lp.is_file())
            self.assertFalse(dl_dir.exists())

    def test_uninstall_local_data_preserves_unrelated_files(self) -> None:
        from desktop_app import maintenance as dmaint

        with tempfile.TemporaryDirectory() as tmp:
            # 1) 含 EXE 与用户文件的目录：仅删除软件数据子项，保留 EXE 和用户文件
            root = Path(tmp) / "portable"
            cfg_dir = Path(tmp) / "cfg"
            paste_dir = Path(tmp) / "paste"
            for sub in ("runtime", "models", "engine", "cache", "data/gear_index"):
                p = root / sub
                p.mkdir(parents=True)
                (p / "f.bin").write_bytes(b"data")
            (root / "鉴别吧鲶鱼精.exe").write_bytes(b"exe")
            (root / "user_note.txt").write_text("keep", encoding="utf-8")
            cfg_dir.mkdir()
            (cfg_dir / "config.json").write_text("{}", encoding="utf-8")
            paste_dir.mkdir()
            (paste_dir / "p.png").write_bytes(b"png")

            usage = dmaint.calc_storage_usage(root, cfg_dir=cfg_dir, paste_dir=paste_dir)
            self.assertEqual(usage["total"], 25)
            res = dmaint.uninstall_local_data(root, cfg_dir=cfg_dir, paste_dir=paste_dir)
            self.assertEqual(res["errors"], [])
            self.assertEqual(res["freed_bytes"], 25)
            self.assertTrue((root / "鉴别吧鲶鱼精.exe").is_file())
            self.assertTrue((root / "user_note.txt").is_file())
            self.assertFalse((root / "models").exists())
            self.assertFalse((root / "data").exists())
            self.assertFalse((cfg_dir / "config.json").exists())
            self.assertFalse(paste_dir.exists())

            # 2) 名为 FF14GlamourID 且已清空的目录会被一并删除
            empty_named = Path(tmp) / "FF14GlamourID"
            (empty_named / "cache").mkdir(parents=True)
            (empty_named / "cache" / "x.log").write_text("hi", encoding="utf-8")
            res2 = dmaint.uninstall_local_data(empty_named, cfg_dir=empty_named, paste_dir=Path(tmp) / "no_paste")
            self.assertEqual(res2["errors"], [])
            self.assertFalse(empty_named.exists())

    def test_single_instance_guard_activates_first_instance(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import uuid
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtWidgets import QApplication
        from desktop_app.single_instance import SingleInstanceGuard

        app = QApplication.instance() or QApplication([])
        srv_name = f"FF14GlamourID_Test_{uuid.uuid4().hex[:12]}"
        g1 = SingleInstanceGuard(server_name=srv_name)
        g2 = SingleInstanceGuard(server_name=srv_name)
        try:
            self.assertTrue(g1.try_acquire())
            activated = {"hit": False}
            loop = QEventLoop()

            def _on_act() -> None:
                activated["hit"] = True
                loop.quit()

            g1.activate_requested.connect(_on_act)
            self.assertFalse(g2.try_acquire())
            QTimer.singleShot(400, loop.quit)
            loop.exec()
            app.processEvents()
            self.assertTrue(activated["hit"])
        finally:
            g2.release()
            g1.release()

    def test_data_manager_dialog_and_sidebar_button(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QMessageBox
        from desktop_app.data_dialog import DataManagerDialog
        from desktop_app.main_window import MainWindow

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            cfg_tmp = Path(tmp) / "cfg"
            (root / "cache" / "outputs").mkdir(parents=True)
            (root / "cache" / "outputs" / "old.png").write_bytes(b"123456")
            (root / "models").mkdir(parents=True)
            (root / "models" / "w.bin").write_bytes(b"abcdef")
            cfg_tmp.mkdir()
            (cfg_tmp / "config.json").write_text("{}", encoding="utf-8")

            with mock.patch.dict(os.environ, {"FF14_GLAMOUR_CONFIG_DIR": str(cfg_tmp)}, clear=False):
                win = MainWindow(cfg=dcfg.default_config(), data_root=root, start_worker=False)
                self.assertTrue(hasattr(win, "data_btn"))
                self.assertIn("数据与卸载", win.data_btn.text())

                stopped = {"n": 0}
                dlg = DataManagerDialog(root, on_before_uninstall=lambda: stopped.__setitem__("n", stopped["n"] + 1))
                self.assertIn("B", dlg.usage_labels["total"].text())
                dlg._on_clear_cache()
                self.assertIn("已清理", dlg.hint_lbl.text())
                self.assertFalse((root / "cache" / "outputs" / "old.png").exists())

                with (
                    mock.patch.object(QMessageBox, "warning", return_value=QMessageBox.StandardButton.Yes),
                    mock.patch.object(QMessageBox, "information"),
                ):
                    dlg._on_uninstall()
                self.assertEqual(stopped["n"], 1)
                self.assertTrue(dlg.uninstalled)
                self.assertFalse((root / "models").exists())
                self.assertFalse((cfg_tmp / "config.json").exists())
                dlg.close()
                win.close()

    def test_app_icon_ico_format_and_png_fallback(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import struct
        from PySide6.QtGui import QColor, QImage
        from PySide6.QtWidgets import QApplication
        from desktop_app import main as dmain

        _app = QApplication.instance() or QApplication([])
        ico_path = Path(dmain.__file__).resolve().parent / "assets" / "app_icon.ico"
        raw = ico_path.read_bytes()
        res, typ, cnt = struct.unpack_from("<HHH", raw, 0)
        self.assertEqual((res, typ), (0, 1))
        self.assertGreaterEqual(cnt, 7)
        sizes_seen: set[int] = set()
        for i in range(cnt):
            bw, bh, _cc, _r, planes, bpp, dsz, doff = struct.unpack_from("<BBBBHHII", raw, 6 + i * 16)
            sz = bw or 256
            sizes_seen.add(sz)
            self.assertEqual(planes, 1, f"frame {sz}px planes 应为 1")
            self.assertEqual(bpp, 32, f"frame {sz}px bpp 应为 32")
            magic = raw[doff : doff + 8]
            if sz <= 128:
                self.assertEqual(magic[:4], b"\x28\x00\x00\x00", f"{sz}px 应为 BMP DIB")
            else:
                self.assertEqual(magic[:8], b"\x89PNG\r\n\x1a\n", f"{sz}px 应为 PNG")
            self.assertGreater(dsz, 0)
        for req in (16, 24, 32, 48, 64, 128, 256):
            self.assertIn(req, sizes_seen)

        ic = dmain._load_app_icon()
        self.assertFalse(ic.isNull())
        self.assertFalse(ic.pixmap(32, 32).isNull())

        # 当 .ico 全部缺失时自动回退到 .png 并构造多尺寸图标
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "app_icon.png"
            img = QImage(256, 256, QImage.Format.Format_ARGB32)
            img.fill(QColor("#e8cc8a"))
            self.assertTrue(img.save(str(png), "PNG"))
            with mock.patch.object(dmain, "_candidate_paths", side_effect=lambda fn, _dr=None: [png] if fn == "app_icon.png" else []):
                fb = dmain._load_app_icon()
                self.assertFalse(fb.isNull())
                self.assertIn((32, 32), {(s.width(), s.height()) for s in fb.availableSizes()})

    def test_theme_config_qss_and_live_toggle(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from desktop_app.main_window import MainWindow
        from desktop_app.setup_dialog import SetupDialog

        _app = QApplication.instance() or QApplication([])
        dark_qss = dver.load_theme_qss("dark")
        light_qss = dver.load_theme_qss("light")
        self.assertIn("#161412", dark_qss)
        self.assertIn("#f5f4f0", light_qss)
        self.assertNotEqual(dark_qss, light_qss)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"FF14_GLAMOUR_CONFIG_DIR": tmp}, clear=False):
                cfg = dcfg.load_config()
                self.assertEqual(cfg["theme"], "dark")
                cfg["theme"] = "invalid_value"
                dcfg.save_config(cfg)
                self.assertEqual(dcfg.load_config()["theme"], "dark")

                win = MainWindow(cfg=dcfg.load_config(), data_root=Path(tmp), start_worker=False)
                self.assertIn("浅色模式", win.theme_btn.text())
                win._on_toggle_theme()
                self.assertEqual(dcfg.load_config()["theme"], "light")
                self.assertIn("深色模式", win.theme_btn.text())

                # 保存 API 设置时不能把用户选的浅色模式冲回暗色
                dlg = SetupDialog(dcfg.load_config(), first_run=False)
                dlg.api_key_edit.setText("test-key-keep-light-theme")
                dlg._on_save()
                self.assertEqual(dcfg.load_config()["theme"], "light")
                dlg.close()

                win._on_toggle_theme()
                self.assertEqual(dcfg.load_config()["theme"], "dark")
                self.assertIn("浅色模式", win.theme_btn.text())
                win.close()


if __name__ == "__main__":
    unittest.main()
