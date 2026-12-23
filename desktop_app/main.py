"""FF14 幻化装备识别器单文件 EXE 启动入口（支持 --smoke-test 无头自检）。"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

if __package__ in (None, ""):
    _PARENT = str(Path(__file__).resolve().parents[1])
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)

from desktop_app.bootstrap import missing_assets  # noqa: E402
from desktop_app.bootstrap_dialog import BootstrapDialog  # noqa: E402
from desktop_app.config import default_config, is_configured, load_config, save_config  # noqa: E402
from desktop_app.main_window import MainWindow  # noqa: E402
from desktop_app.setup_dialog import SetupDialog  # noqa: E402
from desktop_app.version import (  # noqa: E402
    APP_NAME,
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_UPDATE_URL,
    app_root,
    bundle_dir,
    ensure_engine_synced,
    resolve_data_root,
)


def _load_qss(data_root: Path | None = None) -> str:
    if getattr(sys, "frozen", False):
        candidates = [bundle_dir() / "theme.qss", app_root() / "theme.qss"]
    else:
        candidates = [app_root() / "theme.qss"]
    if data_root is not None:
        candidates.append(data_root / "theme.qss")
    candidates.extend([
        bundle_dir() / "theme.qss",
        Path(__file__).resolve().parent / "theme.qss",
    ])
    for p in candidates:
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return ""


def _load_app_icon(data_root: Path | None = None) -> QIcon:
    if getattr(sys, "frozen", False):
        candidates = [bundle_dir() / "app_icon.ico", app_root() / "app_icon.ico"]
    else:
        candidates = [app_root() / "app_icon.ico"]
    if data_root is not None:
        candidates.append(data_root / "app_icon.ico")
    candidates.extend([
        bundle_dir() / "app_icon.ico",
        Path(__file__).resolve().parent / "assets" / "app_icon.ico",
    ])
    for p in candidates:
        if p.is_file():
            return QIcon(str(p))
    return QIcon()


def _run_smoke_test() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    data_root = resolve_data_root(default_config())
    icon = _load_app_icon(data_root)
    if not icon.isNull():
        app.setWindowIcon(icon)
    qss = _load_qss(data_root)
    if qss:
        app.setStyleSheet(qss)
    dlg = SetupDialog(default_config(), first_run=True)
    assert dlg.api_url_edit.text().strip() == DEFAULT_API_BASE_URL, "默认 API 地址不匹配"
    assert dlg.model_edit.text().strip() == DEFAULT_MODEL, "默认模型名不匹配"
    assert not hasattr(dlg, "update_url_edit"), "设置弹窗不应再暴露更新源输入框"
    boot = BootstrapDialog(data_root, DEFAULT_UPDATE_URL, ["runtime", "index"], auto_fetch=False)
    win = MainWindow(cfg=default_config(), data_root=data_root, start_worker=False)
    assert APP_NAME in win.windowTitle(), "主窗口标题异常"
    boot.close()
    dlg.close()
    win.close()
    print("SMOKE_TEST_OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--smoke-test", action="store_true", help="离线实例化核心界面并校验默认值")
    args = ap.parse_args(argv)
    if args.smoke_test:
        return _run_smoke_test()

    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    cfg = load_config()
    data_root = resolve_data_root(cfg)
    icon = _load_app_icon(data_root)
    if not icon.isNull():
        app.setWindowIcon(icon)
    qss = _load_qss(data_root)
    if qss:
        app.setStyleSheet(qss)

    if not is_configured(cfg):
        dlg = SetupDialog(cfg, first_run=True)
        if not dlg.exec():
            return 0
        cfg = dlg.result_config()
        data_root = resolve_data_root(cfg)

    missing = missing_assets(data_root)
    if missing:
        boot = BootstrapDialog(data_root, str(cfg.get("update_url") or DEFAULT_UPDATE_URL), missing)
        if not boot.exec():
            return 0
        chosen = boot.selected_root()
        if chosen != data_root:
            data_root = chosen
            cfg["data_dir"] = str(data_root)
            save_config(cfg)

    ensure_engine_synced(data_root)
    win = MainWindow(cfg=cfg, data_root=data_root, start_worker=True)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
