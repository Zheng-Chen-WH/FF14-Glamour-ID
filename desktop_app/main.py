"""鉴别吧鲶鱼精单文件 EXE 启动入口（支持 --smoke-test 无头自检）。"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QApplication

if __package__ in (None, ""):
    _PARENT = str(Path(__file__).resolve().parents[1])
    if _PARENT not in sys.path:
        sys.path.insert(0, _PARENT)

from desktop_app.bootstrap import missing_assets  # noqa: E402
from desktop_app.bootstrap_dialog import BootstrapDialog  # noqa: E402
from desktop_app.config import default_config, is_configured, load_config, save_config  # noqa: E402
from desktop_app.data_dialog import DataManagerDialog  # noqa: E402
from desktop_app.main_window import MainWindow  # noqa: E402
from desktop_app.maintenance import install_excepthook  # noqa: E402
from desktop_app.setup_dialog import SetupDialog  # noqa: E402
from desktop_app.single_instance import SingleInstanceGuard  # noqa: E402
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


def _set_windows_app_id(app_id: str = "ZhengChen.NamazuGlamourID.1") -> None:
    """在 Windows 上显式声明 AppUserModelID，确保单文件 PyInstaller 任务栏稳定绑定图标。"""
    if os.name != "nt":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:  # noqa: BLE001
        pass


def _icon_from_png(png_path: Path) -> QIcon:
    pix = QPixmap(str(png_path))
    if pix.isNull():
        return QIcon()
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(pix.scaled(sz, sz, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
    return icon


def _candidate_paths(filename: str, data_root: Path | None = None) -> list[Path]:
    if getattr(sys, "frozen", False):
        candidates = [bundle_dir() / filename, app_root() / filename]
    else:
        candidates = [app_root() / filename]
    if data_root is not None:
        candidates.append(data_root / filename)
    candidates.extend([
        bundle_dir() / filename,
        Path(__file__).resolve().parent / "assets" / filename,
    ])
    return candidates


def _load_app_icon(data_root: Path | None = None) -> QIcon:
    for p in _candidate_paths("app_icon.ico", data_root):
        if p.is_file():
            icon = QIcon(str(p))
            if not icon.isNull() and icon.availableSizes():
                return icon
    for p in _candidate_paths("app_icon.png", data_root):
        if p.is_file():
            icon = _icon_from_png(p)
            if not icon.isNull() and icon.availableSizes():
                return icon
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
    data_dlg = DataManagerDialog(data_root)
    win = MainWindow(cfg=default_config(), data_root=data_root, start_worker=False)
    assert APP_NAME in win.windowTitle(), "主窗口标题异常"
    assert hasattr(win, "data_btn"), "侧栏缺少数据与卸载按钮"
    data_dlg.close()
    boot.close()
    dlg.close()
    win.close()
    print("SMOKE_TEST_OK")
    return 0


def _activate_widget(ref: list[object]) -> None:
    target = ref[0] if ref else None
    if target is None:
        return
    if hasattr(target, "bring_to_front"):
        target.bring_to_front()
    elif hasattr(target, "showNormal"):
        target.showNormal()
        target.raise_()
        target.activateWindow()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--smoke-test", action="store_true", help="离线实例化核心界面并校验默认值")
    args = ap.parse_args(argv)
    if args.smoke_test:
        return _run_smoke_test()

    _set_windows_app_id()
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)

    guard = SingleInstanceGuard()
    if not guard.try_acquire():
        return 0
    active_win: list[object] = [None]
    guard.activate_requested.connect(lambda: _activate_widget(active_win))

    try:
        cfg = load_config()
        data_root = resolve_data_root(cfg)
        install_excepthook(data_root)
        icon = _load_app_icon(data_root)
        if not icon.isNull():
            app.setWindowIcon(icon)
        qss = _load_qss(data_root)
        if qss:
            app.setStyleSheet(qss)

        if not is_configured(cfg):
            dlg = SetupDialog(cfg, first_run=True)
            if not icon.isNull():
                dlg.setWindowIcon(icon)
            active_win[0] = dlg
            if not dlg.exec():
                return 0
            cfg = dlg.result_config()
            data_root = resolve_data_root(cfg)
            install_excepthook(data_root)

        missing = missing_assets(data_root)
        if missing:
            boot = BootstrapDialog(data_root, str(cfg.get("update_url") or DEFAULT_UPDATE_URL), missing)
            if not icon.isNull():
                boot.setWindowIcon(icon)
            active_win[0] = boot
            if not boot.exec():
                return 0
            chosen = boot.selected_root()
            if chosen != data_root:
                data_root = chosen
                cfg["data_dir"] = str(data_root)
                save_config(cfg)
                install_excepthook(data_root)

        ensure_engine_synced(data_root)
        win = MainWindow(cfg=cfg, data_root=data_root, start_worker=True)
        if not icon.isNull():
            win.setWindowIcon(icon)
        active_win[0] = win
        win.show()
        return app.exec()
    finally:
        guard.release()


if __name__ == "__main__":
    raise SystemExit(main())
