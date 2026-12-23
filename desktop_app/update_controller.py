"""自动更新控制器：封装静默/手动检查、下载进度条弹窗、索引热更新与程序重启。"""
from __future__ import annotations

import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog, QWidget

from .updater import (
    apply_index_update,
    check_updates,
    download_and_verify,
    extract_app_update,
    launch_app_updater,
)


def _is_update_disabled(url: str) -> bool:
    clean = str(url or "").strip().lower()
    return not clean or clean in {"off", "none"}


class UpdateController(QObject):
    """在后台线程执行检查与下载，通过 Qt 信号安全更新主窗口 UI。"""

    _checked = Signal(dict, bool)
    _progress = Signal(int, int)
    _index_ready = Signal(str, str)
    _finished = Signal(str, bool, str)

    update_available = Signal(str)
    status_hint = Signal(str, str)
    before_index_swap = Signal()
    index_updated = Signal(str)
    before_app_restart = Signal()

    def __init__(self, parent: QWidget, root: Path, app_version: str) -> None:
        super().__init__(parent)
        self._parent = parent
        self._root = root
        self._app_version = app_version
        self._local_index = ""
        self._progress_dlg: QProgressDialog | None = None
        self._busy = False
        self._checked.connect(self._on_checked)
        self._progress.connect(self._on_progress)
        self._index_ready.connect(self._on_index_ready)
        self._finished.connect(self._on_finished)

    def check(self, update_url: str, local_index: str, silent: bool = False) -> None:
        """检查远端 version.json；静默模式下失败或无更新不打扰用户。"""
        if self._busy:
            return
        self._local_index = local_index
        if _is_update_disabled(update_url):
            if not silent:
                QMessageBox.information(self._parent, "自动更新未启用", "当前自动更新未启用。")
            return
        if not silent:
            self.status_hint.emit("正在检查更新...", "busy")

        def run() -> None:
            info = check_updates(update_url.strip(), self._app_version, local_index)
            self._checked.emit(info, silent)

        threading.Thread(target=run, daemon=True).start()

    def _on_checked(self, info: dict[str, Any], silent: bool) -> None:
        if not silent:
            self.status_hint.emit("", "restore")
        if not info.get("ok"):
            if not silent:
                QMessageBox.warning(self._parent, "检查更新失败", "暂时无法连接更新服务器，请检查网络后重试。")
            return

        has_idx = bool(info.get("has_index_update"))
        has_app = bool(info.get("has_app_update"))
        if not has_idx and not has_app:
            if not silent:
                QMessageBox.information(self._parent, "已是最新版本", f"当前应用 v{self._app_version}、索引 {self._local_index} 均为最新。")
            return

        if has_app and has_idx:
            summary = f"v{info['app'].get('version')} + 索引"
        elif has_app:
            summary = f"v{info['app'].get('version')}"
        else:
            summary = f"索引 {info['index'].get('version')}"
        self.update_available.emit(summary)
        if silent:
            return
        notes = f"\n\n更新说明：{info['notes']}" if info.get("notes") else ""
        if has_idx:
            idx = info["index"]
            size_mb = int(idx.get("size_bytes") or 0) / (1024 * 1024)
            size_tip = f"（约 {size_mb:.1f} MB）" if size_mb > 0 else ""
            ans = QMessageBox.question(self._parent, "发现索引更新", f"发现新装备索引版本 {idx.get('version')}{size_tip}，是否立即下载并热更新？{notes}")
            if ans == QMessageBox.StandardButton.Yes:
                self._start_download("index", idx)
                return
        if has_app:
            app_i = info["app"]
            size_mb = int(app_i.get("size_bytes") or 0) / (1024 * 1024)
            size_tip = f"（约 {size_mb:.1f} MB）" if size_mb > 0 else ""
            ans = QMessageBox.question(self._parent, "发现程序更新", f"发现新应用版本 v{app_i.get('version')}{size_tip}，是否下载并重启更新？{notes}")
            if ans == QMessageBox.StandardButton.Yes:
                self._start_download("app", app_i)

    def _open_progress(self, title: str, label: str) -> None:
        dlg = QProgressDialog(label, None, 0, 100, self._parent)
        dlg.setWindowTitle(title)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumWidth(420)
        dlg.setValue(0)
        dlg.show()
        self._progress_dlg = dlg

    def _on_progress(self, done: int, total: int) -> None:
        dlg = self._progress_dlg
        if dlg is None:
            return
        done_mb = done / (1024 * 1024)
        if total > 0:
            pct = min(99, int(done * 100 / total))
            dlg.setRange(0, 100)
            dlg.setValue(pct)
            dlg.setLabelText(f"正在下载更新包：{done_mb:.1f} MB / {total / (1024 * 1024):.1f} MB（{pct}%）")
        else:
            dlg.setRange(0, 0)
            dlg.setLabelText(f"正在下载更新包：{done_mb:.1f} MB...")

    def _start_download(self, kind: str, pkg: dict[str, Any]) -> None:
        self._busy = True
        label = "装备索引更新" if kind == "index" else "应用程序更新"
        self.status_hint.emit(f"正在下载{label}...", "busy")
        self._open_progress(f"正在下载{label}", "正在连接魔搭更新源...")

        def run() -> None:
            try:
                tmp_zip = Path(tempfile.gettempdir()) / f"ff14_glamour_{kind}_update.zip"
                download_and_verify(
                    str(pkg["url"]),
                    tmp_zip,
                    str(pkg.get("sha256") or ""),
                    on_progress=lambda d, t: self._progress.emit(d, t),
                    timeout=300,
                )
                if kind == "index":
                    self._index_ready.emit(str(tmp_zip), str(pkg.get("version") or ""))
                else:
                    stage = Path(tempfile.gettempdir()) / "ff14_glamour_app_stage"
                    src_dir = extract_app_update(tmp_zip, stage)
                    self._finished.emit("app", True, str(src_dir))
            except Exception as exc:  # noqa: BLE001
                self._finished.emit(kind, False, f"更新失败：{exc}")

        threading.Thread(target=run, daemon=True).start()

    def _on_index_ready(self, zip_str: str, new_ver: str) -> None:
        self.before_index_swap.emit()
        try:
            apply_index_update(Path(zip_str), self._root / "data" / "gear_index", new_ver)
        except Exception as exc:  # noqa: BLE001
            self._finished.emit("index", False, f"索引切换失败：{exc}")
            return
        self._local_index = new_ver
        self._busy = False
        self._close_progress()
        self.index_updated.emit(new_ver)
        QMessageBox.information(self._parent, "索引更新完成", f"索引已更新至 {new_ver}，正在重启本地引擎。")

    def _close_progress(self) -> None:
        if self._progress_dlg is not None:
            self._progress_dlg.close()
            self._progress_dlg.deleteLater()
            self._progress_dlg = None

    def _on_finished(self, kind: str, ok: bool, payload: str) -> None:
        self._busy = False
        self._close_progress()
        if not ok:
            self.status_hint.emit("更新失败", "error")
            QMessageBox.warning(self._parent, "更新失败", payload)
            self.status_hint.emit("", "restore")
            return
        if kind == "index":
            self.index_updated.emit(self._local_index)
            QMessageBox.information(self._parent, "索引更新完成", payload)
            return
        try:
            self.before_app_restart.emit()
            launch_app_updater(self._root, Path(payload), Path(sys.executable))
            QApplication.quit()
        except Exception as exc:  # noqa: BLE001
            self.status_hint.emit("", "restore")
            QMessageBox.warning(self._parent, "启动更新器失败", str(exc))
