"""FF14 幻化装备识别器主窗口：双栏布局、粘贴/拖拽/选图、槽位切换、Top-3 卡片与自动更新。"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .config import load_config
from .result_cards import (
    SLOT_TITLES,
    DropImageLabel,
    build_candidate_card,
    build_notice_card,
    open_local_file,
)
from .setup_dialog import SetupDialog
from .update_controller import UpdateController
from .version import APP_NAME, APP_VERSION, TOPUP_URL, app_root, bundle_dir, local_index_version, resolve_data_root
from .worker_bridge import WorkerBridge

SLOTS = [
    ("outfit", "◆ 整套识别"),
    ("head", "头部"),
    ("body", "上衣"),
    ("hands", "手部"),
    ("legs", "下装"),
    ("feet", "鞋靴"),
]


class MainWindow(QMainWindow):
    """独立桌面客户端主窗口。"""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        data_root: Path | None = None,
        start_worker: bool = True,
    ) -> None:
        super().__init__()
        self._cfg: dict[str, Any] = cfg if cfg is not None else load_config()
        self._root = data_root if data_root is not None else resolve_data_root(self._cfg)
        self._index_version = local_index_version(self._root)
        self._current_image = ""
        self._current_slot = "outfit"
        self._busy = False
        self._worker = WorkerBridge(self._root, self)
        self._worker.status_changed.connect(self._on_worker_status)
        self._worker.engine_ready.connect(self._on_engine_ready)
        self._worker.result_ready.connect(self._on_result_ready)
        self._worker.error_occurred.connect(self._on_worker_error)

        self._updater = UpdateController(self, self._root, APP_VERSION)
        self._updater.update_available.connect(self._on_update_available)
        self._updater.status_hint.connect(self._on_update_status_hint)
        self._updater.index_updated.connect(self._on_index_updated)
        self._updater.before_app_restart.connect(self._worker.stop)

        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1120, 740)
        self.setMinimumSize(940, 620)
        self._build_ui()
        QShortcut(QKeySequence("Ctrl+V"), self, self._paste_clipboard_image)
        if start_worker:
            self._worker.start()
            QTimer.singleShot(1500, self._silent_check_update)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_top_bar())

        body = QHBoxLayout()
        body.setContentsMargins(16, 14, 16, 16)
        body.setSpacing(16)
        body.addWidget(self._build_left_panel(), 5)
        body.addWidget(self._build_right_panel(), 7)
        outer.addLayout(body, 1)

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 8, 14, 8)
        row.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setObjectName("BrandIcon")
        icon_lbl.setFixedSize(28, 28)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for p in (
            app_root() / "app_icon.png",
            self._root / "app_icon.png",
            bundle_dir() / "app_icon.png",
            Path(__file__).resolve().parent / "assets" / "app_icon.png",
        ):
            if p.is_file():
                pix = QPixmap(str(p))
                if not pix.isNull():
                    icon_lbl.setPixmap(pix.scaled(26, 26, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                    break

        title = QLabel(APP_NAME)
        title.setObjectName("AppTitle")
        self.version_lbl = QLabel(f"应用 v{APP_VERSION} · 索引 {self._index_version}")
        self.version_lbl.setObjectName("VersionBadge")
        self.status_pill = QLabel("引擎准备中...")
        self.status_pill.setObjectName("StatusPill")

        self.update_btn = QPushButton("检查更新")
        self.update_btn.clicked.connect(self._on_check_update)
        settings_btn = QPushButton("接口设置")
        settings_btn.clicked.connect(self._on_open_settings)
        topup_btn = QPushButton("充值入口")
        topup_btn.setObjectName("LinkBtn")
        topup_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(TOPUP_URL)))

        if icon_lbl.pixmap() and not icon_lbl.pixmap().isNull():
            row.addWidget(icon_lbl)
        row.addWidget(title)
        row.addWidget(self.version_lbl)
        row.addStretch(1)
        row.addWidget(self.status_pill)
        row.addWidget(topup_btn)
        row.addWidget(self.update_btn)
        row.addWidget(settings_btn)
        return bar

    def _build_left_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("PanelCard")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        lbl = QLabel("◆ 1. 导入幻化截图")
        lbl.setObjectName("CardTitle")
        lay.addWidget(lbl)

        self.drop_zone = DropImageLabel()
        self.drop_zone.image_dropped.connect(self._set_image_path)
        lay.addWidget(self.drop_zone, 1)

        img_btns = QHBoxLayout()
        pick_btn = QPushButton("选择图片...")
        pick_btn.clicked.connect(self._on_pick_image)
        paste_btn = QPushButton("粘贴剪贴板 (Ctrl+V)")
        paste_btn.clicked.connect(self._paste_clipboard_image)
        img_btns.addWidget(pick_btn)
        img_btns.addWidget(paste_btn)
        lay.addLayout(img_btns)

        slot_title = QLabel("◆ 2. 选择鉴定部位")
        slot_title.setObjectName("CardTitle")
        lay.addWidget(slot_title)

        slot_row1 = QHBoxLayout()
        slot_row2 = QHBoxLayout()
        self._slot_group = QButtonGroup(self)
        self._slot_group.setExclusive(True)
        for idx, (code, label) in enumerate(SLOTS):
            btn = QPushButton(label)
            btn.setObjectName("SlotBtn")
            btn.setCheckable(True)
            if code == "outfit":
                btn.setChecked(True)
            btn.clicked.connect(lambda _checked, c=code: self._on_slot_selected(c))
            self._slot_group.addButton(btn)
            (slot_row1 if idx < 3 else slot_row2).addWidget(btn)
        lay.addLayout(slot_row1)
        lay.addLayout(slot_row2)

        self.run_btn = QPushButton("◆ 开始鉴定")
        self.run_btn.setObjectName("PrimaryBtn")
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._on_run_clicked)
        lay.addWidget(self.run_btn)
        return panel

    def _build_right_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("PanelCard")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        head_row = QHBoxLayout()
        res_title = QLabel("◆ 3. 幻化鉴定结果")
        res_title.setObjectName("CardTitle")
        self.elapsed_lbl = QLabel("")
        self.elapsed_lbl.setObjectName("MutedText")
        self.open_cmp_btn = QPushButton("打开对比图")
        self.open_cmp_btn.setEnabled(False)
        self.open_cmp_btn.clicked.connect(lambda: open_local_file(self._last_cmp_image))
        self._last_cmp_image = ""
        head_row.addWidget(res_title)
        head_row.addWidget(self.elapsed_lbl)
        head_row.addStretch(1)
        head_row.addWidget(self.open_cmp_btn)
        lay.addLayout(head_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._results_host = QWidget()
        self._results_layout = QVBoxLayout(self._results_host)
        self._results_layout.setContentsMargins(2, 2, 6, 2)
        self._results_layout.setSpacing(10)
        self._results_layout.addWidget(
            build_notice_card("等待鉴定", "拖入或粘贴 FF14 角色截图，选择部位后点击「◆ 开始鉴定」。\n本地特征模型纯 CPU 离线运行，仅描述与精排阶段调用您配置的云端 VLM API。")
        )
        self._results_layout.addStretch(1)
        scroll.setWidget(self._results_host)
        lay.addWidget(scroll, 1)
        return panel

    def _set_status(self, text: str, state: str = "normal") -> None:
        self.status_pill.setText(text)
        self.status_pill.setProperty("state", state)
        self.status_pill.style().polish(self.status_pill)

    def _refresh_run_btn(self) -> None:
        ready = self._worker.is_ready()
        self.run_btn.setEnabled(bool(ready and self._current_image and not self._busy))

    def _on_worker_status(self, msg: str) -> None:
        self._set_status(msg, "busy")

    def _on_engine_ready(self, idx_ver: str) -> None:
        if idx_ver:
            self._index_version = idx_ver
            self.version_lbl.setText(f"应用 v{APP_VERSION} · 索引 {self._index_version}")
        self._set_status("引擎就绪（纯离线 CPU）", "ready")
        self._refresh_run_btn()

    def _on_worker_error(self, msg: str, fatal: bool) -> None:
        self._busy = False
        self._set_status("引擎异常" if fatal else "识别失败", "error")
        self._refresh_run_btn()
        self._clear_results()
        self._results_layout.addWidget(build_notice_card("处理失败", msg))
        self._results_layout.addStretch(1)

    def _on_pick_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择游戏截图", "", "图片文件 (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if path:
            self._set_image_path(path)

    def _paste_clipboard_image(self) -> None:
        cb = QApplication.clipboard()
        mime = cb.mimeData()
        if mime and mime.hasUrls():
            for url in mime.urls():
                local = url.toLocalFile()
                if local and Path(local).is_file():
                    self._set_image_path(local)
                    return
        img = cb.image()
        if img.isNull():
            return
        cache_dir = Path(tempfile.gettempdir()) / "ff14_glamour_paste"
        cache_dir.mkdir(parents=True, exist_ok=True)
        out = cache_dir / f"paste_{int(time.time() * 1000)}.png"
        if img.save(str(out), "PNG"):
            self._set_image_path(str(out))

    def _set_image_path(self, path: str) -> None:
        if self.drop_zone.show_image(path):
            self._current_image = path
            self._refresh_run_btn()

    def _on_slot_selected(self, slot: str) -> None:
        self._current_slot = slot

    def _on_run_clicked(self) -> None:
        if not self._current_image or self._busy:
            return
        self._busy = True
        self._refresh_run_btn()
        self._set_status(f"正在识别 {self._current_slot.upper()}...", "busy")
        self.open_cmp_btn.setEnabled(False)
        req_id = self._worker.send_recognize(self._current_image, self._current_slot, self._cfg)
        if not req_id:
            self._busy = False
            self._refresh_run_btn()

    def _clear_results(self) -> None:
        while self._results_layout.count():
            item = self._results_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _on_result_ready(self, _req_id: str, data: dict[str, Any]) -> None:
        self._busy = False
        self._refresh_run_btn()
        self._set_status("引擎就绪（纯离线 CPU）", "ready")
        self._clear_results()
        if not data.get("ok"):
            self._results_layout.addWidget(build_notice_card("识别失败", str(data.get("error") or "未知错误")))
            self._results_layout.addStretch(1)
            return

        elapsed = data.get("elapsed_sec")
        self.elapsed_lbl.setText(f"耗时 {elapsed}s" if elapsed is not None else "")
        cmp_img = str(data.get("comparison_image") or "")
        self._last_cmp_image = cmp_img if cmp_img and Path(cmp_img).is_file() else ""
        self.open_cmp_btn.setEnabled(bool(self._last_cmp_image))
        self.open_cmp_btn.setText("打开总览图" if data.get("slot") == "outfit" else "打开对比图")

        index_root = self._root / "data" / "gear_index"
        if data.get("slot") == "outfit":
            self._render_outfit(data, index_root)
        else:
            self._render_single(data, index_root)
        self._results_layout.addStretch(1)

    def _render_single(self, data: dict[str, Any], index_root: Path) -> None:
        slot = str(data.get("slot") or "body")
        if data.get("occluded") or not (data.get("top3") or []):
            msg = str(data.get("message") or data.get("hard_to_identify_reason") or "画面信息不足或被遮挡，无法可靠辨识。")
            self._results_layout.addWidget(build_notice_card(f"{SLOT_TITLES.get(slot, slot)} · 暂无法可靠判断", msg))
            return
        for item in data.get("top3") or []:
            self._results_layout.addWidget(build_candidate_card(item, index_root, slot))

    def _render_outfit(self, data: dict[str, Any], index_root: Path) -> None:
        conflicts = data.get("conflicts") or []
        if conflicts:
            lines = "\n".join(f"• {c.get('rule', '')}: {c.get('hint', '')}" for c in conflicts)
            self._results_layout.addWidget(build_notice_card("EQP 物理占位提示", lines))
        slots_map = data.get("slots") or {}
        for slot in ("head", "body", "hands", "legs", "feet"):
            res = slots_map.get(slot) or {}
            title = SLOT_TITLES[slot]
            top3 = res.get("top3") or []
            if res.get("occluded") or not top3:
                msg = str(res.get("message") or res.get("hard_to_identify_reason") or "遮挡 / 未识别")
                self._results_layout.addWidget(build_notice_card(f"{title} · 跳过", msg))
            else:
                self._results_layout.addWidget(build_candidate_card(top3[0], index_root, slot, prefix=f"[{title}] "))

    def _on_open_settings(self) -> None:
        dlg = SetupDialog(self._cfg, parent=self, first_run=False)
        if dlg.exec():
            self._cfg = dlg.result_config()

    def _silent_check_update(self) -> None:
        self._updater.check(str(self._cfg.get("update_url") or ""), self._index_version, silent=True)

    def _on_check_update(self) -> None:
        self._updater.check(str(self._cfg.get("update_url") or ""), self._index_version, silent=False)

    def _on_update_available(self, _summary: str) -> None:
        self.update_btn.setText("发现新版 !")
        self.update_btn.setObjectName("UpdateReadyBtn")
        self.update_btn.style().unpolish(self.update_btn)
        self.update_btn.style().polish(self.update_btn)

    def _on_update_status_hint(self, text: str, state: str) -> None:
        if state == "restore":
            ready = self._worker.is_ready()
            self._set_status("引擎就绪（纯离线 CPU）" if ready else "引擎准备中...", "ready" if ready else "normal")
        else:
            self._set_status(text, state)

    def _on_index_updated(self) -> None:
        self._index_version = local_index_version(self._root)
        self.version_lbl.setText(f"应用 v{APP_VERSION} · 索引 {self._index_version}")
        self.update_btn.setText("检查更新")
        self.update_btn.setObjectName("")
        self.update_btn.style().unpolish(self.update_btn)
        self.update_btn.style().polish(self.update_btn)
        self._worker.restart()

    def closeEvent(self, event: Any) -> None:
        self._worker.stop()
        super().closeEvent(event)
