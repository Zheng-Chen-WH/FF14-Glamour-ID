"""首次启动资源初始化弹窗：从魔搭高速源按缺失分包下载并校验解压。"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .bootstrap import (
    ASSET_LABELS,
    download_dir,
    ensure_root_writable,
    fetch_bootstrap_manifest,
    install_bootstrap_asset,
    missing_assets,
)
from .updater import download_and_verify


def _fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


class BootstrapDialog(QDialog):
    """引导新用户完成一次性离线资源下载（下完即永久离线运行）。"""

    _manifest_ready = Signal(dict)
    _manifest_error = Signal(str)
    _item_state = Signal(str, str)
    _progress = Signal(str, int, int, int, int, float)
    _all_done = Signal()
    _failed = Signal(str)

    def __init__(
        self,
        root: Path,
        update_url: str,
        missing_keys: list[str],
        auto_fetch: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("首次初始化 — 下载本地离线资源")
        self.setMinimumWidth(600)
        self.setModal(True)
        self._root = root
        self._update_url = update_url
        self._missing = list(missing_keys)
        self._manifest: dict[str, Any] = {}
        self._rows: dict[str, tuple[QLabel, QLabel]] = {}
        self._running = False

        self._manifest_ready.connect(self._on_manifest_ready)
        self._manifest_error.connect(self._on_manifest_error)
        self._item_state.connect(self._on_item_state)
        self._progress.connect(self._on_progress)
        self._all_done.connect(self._on_all_done)
        self._failed.connect(self._on_failed)

        self._build_ui()
        if auto_fetch:
            self._fetch_manifest_async()

    def _build_ui(self) -> None:
        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(22, 20, 22, 18)
        root_lay.setSpacing(12)

        title = QLabel("检测到首次运行，需补齐离线推理资源")
        title.setObjectName("AppTitle")
        root_lay.addWidget(title)

        tip = QLabel("以下资源从魔搭社区（ModelScope）国内源高速下载并校验 SHA-256。\n全部完成后即可永久本地离线运行，本次仅下载缺失项。")
        tip.setObjectName("MutedText")
        tip.setWordWrap(True)
        root_lay.addWidget(tip)

        dir_box = QVBoxLayout()
        dir_box.setSpacing(4)
        dir_head = QHBoxLayout()
        dir_title = QLabel("离线数据目录：")
        dir_title.setObjectName("MutedText")
        self.change_dir_btn = QPushButton("更改目录...")
        self.change_dir_btn.clicked.connect(self._on_change_dir)
        dir_head.addWidget(dir_title)
        dir_head.addStretch(1)
        dir_head.addWidget(self.change_dir_btn)
        self.dir_lbl = QLabel(str(self._root))
        self.dir_lbl.setWordWrap(False)
        self.dir_lbl.setObjectName("GoldHint")
        dir_box.addLayout(dir_head)
        dir_box.addWidget(self.dir_lbl)
        root_lay.addLayout(dir_box)

        list_card = QFrame()
        list_card.setObjectName("PanelCard")
        card_lay = QVBoxLayout(list_card)
        card_lay.setContentsMargins(14, 12, 14, 12)
        card_lay.setSpacing(8)
        for key in self._missing:
            row = QHBoxLayout()
            name_lbl = QLabel(ASSET_LABELS.get(key, key))
            size_lbl = QLabel("计算中...")
            size_lbl.setObjectName("MutedText")
            state_lbl = QLabel("等待中")
            state_lbl.setObjectName("GoldHint")
            state_lbl.setFixedWidth(110)
            state_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(name_lbl, 1)
            row.addWidget(size_lbl)
            row.addWidget(state_lbl)
            card_lay.addLayout(row)
            self._rows[key] = (size_lbl, state_lbl)
        root_lay.addWidget(list_card)

        self.total_bar = QProgressBar()
        self.total_bar.setRange(0, 100)
        self.cur_bar = QProgressBar()
        self.cur_bar.setRange(0, 100)
        self.detail_lbl = QLabel("正在连接魔搭获取资源清单...")
        self.detail_lbl.setObjectName("MutedText")
        self.detail_lbl.setWordWrap(True)
        root_lay.addWidget(QLabel("总进度"))
        root_lay.addWidget(self.total_bar)
        root_lay.addWidget(QLabel("当前分包"))
        root_lay.addWidget(self.cur_bar)
        root_lay.addWidget(self.detail_lbl)

        btn_row = QHBoxLayout()
        self.quit_btn = QPushButton("退出")
        self.quit_btn.clicked.connect(self.reject)
        self.start_btn = QPushButton("开始下载")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._on_start_clicked)
        btn_row.addStretch(1)
        btn_row.addWidget(self.quit_btn)
        btn_row.addWidget(self.start_btn)
        root_lay.addLayout(btn_row)

    def _fetch_manifest_async(self) -> None:
        def run() -> None:
            try:
                data = fetch_bootstrap_manifest(self._update_url)
                self._manifest_ready.emit(data)
            except Exception as exc:  # noqa: BLE001
                self._manifest_error.emit(str(exc))

        threading.Thread(target=run, daemon=True).start()

    def selected_root(self) -> Path:
        """返回最终生效的离线数据目录（含用户自定义修改）。"""
        return self._root

    def _on_change_dir(self) -> None:
        if self._running:
            return
        picked = QFileDialog.getExistingDirectory(self, "选择离线数据存放目录（约需 2.7 GB 空间）", str(self._root))
        if not picked:
            return
        new_root = Path(picked)
        if new_root.name.lower() != "ff14glamourid" and not (new_root / "runtime").is_dir() and not (new_root / "models").is_dir():
            new_root = new_root / "FF14GlamourID"
        self._root = new_root
        self.dir_lbl.setText(str(self._root))
        cur_missing = set(missing_assets(self._root))
        for key, (_sz_lbl, st_lbl) in self._rows.items():
            st_lbl.setText("等待中" if key in cur_missing else "已存在")
        if self._manifest:
            self._on_manifest_ready(self._manifest)

    def _on_manifest_ready(self, data: dict[str, Any]) -> None:
        self._manifest = data
        boot = data.get("bootstrap") or {}
        cur_missing = set(missing_assets(self._root))
        total_bytes = 0
        for key in self._missing:
            info = boot.get(key) or {}
            sz = int(info.get("size_bytes") or 0)
            if key in cur_missing:
                total_bytes += sz
            if key in self._rows:
                self._rows[key][0].setText(_fmt_mb(sz) if sz > 0 else "未知大小")
                self._rows[key][1].setText("等待中" if key in cur_missing else "已存在")
        gb = total_bytes / (1024 ** 3)
        if not cur_missing:
            self.detail_lbl.setText("该目录已包含全部离线资源，点击「开始下载」即可直接进入。")
        else:
            self.detail_lbl.setText(f"清单已就绪，本次共需下载约 {gb:.2f} GB，点击「开始下载」继续。")
        self.start_btn.setEnabled(True)

    def _on_manifest_error(self, err: str) -> None:
        self.detail_lbl.setText(f"获取清单失败：{err}")
        self.start_btn.setText("重试获取清单")
        self.start_btn.setEnabled(True)

    def _on_item_state(self, key: str, state: str) -> None:
        if key in self._rows:
            self._rows[key][1].setText(state)

    def _on_progress(self, key: str, done: int, total: int, all_done: int, all_total: int, speed_mbs: float) -> None:
        if total > 0:
            self.cur_bar.setValue(min(100, int(done * 100 / total)))
        if all_total > 0:
            pct = min(99.9, all_done * 100.0 / all_total)
            self.total_bar.setValue(min(99, int(pct)))
            self.total_bar.setFormat(f"{_fmt_mb(all_done)} / {_fmt_mb(all_total)}（{pct:.1f}%）")
        self.detail_lbl.setText(
            f"正在并发下载 {ASSET_LABELS.get(key, key)}：{_fmt_mb(done)} / {_fmt_mb(total)}（{speed_mbs:.1f} MB/s）"
        )

    def _on_start_clicked(self) -> None:
        if not self._manifest:
            self.start_btn.setEnabled(False)
            self.detail_lbl.setText("正在重新获取资源清单...")
            self._fetch_manifest_async()
            return
        ok, err = ensure_root_writable(self._root)
        if not ok:
            QMessageBox.warning(self, "目录不可写", err)
            return
        if self._running:
            return
        self._running = True
        self.start_btn.setText("正在下载...")
        self.start_btn.setEnabled(False)
        self.quit_btn.setEnabled(False)
        self.change_dir_btn.setEnabled(False)
        threading.Thread(target=self._download_worker, daemon=True).start()

    def _download_worker(self) -> None:
        boot = self._manifest.get("bootstrap") or {}
        idx_ver = str((self._manifest.get("index") or {}).get("version") or "")
        remaining = [k for k in self._missing if k in set(missing_assets(self._root))]
        all_total = sum(int((boot.get(k) or {}).get("size_bytes") or 0) for k in remaining)
        completed_bytes = 0
        dl_root = download_dir(self._root)
        try:
            for key in remaining:
                pkg = boot.get(key)
                if not isinstance(pkg, dict) or not pkg.get("url"):
                    raise ValueError(f"远端清单缺少 {key} 分包下载地址。")
                self._item_state.emit(key, "下载中")
                pkg_total = int(pkg.get("size_bytes") or 0)
                zip_path = dl_root / f"{key}.zip"
                t0 = time.time()

                def on_prog(d: int, t: int, _k: str = key, _base: int = completed_bytes, _t0: float = t0) -> None:
                    dt = max(0.05, time.time() - _t0)
                    speed = (d / (1024 * 1024)) / dt
                    self._progress.emit(_k, d, t or pkg_total, _base + d, all_total, speed)

                download_and_verify(str(pkg["url"]), zip_path, str(pkg.get("sha256") or ""), on_progress=on_prog, timeout=900)
                self._item_state.emit(key, "解压安装中")
                install_bootstrap_asset(key, zip_path, self._root, index_version=idx_ver)
                zip_path.unlink(missing_ok=True)
                completed_bytes += pkg_total
                self._item_state.emit(key, "已完成")
            self._all_done.emit()
        except Exception as exc:  # noqa: BLE001
            self._failed.emit(str(exc))

    def _on_all_done(self) -> None:
        self._running = False
        self.total_bar.setValue(100)
        self.cur_bar.setValue(100)
        self.accept()

    def _on_failed(self, err: str) -> None:
        self._running = False
        self.detail_lbl.setText(f"初始化中断：{err}")
        self.start_btn.setText("继续重试（跳过已完成项）")
        self.start_btn.setEnabled(True)
        self.quit_btn.setEnabled(True)
        self.change_dir_btn.setEnabled(True)
