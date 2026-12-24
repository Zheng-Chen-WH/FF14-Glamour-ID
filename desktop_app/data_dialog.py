"""本地数据与卸载管理弹窗：展示磁盘占用、打开目录/报错日志、清理缓存与彻底清理数据卸载。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .config import config_dir
from .maintenance import (
    calc_storage_usage,
    clear_all_caches,
    format_bytes,
    log_file_path,
    uninstall_local_data,
)
from .version import APP_NAME, EXE_NAME, GITHUB_REPO_URL


def _open_path(path: Path) -> bool:
    if not path.exists():
        return False
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
        return True
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class DataManagerDialog(QDialog):
    """管理本地离线资源、临时缓存、报错日志及卸载前清理。"""

    def __init__(
        self,
        data_root: Path,
        on_before_uninstall: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._root = Path(data_root)
        self._cfg_dir = config_dir()
        self._on_before_uninstall = on_before_uninstall
        self.uninstalled = False

        self.setWindowTitle("数据与卸载")
        self.setMinimumWidth(520)
        self.setModal(True)
        self._build_ui()
        self.refresh_usage()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 18)
        lay.setSpacing(12)

        title = QLabel("本地数据与卸载")
        title.setObjectName("AppTitle")
        lay.addWidget(title)

        sub = QLabel(f"{APP_NAME} 为绿色单文件程序，不写注册表也不创建开始菜单项；所有离线模型与索引都保存在下方目录中。")
        sub.setObjectName("MutedText")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        path_card = QFrame()
        path_card.setObjectName("PanelCard")
        pl = QVBoxLayout(path_card)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(6)

        dir_t = QLabel("离线数据目录")
        dir_t.setObjectName("MutedText")
        self.dir_lbl = QLabel(str(self._root))
        self.dir_lbl.setObjectName("GoldHint")
        self.dir_lbl.setWordWrap(True)
        self.dir_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        cfg_t = QLabel(f"配置文件：{self._cfg_dir / 'config.json'}")
        cfg_t.setObjectName("MutedText")
        cfg_t.setWordWrap(True)
        cfg_t.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        pl.addWidget(dir_t)
        pl.addWidget(self.dir_lbl)
        pl.addWidget(cfg_t)
        lay.addWidget(path_card)

        usage_card = QFrame()
        usage_card.setObjectName("PanelCard")
        ul = QVBoxLayout(usage_card)
        ul.setContentsMargins(14, 12, 14, 12)
        ul.setSpacing(6)

        self.usage_labels: dict[str, QLabel] = {}
        rows = (
            ("rt_models", "运行环境与模型（runtime + models + engine）"),
            ("index", "五部位装备索引库（data/gear_index）"),
            ("cache", "临时缓存与日志（自动保留最近 50 份）"),
            ("total", "合计占用空间"),
        )
        for key, label in rows:
            row = QHBoxLayout()
            k_lbl = QLabel(label)
            k_lbl.setObjectName("RowTitle" if key == "total" else "MutedText")
            v_lbl = QLabel("计算中...")
            v_lbl.setObjectName("GoldHint" if key == "total" else "RowTitle")
            v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(k_lbl, 1)
            row.addWidget(v_lbl)
            ul.addLayout(row)
            self.usage_labels[key] = v_lbl
        lay.addWidget(usage_card)

        util_row = QHBoxLayout()
        util_row.setSpacing(8)
        self.open_dir_btn = QPushButton("打开数据目录")
        self.open_dir_btn.setObjectName("SubtleActionBtn")
        self.open_dir_btn.clicked.connect(self._on_open_dir)
        self.open_log_btn = QPushButton("打开报错日志")
        self.open_log_btn.setObjectName("SubtleActionBtn")
        self.open_log_btn.clicked.connect(self._on_open_log)
        self.clear_cache_btn = QPushButton("清理缓存")
        self.clear_cache_btn.setObjectName("SubtleActionBtn")
        self.clear_cache_btn.clicked.connect(self._on_clear_cache)
        self.repo_btn = QPushButton("项目主页 / 反馈")
        self.repo_btn.setObjectName("SubtleActionBtn")
        self.repo_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(GITHUB_REPO_URL)))
        for b in (self.open_dir_btn, self.open_log_btn, self.clear_cache_btn, self.repo_btn):
            util_row.addWidget(b)
        lay.addLayout(util_row)

        self.hint_lbl = QLabel("")
        self.hint_lbl.setObjectName("MutedText")
        self.hint_lbl.setWordWrap(True)
        lay.addWidget(self.hint_lbl)

        sep = QFrame()
        sep.setObjectName("SideSep")
        sep.setFixedHeight(1)
        lay.addSpacing(2)
        lay.addWidget(sep)

        un_tip = QLabel(f"卸载说明：点击下方按钮清空本地模型、索引、缓存与配置文件后，直接删除桌面的 {EXE_NAME} 即可彻底卸载。")
        un_tip.setObjectName("MutedText")
        un_tip.setWordWrap(True)
        lay.addWidget(un_tip)

        foot = QHBoxLayout()
        self.uninstall_btn = QPushButton("清空全部本地数据（卸载）")
        self.uninstall_btn.setObjectName("DangerBtn")
        self.uninstall_btn.clicked.connect(self._on_uninstall)
        close_btn = QPushButton("关闭")
        close_btn.setObjectName("SubtleActionBtn")
        close_btn.clicked.connect(self.reject)
        foot.addWidget(self.uninstall_btn)
        foot.addStretch(1)
        foot.addWidget(close_btn)
        lay.addLayout(foot)

    def refresh_usage(self) -> dict[str, int]:
        usage = calc_storage_usage(self._root, cfg_dir=self._cfg_dir)
        self.usage_labels["rt_models"].setText(format_bytes(usage["runtime"] + usage["models"] + usage["engine"]))
        self.usage_labels["index"].setText(format_bytes(usage["index"]))
        self.usage_labels["cache"].setText(format_bytes(usage["cache"]))
        self.usage_labels["total"].setText(format_bytes(usage["total"]))
        return usage

    def _on_open_dir(self) -> None:
        if not _open_path(self._root):
            QMessageBox.information(self, "目录不存在", f"尚未创建数据目录：{self._root}")

    def _on_open_log(self) -> None:
        lp = log_file_path(self._root)
        if not lp.is_file():
            QMessageBox.information(self, "暂无报错日志", f"当前没有生成报错日志文件。\n路径：{lp}")
            return
        _open_path(lp)

    def _on_clear_cache(self) -> None:
        cnt, freed = clear_all_caches(self._root)
        self.refresh_usage()
        self.hint_lbl.setText(f"已清理 {cnt} 个缓存项，释放 {format_bytes(freed)}（保留报错日志）。")

    def _on_uninstall(self) -> None:
        usage = self.refresh_usage()
        msg = (
            f"将永久删除以下本地数据（共约 {format_bytes(usage['total'])}）：\n"
            f"• 运行环境与模型（runtime / models / engine）\n"
            f"• 装备特征索引库（data/gear_index）\n"
            f"• 全部临时缓存、日志与 config.json（含已保存的 API Key）\n\n"
            f"不会删除 {EXE_NAME} 本体或其他无关文件。确认继续？"
        )
        ans = QMessageBox.warning(
            self,
            "确认清空全部本地数据",
            msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        if self._on_before_uninstall is not None:
            self._on_before_uninstall()
        res = uninstall_local_data(self._root, cfg_dir=self._cfg_dir)
        freed_txt = format_bytes(int(res.get("freed_bytes") or 0))
        errs = res.get("errors") or []
        if errs:
            QMessageBox.warning(
                self,
                "部分文件未能删除",
                f"已释放约 {freed_txt}，但有 {len(errs)} 项因占用或权限未删：\n"
                + "\n".join(str(e) for e in errs[:5])
                + f"\n\n退出程序后可手动删除目录，并删除 {EXE_NAME} 完成卸载。",
            )
        else:
            QMessageBox.information(
                self,
                "本地数据已清空",
                f"已释放约 {freed_txt}，软件配置与离线资源均已清理。\n现在退出程序后，直接删除 {EXE_NAME} 即可完成卸载。",
            )
        self.uninstalled = True
        self.accept()
