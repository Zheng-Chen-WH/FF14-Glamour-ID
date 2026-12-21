"""识别结果卡片组件与拖拽图片预览区。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

SLOT_TITLES = {
    "head": "头部 HEAD",
    "body": "上衣 BODY",
    "hands": "手部 HANDS",
    "legs": "下装 LEGS",
    "feet": "鞋靴 FEET",
}


class DropImageLabel(QLabel):
    """支持拖拽图片文件进入并即时预览的画框控件。"""

    image_dropped = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAcceptDrops(True)
        self.setWordWrap(True)
        self._pixmap: QPixmap | None = None
        self.reset_hint()

    def reset_hint(self) -> None:
        self._pixmap = None
        self.clear()
        self.setText("拖拽角色截图到这里\n\n或按 Ctrl+V 粘贴剪贴板图片\n也可点击下方按钮选择文件")

    def show_image(self, path: str) -> bool:
        pix = QPixmap(path)
        if pix.isNull():
            return False
        self._pixmap = pix
        self._refresh_scaled()
        return True

    def _refresh_scaled(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        target = self.size()
        if target.width() < 20 or target.height() < 20:
            return
        scaled = self._pixmap.scaled(
            max(160, target.width() - 20),
            max(160, target.height() - 20),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._refresh_scaled()

    def _extract_image_path(self, mime: Any) -> str:
        if not mime or not mime.hasUrls():
            return ""
        for url in mime.urls():
            local = url.toLocalFile()
            if local and Path(local).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                return local
        return ""

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._extract_image_path(event.mimeData()):
            self.setProperty("dragOver", True)
            self.style().polish(self)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self.setProperty("dragOver", False)
        self.style().polish(self)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setProperty("dragOver", False)
        self.style().polish(self)
        path = self._extract_image_path(event.mimeData())
        if path:
            self.image_dropped.emit(path)
            event.acceptProposedAction()
        else:
            event.ignore()


def open_local_file(path_str: str) -> None:
    """用系统默认程序打开对比图/总览图。"""
    p = Path(path_str)
    if p.is_file() and os.name == "nt":
        os.startfile(str(p))  # type: ignore[attr-defined]


def _make_thumb(path: Path, size: int = 86) -> QLabel:
    lbl = QLabel()
    lbl.setObjectName("ThumbLabel")
    lbl.setFixedSize(size, size)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    if path.is_file():
        pix = QPixmap(str(path))
        if not pix.isNull():
            lbl.setPixmap(pix.scaled(
                size - 6, size - 6,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            return lbl
    lbl.setText("无图")
    lbl.setProperty("class", "muted")
    return lbl


def build_candidate_card(item: dict[str, Any], index_root: Path, slot: str, prefix: str = "") -> QFrame:
    """构建单个候选装备展示卡片（缩略图、名称、染色属性、理由、复制名称）。"""
    card = QFrame()
    card.setObjectName("ResultCard")
    rank = int(item.get("rank") or 1)
    card.setProperty("rank", str(rank))

    row = QHBoxLayout(card)
    row.setContentsMargins(12, 10, 12, 10)
    row.setSpacing(12)

    vid = str(item.get("variant_id") or "")
    thumb_path = index_root / slot / "front_crops" / f"{vid}.jpg"
    row.addWidget(_make_thumb(thumb_path, 86))

    info = QVBoxLayout()
    info.setSpacing(4)
    name = str(item.get("name") or "未知装备")
    title = QLabel(f"{prefix}#{rank}  {name}")
    title.setObjectName("CardTitle")
    title.setWordWrap(True)
    info.addWidget(title)

    dye_txt = f"可染色（{item.get('max_dye_count', 1)} 槽）" if item.get("dyeable") else "不可染色"
    meta_lbl = QLabel(f"{dye_txt}  ·  RRF {float(item.get('rrf_score') or 0.0):.3f}")
    meta_lbl.setObjectName("GoldHint" if rank == 1 else "MutedText")
    info.addWidget(meta_lbl)

    reason = str(item.get("reason") or "").strip()
    if reason:
        r_lbl = QLabel(reason)
        r_lbl.setWordWrap(True)
        r_lbl.setObjectName("MutedText")
        info.addWidget(r_lbl)
    row.addLayout(info, 1)

    copy_btn = QPushButton("复制名称")
    copy_btn.setFixedWidth(84)
    copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(name))
    row.addWidget(copy_btn, 0, Qt.AlignmentFlag.AlignTop)
    return card


def build_notice_card(title_text: str, detail_text: str) -> QFrame:
    """构建遮挡/冲突/提示信息卡片。"""
    card = QFrame()
    card.setObjectName("ResultCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(4)
    t = QLabel(title_text)
    t.setObjectName("CardTitle")
    d = QLabel(detail_text)
    d.setObjectName("MutedText")
    d.setWordWrap(True)
    lay.addWidget(t)
    lay.addWidget(d)
    return card
