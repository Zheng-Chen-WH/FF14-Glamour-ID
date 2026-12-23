"""识别结果卡片组件、状态标签胶囊、同模紧凑行与拖拽图片预览区。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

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
    "head": "头部",
    "body": "上衣",
    "hands": "手部",
    "legs": "下装",
    "feet": "鞋靴",
}
GENDER_LABELS = {"male": "限男性", "female": "限女性"}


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


def _make_thumb(path: Path, size: int = 84) -> QLabel:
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
    lbl.setObjectName("MutedText")
    return lbl


def _make_tag(text: str, tone: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("StatusTag")
    lbl.setProperty("tone", tone)
    return lbl


def build_status_tag_row(item: dict[str, Any]) -> QHBoxLayout:
    """构建「可制作/不可制作 · 可交易/不可交易 · 可染色/不可染色」三枚胶囊标签行。"""
    row = QHBoxLayout()
    row.setContentsMargins(0, 2, 0, 2)
    row.setSpacing(6)
    craftable = bool(item.get("craftable"))
    marketable = bool(item.get("marketable"))
    dye_cnt = int(item.get("dye_count") or item.get("max_dye_count") or 0)
    dyeable = bool(item.get("dyeable")) or dye_cnt > 0
    row.addWidget(_make_tag("可制作" if craftable else "不可制作", "ok" if craftable else "off"))
    row.addWidget(_make_tag("可交易" if marketable else "不可交易", "ok" if marketable else "off"))
    if dyeable:
        dye_txt = f"可染色({dye_cnt}槽)" if dye_cnt > 0 else "可染色"
        row.addWidget(_make_tag(dye_txt, "dye"))
    else:
        row.addWidget(_make_tag("不可染色", "off"))
    g_label = GENDER_LABELS.get(str(item.get("gender_lock") or "").lower(), "")
    if g_label:
        row.addWidget(_make_tag(g_label, "warn"))
    row.addStretch(1)
    return row


def build_candidate_card(
    item: dict[str, Any],
    index_root: Path,
    slot: str,
    prefix: str = "",
    on_find_similar: Callable[[str, dict[str, Any]], None] | None = None,
    extra_meta: str = "",
    similar_label: str = "",
    show_rank: bool = True,
) -> QFrame:
    """构建单个装备卡片（缩略图、名称、三状态标签、描述、找同模与复制名称）。"""
    card = QFrame()
    card.setObjectName("ResultCard")
    rank = int(item.get("rank") or 0) if show_rank else 0
    card.setProperty("rank", str(rank) if rank == 1 else "0")

    row = QHBoxLayout(card)
    row.setContentsMargins(14, 12, 14, 12)
    row.setSpacing(14)

    vid = str(item.get("variant_id") or "")
    thumb_path = index_root / slot / "front_crops" / f"{vid}.jpg"
    row.addWidget(_make_thumb(thumb_path, 84))

    info = QVBoxLayout()
    info.setSpacing(4)
    name = str(item.get("name") or "未知装备")
    title_str = f"{prefix}#{rank}  {name}" if rank > 0 else f"{prefix}{name}"
    title = QLabel(title_str)
    title.setObjectName("CardTitle")
    title.setWordWrap(True)
    info.addWidget(title)

    info.addLayout(build_status_tag_row(item))

    meta_parts: list[str] = []
    if extra_meta:
        meta_parts.append(extra_meta)
    elif item.get("rrf_score") is not None:
        meta_parts.append(f"RRF {float(item.get('rrf_score') or 0.0):.3f}")
    if item.get("group_marketable") and not item.get("marketable"):
        meta_parts.append("同模有可交易版")
    elif item.get("group_craftable") and not item.get("craftable"):
        meta_parts.append("同模有可制作版")
    if meta_parts:
        meta_lbl = QLabel("  ·  ".join(meta_parts))
        meta_lbl.setObjectName("GoldHint" if rank == 1 else "MutedText")
        info.addWidget(meta_lbl)

    desc = str(item.get("reason") or item.get("summary") or "").strip()
    if desc:
        d_lbl = QLabel(desc)
        d_lbl.setWordWrap(True)
        d_lbl.setObjectName("MutedText")
        info.addWidget(d_lbl)
    row.addLayout(info, 1)

    actions = QVBoxLayout()
    actions.setSpacing(6)
    actions.setAlignment(Qt.AlignmentFlag.AlignTop)
    if on_find_similar is not None:
        cnt = int(item.get("same_model_count") or 0)
        lbl_txt = similar_label or (f"找同模 ({cnt})" if cnt > 0 else "找同模")
        sim_btn = QPushButton(lbl_txt)
        sim_btn.setObjectName("SubtleActionBtn")
        sim_btn.setMinimumWidth(88)
        sim_btn.clicked.connect(lambda _checked=False, s=slot, it=dict(item): on_find_similar(s, it))
        actions.addWidget(sim_btn)
    copy_btn = QPushButton("复制名称")
    copy_btn.setObjectName("SubtleActionBtn")
    copy_btn.setMinimumWidth(88)
    copy_btn.clicked.connect(lambda _checked=False, n=name: QApplication.clipboard().setText(n))
    actions.addWidget(copy_btn)
    row.addLayout(actions)
    return card


def build_same_model_row(item: dict[str, Any]) -> QFrame:
    """构建真·同模换皮清单的紧凑行（装备名 + 三状态标签 + 复制按钮）。"""
    row_card = QFrame()
    row_card.setObjectName("SameModelRow")
    lay = QHBoxLayout(row_card)
    lay.setContentsMargins(12, 8, 12, 8)
    lay.setSpacing(10)

    name = str(item.get("name") or "未知装备")
    name_lbl = QLabel(name)
    name_lbl.setObjectName("RowTitle")
    lay.addWidget(name_lbl, 2)

    tags_wrap = QWidget()
    tags_wrap.setStyleSheet("background: transparent;")
    tags_lay = build_status_tag_row(item)
    tags_lay.setContentsMargins(0, 0, 0, 0)
    tags_wrap.setLayout(tags_lay)
    lay.addWidget(tags_wrap, 2)

    copy_btn = QPushButton("复制")
    copy_btn.setObjectName("SubtleActionBtn")
    copy_btn.setFixedWidth(58)
    copy_btn.clicked.connect(lambda _checked=False, n=name: QApplication.clipboard().setText(n))
    lay.addWidget(copy_btn)
    return row_card


def build_notice_card(title_text: str, detail_text: str) -> QFrame:
    """构建遮挡/冲突/提示信息卡片。"""
    card = QFrame()
    card.setObjectName("ResultCard")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(4)
    t = QLabel(title_text)
    t.setObjectName("CardTitle")
    d = QLabel(detail_text)
    d.setObjectName("MutedText")
    d.setWordWrap(True)
    lay.addWidget(t)
    lay.addWidget(d)
    return card
