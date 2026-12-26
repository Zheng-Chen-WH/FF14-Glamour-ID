"""识别结果卡片组件、状态标签胶囊、同模紧凑行与拖拽图片预览区。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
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


class _PreviewCanvas(QLabel):
    """可随窗口缩放的素模大图画布，双击关闭预览。"""

    double_clicked = Signal()

    def __init__(self, image_path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PreviewImageCanvas")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(280, 320)
        self._pixmap = QPixmap(str(image_path))
        self._refresh_scaled()

    def has_image(self) -> bool:
        return not self._pixmap.isNull()

    def _refresh_scaled(self) -> None:
        if self._pixmap.isNull():
            return
        target = self.size()
        if target.width() < 20 or target.height() < 20:
            return
        scaled = self._pixmap.scaled(
            max(64, target.width() - 16),
            max(64, target.height() - 16),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._refresh_scaled()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            self.double_clicked.emit()
            return
        super().mouseDoubleClickEvent(event)


class ImagePreviewDialog(QDialog):
    """渲染素模大图预览弹窗。"""

    def __init__(self, image_path: Path, title: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image_path = Path(image_path)
        self.setWindowTitle(title or "素模大图预览")
        self.resize(520, 680)
        self.setMinimumSize(360, 440)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(8)
        title_lbl = QLabel(title or self._image_path.name)
        title_lbl.setObjectName("CardTitle")
        title_lbl.setWordWrap(True)
        open_btn = QPushButton("系统查看器打开")
        open_btn.setObjectName("SubtleActionBtn")
        open_btn.clicked.connect(lambda: open_local_file(str(self._image_path)))
        close_btn = QPushButton("关闭")
        close_btn.setObjectName("SubtleActionBtn")
        close_btn.clicked.connect(self.accept)
        top.addWidget(title_lbl, 1)
        top.addWidget(open_btn)
        top.addWidget(close_btn)
        lay.addLayout(top)

        self.canvas = _PreviewCanvas(self._image_path, self)
        self.canvas.double_clicked.connect(self.accept)
        lay.addWidget(self.canvas, 1)

        hint = QLabel("双击图片或按 Esc 关闭 · 拖动窗口边缘可缩放")
        hint.setObjectName("MutedText")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(hint)
        self._position_beside_parent()

    def _position_beside_parent(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        win = parent.window()
        if win is None or win.width() < 800:
            return
        pgeo = win.frameGeometry()
        right_start = pgeo.x() + int(pgeo.width() * 0.42)
        right_w = int(pgeo.width() * 0.58)
        target_x = right_start + (right_w - self.width()) // 2
        target_y = pgeo.y() + (pgeo.height() - self.height()) // 2
        screen = win.screen() or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_x = max(avail.x(), min(target_x, avail.right() - self.width() + 1))
            target_y = max(avail.y(), min(target_y, avail.bottom() - self.height() + 1))
        self.move(target_x, target_y)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.canvas._refresh_scaled()


def show_image_preview(image_path: Path, title: str = "", parent: QWidget | None = None) -> bool:
    """打开渲染素模大图预览弹窗。"""
    p = Path(image_path)
    if not p.is_file() or QPixmap(str(p)).isNull():
        return False
    dlg = ImagePreviewDialog(p, title=title, parent=parent)
    dlg.exec()
    return True


class ClickableThumbLabel(QLabel):
    """支持单击查看大图且隔离左键事件冒泡的缩略图标签。"""

    def __init__(
        self,
        path: Path,
        size: int = 84,
        preview_title: str = "",
        on_preview: Callable[[Path, str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._image_path = Path(path)
        self._preview_title = preview_title
        self._on_preview = on_preview
        self._has_image = False
        self._press_pos: QPoint | None = None

        self.setObjectName("ThumbLabel")
        self.setFixedSize(size, size)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if self._image_path.is_file():
            pix = QPixmap(str(self._image_path))
            if not pix.isNull():
                self.setPixmap(pix.scaled(
                    size - 6, size - 6,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                ))
                self._has_image = True
                self.setProperty("zoomable", "true")
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.setToolTip("点击查看大图")
                return
        self.setText("无图")
        self.setObjectName("MutedText")

    def has_image(self) -> bool:
        return self._has_image

    def open_preview(self) -> bool:
        if not self._has_image:
            return False
        if self._on_preview is not None:
            self._on_preview(self._image_path, self._preview_title)
            return True
        return show_image_preview(self._image_path, self._preview_title, self.window())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._has_image and event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position().toPoint()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._has_image and event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            valid = (
                self._press_pos is not None
                and (pos - self._press_pos).manhattanLength() <= 8
                and self.rect().contains(pos)
            )
            self._press_pos = None
            event.accept()
            if valid:
                self.open_preview()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._has_image and event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


def _make_thumb(
    path: Path,
    size: int = 84,
    preview_title: str = "",
    on_preview: Callable[[Path, str], None] | None = None,
) -> ClickableThumbLabel:
    return ClickableThumbLabel(path, size=size, preview_title=preview_title, on_preview=on_preview)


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


class CandidateCard(QFrame):
    """装备候选卡片：可选支持整卡左键点击展开/收起备选。"""

    clicked = Signal()

    def __init__(self, clickable: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._clickable = clickable
        self._press_pos: QPoint | None = None
        self.thumb_label: ClickableThumbLabel | None = None
        self.expand_hint_lbl: QLabel | None = None
        if clickable:
            self.setProperty("expandable", "true")
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_expand_hint(self, text: str, expanded: bool = False) -> None:
        if self.expand_hint_lbl is None:
            return
        self.expand_hint_lbl.setText(text)
        self.expand_hint_lbl.setVisible(bool(text))
        self.expand_hint_lbl.setProperty("expanded", "true" if expanded else "false")
        self.expand_hint_lbl.style().unpolish(self.expand_hint_lbl)
        self.expand_hint_lbl.style().polish(self.expand_hint_lbl)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._clickable and event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position().toPoint()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._clickable and event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            valid = (
                self._press_pos is not None
                and (pos - self._press_pos).manhattanLength() <= 8
                and self.rect().contains(pos)
            )
            self._press_pos = None
            event.accept()
            if valid:
                self.clicked.emit()
            return
        super().mouseReleaseEvent(event)


def build_candidate_card(
    item: dict[str, Any],
    index_root: Path,
    slot: str,
    prefix: str = "",
    on_find_similar: Callable[[str, dict[str, Any]], None] | None = None,
    extra_meta: str = "",
    similar_label: str = "",
    show_rank: bool = True,
    on_preview: Callable[[Path, str], None] | None = None,
    clickable: bool = False,
    expand_hint: str = "",
    is_alt: bool = False,
) -> CandidateCard:
    """构建单个装备卡片（缩略图、名称、三状态标签、描述、找同模与复制名称）。"""
    card = CandidateCard(clickable=clickable)
    card.setObjectName("ResultCard")
    rank = int(item.get("rank") or 0) if show_rank else 0
    if is_alt:
        card.setProperty("alt", "true")
        card.setProperty("rank", "0")
    else:
        card.setProperty("rank", str(rank) if rank == 1 else "0")

    row = QHBoxLayout(card)
    row.setContentsMargins(14, 12, 14, 12)
    row.setSpacing(14)

    name = str(item.get("name") or "未知装备")
    title_str = f"{prefix}#{rank}  {name}" if rank > 0 else f"{prefix}{name}"
    vid = str(item.get("variant_id") or "")
    thumb_path = index_root / slot / "front_crops" / f"{vid}.jpg"
    thumb = _make_thumb(thumb_path, 96, preview_title=title_str, on_preview=on_preview)
    card.thumb_label = thumb
    row.addWidget(thumb)

    info = QVBoxLayout()
    info.setSpacing(4)
    title_row = QHBoxLayout()
    title_row.setContentsMargins(0, 0, 0, 0)
    title_row.setSpacing(8)
    title = QLabel(title_str)
    title.setObjectName("CardTitle")
    title.setWordWrap(True)
    hint_lbl = QLabel("")
    hint_lbl.setObjectName("ExpandHint")
    hint_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    card.expand_hint_lbl = hint_lbl
    card.set_expand_hint(expand_hint, expanded=False)
    title_row.addWidget(title, 1)
    title_row.addWidget(hint_lbl)
    info.addLayout(title_row)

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
        meta_lbl.setObjectName("GoldHint" if rank == 1 and not is_alt else "MutedText")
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
        sim_btn.setMinimumWidth(100)
        sim_btn.clicked.connect(lambda _checked=False, s=slot, it=dict(item): on_find_similar(s, it))
        actions.addWidget(sim_btn)
    copy_btn = QPushButton("复制名称")
    copy_btn.setObjectName("SubtleActionBtn")
    copy_btn.setMinimumWidth(100)
    copy_btn.clicked.connect(lambda _checked=False, n=name: QApplication.clipboard().setText(n))
    actions.addWidget(copy_btn)
    row.addLayout(actions)
    return card


class SlotResultGroup(QWidget):
    """整套识别单部位折叠卡片组：默认展示 #1，点击 #1 展开/收起 #2、#3。"""

    def __init__(
        self,
        slot: str,
        top3: list[dict[str, Any]],
        index_root: Path,
        on_find_similar: Callable[[str, dict[str, Any]], None] | None = None,
        on_preview: Callable[[Path, str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._expanded = False
        self._alts = list(top3[1:3])
        self._expand_text = (
            "▾ 展开 #2 #3" if len(self._alts) >= 2 else ("▾ 展开 #2" if len(self._alts) == 1 else "")
        )
        title = SLOT_TITLES.get(slot, slot)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        self.primary_card = build_candidate_card(
            top3[0],
            index_root,
            slot,
            prefix=f"[{title}] ",
            on_find_similar=on_find_similar,
            on_preview=on_preview,
            clickable=bool(self._alts),
            expand_hint=self._expand_text,
        )
        outer.addWidget(self.primary_card)

        self.alts_container = QWidget()
        self.alts_container.setObjectName("AltCandidatesWrap")
        self.alts_container.setStyleSheet("#AltCandidatesWrap { background: transparent; }")
        alts_lay = QVBoxLayout(self.alts_container)
        alts_lay.setContentsMargins(22, 2, 0, 2)
        alts_lay.setSpacing(6)

        self.alt_cards: list[CandidateCard] = []
        for idx, alt_item in enumerate(self._alts, start=2):
            alt_data = dict(alt_item)
            alt_data["rank"] = int(alt_data.get("rank") or idx)
            card = build_candidate_card(
                alt_data,
                index_root,
                slot,
                prefix=f"[{title}] ",
                on_find_similar=on_find_similar,
                on_preview=on_preview,
                clickable=False,
                is_alt=True,
            )
            self.alt_cards.append(card)
            alts_lay.addWidget(card)

        self.alts_container.setVisible(False)
        outer.addWidget(self.alts_container)

        if self._alts:
            self.primary_card.clicked.connect(self.toggle_expanded)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        if not self._alts:
            self._expanded = False
            return
        self._expanded = bool(expanded)
        self.alts_container.setVisible(self._expanded)
        self.primary_card.set_expand_hint(
            "▴ 收起备选" if self._expanded else self._expand_text,
            expanded=self._expanded,
        )

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)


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
    tags_wrap.setObjectName("TagsWrap")
    tags_wrap.setStyleSheet("#TagsWrap { background: transparent; }")
    tags_lay = build_status_tag_row(item)
    tags_lay.setContentsMargins(0, 0, 0, 0)
    tags_wrap.setLayout(tags_lay)
    lay.addWidget(tags_wrap, 2)

    copy_btn = QPushButton("复制")
    copy_btn.setObjectName("SubtleActionBtn")
    copy_btn.setFixedWidth(68)
    copy_btn.clicked.connect(lambda _checked=False, n=name: QApplication.clipboard().setText(n))
    lay.addWidget(copy_btn)
    return row_card


def build_empty_guide_card() -> QWidget:
    """构建右侧结果区空态居中三步引导卡片。"""
    card = QFrame()
    card.setObjectName("EmptyGuideCard")
    card.setMinimumWidth(340)
    card.setMaximumWidth(520)
    lay = QVBoxLayout(card)
    lay.setContentsMargins(32, 28, 32, 28)
    lay.setSpacing(16)

    title = QLabel("等待鉴定")
    title.setObjectName("EmptyTitle")
    title.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lay.addWidget(title)

    sub = QLabel("拖入一张角色截图，快速识别全身幻化并查找同模平替")
    sub.setObjectName("MutedText")
    sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
    sub.setWordWrap(True)
    lay.addWidget(sub)
    lay.addSpacing(4)

    steps = (
        ("1", "拖入图片或按 Ctrl+V 粘贴 FF14 角色截图"),
        ("2", "选择「整套识别」或单个部位，点击「开始鉴定」"),
        ("3", "点 #1 展开备选，点缩略图看大图，点「找同模」查平替"),
    )
    for num, text in steps:
        row = QHBoxLayout()
        row.setSpacing(12)
        badge = QLabel(num)
        badge.setObjectName("EmptyStepBadge")
        badge.setFixedSize(26, 26)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        step_lbl = QLabel(text)
        step_lbl.setObjectName("EmptyStepText")
        step_lbl.setWordWrap(True)
        row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(step_lbl, 1)
        lay.addLayout(row)

    lay.addSpacing(4)
    tip = QLabel("也可直接从左侧「同模平替」输入装备名或外观特征离线搜索")
    tip.setObjectName("GoldHint")
    tip.setAlignment(Qt.AlignmentFlag.AlignCenter)
    tip.setWordWrap(True)
    lay.addWidget(tip)

    wrap = QWidget()
    wrap.setObjectName("EmptyGuideWrap")
    wrap.setStyleSheet("#EmptyGuideWrap { background: transparent; }")
    wl = QHBoxLayout(wrap)
    wl.setContentsMargins(16, 0, 16, 0)
    wl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    wl.addWidget(card, 1)
    return wrap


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
