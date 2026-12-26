"""同模平替独立页面：支持装备名实时联想与中文外观描述搜索，展示真·同模与相似版型平替。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .item_catalog import ItemCatalog
from .result_cards import (
    SLOT_TITLES,
    build_candidate_card,
    build_notice_card,
    build_same_model_row,
)
from .worker_bridge import WorkerBridge

SLOT_OPTIONS = [
    ("all", "全部部位"),
    ("head", "头部"),
    ("body", "上衣"),
    ("hands", "手部"),
    ("legs", "下装"),
    ("feet", "鞋靴"),
]


class SimilarPage(QWidget):
    """BestCraft 风格清爽搜索页：输入装备名或外观特征词直接检索同模与平替。"""

    def __init__(self, worker: WorkerBridge, index_root: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._worker = worker
        self._index_root = index_root
        self._catalog = ItemCatalog(index_root)
        self._ready = False
        self._last_mode = ""
        self._last_target: dict[str, Any] | None = None
        self._last_query = ""
        self._active_suggest_req = ""
        self._active_search_req = ""
        self._suppress_suggest = False

        self._suggest_timer = QTimer(self)
        self._suggest_timer.setSingleShot(True)
        self._suggest_timer.setInterval(60)
        self._suggest_timer.timeout.connect(self._fire_suggest)

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(12)

        header = QLabel("同模与相似版型平替")
        header.setObjectName("PageTitle")
        sub = QLabel("输入装备名称查「真·同模换皮 + 跨模型平替」，或输入特征描述（如：阔腿喇叭裤、露指手套）直接搜索")
        sub.setObjectName("MutedText")
        outer.addWidget(header)
        outer.addWidget(sub)

        outer.addLayout(self._build_search_bar())

        self.suggest_list = QListWidget()
        self.suggest_list.setObjectName("SuggestList")
        self.suggest_list.setMaximumHeight(180)
        self.suggest_list.setVisible(False)
        self.suggest_list.itemClicked.connect(self._on_suggest_clicked)
        outer.addWidget(self.suggest_list)

        outer.addLayout(self._build_filter_bar())

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._host = QWidget()
        self._host.setObjectName("ResultsHost")
        self._host.setStyleSheet("#ResultsHost { background: transparent; }")
        self._results_lay = QVBoxLayout(self._host)
        self._results_lay.setContentsMargins(0, 4, 6, 4)
        self._results_lay.setSpacing(10)
        self._show_placeholder()
        scroll.setWidget(self._host)
        outer.addWidget(scroll, 1)

    def _build_search_bar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        self.query_edit = QLineEdit()
        self.query_edit.setPlaceholderText("输入装备名片段（支持空格多词，如：亚拉戈 喇叭）或特征描述...")
        self.query_edit.textChanged.connect(self._on_text_changed)
        self.query_edit.returnPressed.connect(self._on_return_pressed)
        self.query_edit.installEventFilter(self)

        self.slot_combo = QComboBox()
        for code, label in SLOT_OPTIONS:
            self.slot_combo.addItem(label, code)
        self.slot_combo.setMinimumWidth(118)
        self.slot_combo.currentIndexChanged.connect(self._on_slot_changed)

        self.search_btn = QPushButton("搜索同模")
        self.search_btn.setObjectName("PrimaryBtn")
        self.search_btn.setEnabled(False)
        self.search_btn.clicked.connect(self._on_search_auto)

        self.desc_btn = QPushButton("按描述搜")
        self.desc_btn.setObjectName("SubtleActionBtn")
        self.desc_btn.setEnabled(False)
        self.desc_btn.clicked.connect(self._on_search_desc)

        row.addWidget(self.query_edit, 1)
        row.addWidget(self.slot_combo)
        row.addWidget(self.search_btn)
        row.addWidget(self.desc_btn)
        return row

    def _build_filter_bar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(14)
        self.chk_marketable = QCheckBox("仅可交易")
        self.chk_craftable = QCheckBox("仅可制作")
        self.chk_dyeable = QCheckBox("仅可染色")
        for chk in (self.chk_marketable, self.chk_craftable, self.chk_dyeable):
            chk.toggled.connect(self._rerun_current)
            row.addWidget(chk)
        row.addStretch(1)
        self.meta_lbl = QLabel("")
        self.meta_lbl.setObjectName("MutedText")
        row.addWidget(self.meta_lbl)
        return row

    def set_index_root(self, index_root: Path) -> None:
        self._index_root = index_root
        self._catalog.set_root(index_root)

    def set_engine_ready(self, ready: bool) -> None:
        self._ready = bool(ready)
        self.search_btn.setEnabled(self._ready)
        self.desc_btn.setEnabled(self._ready)

    def _filters(self) -> dict[str, bool]:
        return {
            "marketable_only": self.chk_marketable.isChecked(),
            "craftable_only": self.chk_craftable.isChecked(),
            "dyeable_only": self.chk_dyeable.isChecked(),
        }

    def _current_slot(self) -> str:
        return str(self.slot_combo.currentData() or "all")

    def _show_placeholder(self) -> None:
        self._clear_results()
        self._results_lay.addWidget(build_notice_card(
            "直接查同模或描述找衣",
            "• 方式一：在「截图鉴定」完成识别后，点击结果卡片右侧的「找同模」按钮。\n"
            "• 方式二：在上方直接输入装备名称（如：亚拉戈高位治愈喇叭裤），或输入特征词（如：阔腿喇叭裤）按描述搜索。\n"
            "• 全部检索纯本地离线运行，不消耗 VLM API 额度。",
        ))
        self._results_lay.addStretch(1)

    def _clear_results(self) -> None:
        while self._results_lay.count():
            item = self._results_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def eventFilter(self, obj: Any, event: Any) -> bool:
        if obj is self.query_edit and event.type() == QEvent.Type.KeyPress and self.suggest_list.isVisible():
            key = event.key()
            count = self.suggest_list.count()
            if key == Qt.Key.Key_Down and count > 0:
                cur = self.suggest_list.currentRow()
                self.suggest_list.setCurrentRow((cur + 1) % count)
                return True
            if key == Qt.Key.Key_Up and count > 0:
                cur = self.suggest_list.currentRow()
                self.suggest_list.setCurrentRow((cur - 1) % count if cur >= 0 else count - 1)
                return True
            if key == Qt.Key.Key_Escape:
                self.suggest_list.setVisible(False)
                return True
        return super().eventFilter(obj, event)

    def _on_return_pressed(self) -> None:
        if self.suggest_list.isVisible() and self.suggest_list.currentRow() >= 0:
            cur_item = self.suggest_list.currentItem()
            if cur_item is not None:
                self._on_suggest_clicked(cur_item)
                return
        self._on_search_auto()

    def _on_slot_changed(self) -> None:
        if not self._suppress_suggest and self.query_edit.text().strip():
            self._fire_suggest()

    def _on_text_changed(self, text: str) -> None:
        if self._suppress_suggest:
            return
        if not text.strip():
            self.suggest_list.setVisible(False)
            self._suggest_timer.stop()
            return
        self._suggest_timer.start()

    def _populate_suggest(self, items: list[dict[str, Any]], require_focus: bool = True) -> None:
        self.suggest_list.clear()
        if not items or (require_focus and not self.query_edit.hasFocus()):
            self.suggest_list.setVisible(False)
            return
        for it in items:
            slot_lbl = SLOT_TITLES.get(str(it.get("slot") or ""), "")
            tags = " · ".join(filter(None, [
                "可交易" if it.get("marketable") else "",
                "可制作" if it.get("craftable") else "",
                "可染" if it.get("dyeable") else "",
            ]))
            tail = f"  [{tags}]" if tags else ""
            lw = QListWidgetItem(f"[{slot_lbl}] {it.get('name', '')}{tail}")
            lw.setData(Qt.ItemDataRole.UserRole, it)
            self.suggest_list.addItem(lw)
        self.suggest_list.setVisible(True)

    def _fire_suggest(self) -> None:
        q = self.query_edit.text().strip()
        if not q:
            self.suggest_list.setVisible(False)
            return
        local_hits = self._catalog.search(q, slot=self._current_slot(), limit=20)
        if local_hits:
            self._populate_suggest(local_hits, require_focus=True)
            return
        if self._ready:
            req = self._worker.send_suggest(q, slot=self._current_slot(), limit=20)
            if req:
                self._active_suggest_req = req
        else:
            self.suggest_list.setVisible(False)

    def _on_suggest_clicked(self, list_item: QListWidgetItem) -> None:
        data = list_item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(data, dict):
            return
        self.suggest_list.setVisible(False)
        self.lookup_item(str(data.get("slot") or "all"), data)

    def _on_search_auto(self) -> None:
        q = self.query_edit.text().strip()
        if not q or not self._ready:
            return
        self.suggest_list.setVisible(False)
        self._last_mode = "item"
        self._last_query = q
        self._last_target = None
        self.meta_lbl.setText("查询中...")
        req = self._worker.send_similar_item(slot=self._current_slot(), name=q, filters=self._filters(), limit=12)
        if req:
            self._active_search_req = req

    def _on_search_desc(self) -> None:
        q = self.query_edit.text().strip()
        if not q or not self._ready:
            return
        self.suggest_list.setVisible(False)
        self._last_mode = "desc"
        self._last_query = q
        self._last_target = None
        self.meta_lbl.setText("正在语义搜索...")
        req = self._worker.send_similar_desc(q, slot=self._current_slot(), filters=self._filters(), limit=12)
        if req:
            self._active_search_req = req

    def lookup_item(self, slot: str, item: dict[str, Any]) -> None:
        """从鉴定卡片或联想列表跳转，查询指定装备的真·同模与相似版型平替。"""
        name = str(item.get("name") or "")
        self._suppress_suggest = True
        self.query_edit.setText(name)
        idx = self.slot_combo.findData(slot)
        if idx >= 0:
            self.slot_combo.setCurrentIndex(idx)
        self._suppress_suggest = False
        self.suggest_list.setVisible(False)

        self._last_mode = "item"
        self._last_target = {"slot": slot, **item}
        self._last_query = name
        if not self._ready:
            self._clear_results()
            self._results_lay.addWidget(build_notice_card("引擎尚未就绪", "请等待本地离线引擎加载完成后重试。"))
            self._results_lay.addStretch(1)
            return
        self.meta_lbl.setText("正在检索同模与平替...")
        req = self._worker.send_similar_item(
            slot=slot,
            item_id=int(item.get("item_id") or 0),
            name=name,
            group_key=str(item.get("group_key") or ""),
            variant_id=str(item.get("variant_id") or ""),
            filters=self._filters(),
            limit=12,
        )
        if req:
            self._active_search_req = req

    def _rerun_current(self) -> None:
        if not self._ready or not self._last_mode:
            return
        if self._last_mode == "item" and self._last_target is not None:
            self.lookup_item(str(self._last_target.get("slot") or "all"), self._last_target)
        elif self._last_mode == "item" and self._last_query:
            self._on_search_auto()
        elif self._last_mode == "desc" and self._last_query:
            self._on_search_desc()

    def on_suggest_result(self, req_id: str, data: dict[str, Any]) -> None:
        if req_id != self._active_suggest_req:
            return
        self._populate_suggest(data.get("items") or [], require_focus=True)

    def on_similar_result(self, req_id: str, data: dict[str, Any]) -> None:
        if req_id != self._active_search_req:
            return
        # 若自动装备名查询未命中，则自动回退到描述语义搜索
        if data.get("not_found") and self._last_mode == "item" and self._last_target is None and self._last_query:
            self._on_search_desc()
            return

        self._clear_results()
        if not data.get("ok"):
            self.meta_lbl.setText("")
            self._results_lay.addWidget(build_notice_card("检索失败", str(data.get("error") or "未知错误")))
            self._results_lay.addStretch(1)
            return

        elapsed = data.get("elapsed_sec")
        self.meta_lbl.setText(f"耗时 {elapsed}s" if elapsed is not None else "")
        if data.get("mode") == "desc":
            self._render_desc_results(data)
        else:
            self._render_item_results(data)
        self._results_lay.addStretch(1)

    def _render_item_results(self, data: dict[str, Any]) -> None:
        slot = str(data.get("slot") or "body")
        target = data.get("target") or {}
        if target:
            sec_t = QLabel("当前装备")
            sec_t.setObjectName("SectionTitle")
            self._results_lay.addWidget(sec_t)
            self._results_lay.addWidget(build_candidate_card(
                target, self._index_root, slot,
                extra_meta=SLOT_TITLES.get(slot, slot),
                show_rank=False,
            ))

        same_total = int(data.get("same_model_total") or 0)
        same_list = data.get("same_model") or []
        sec_same = QLabel(f"真·同模装备（匹配 {len(same_list)} / 共 {same_total} 件）")
        sec_same.setObjectName("SectionTitle")
        self._results_lay.addWidget(sec_same)
        if same_list:
            wrap = QFrame()
            wrap.setObjectName("SameModelBox")
            wl = QVBoxLayout(wrap)
            wl.setContentsMargins(6, 6, 6, 6)
            wl.setSpacing(4)
            for row_item in same_list:
                wl.addWidget(build_same_model_row(row_item))
            self._results_lay.addWidget(wrap)
        else:
            msg = "该装备暂无符合当前筛选条件的其他同模别名。" if same_total else "该装备为独立建模，暂无完全相同的同模别名。"
            lbl = QLabel(msg)
            lbl.setObjectName("MutedText")
            self._results_lay.addWidget(lbl)

        sim_list = data.get("similar") or []
        sec_sim = QLabel(f"相似版型平替（跨模型近似外观 · {len(sim_list)} 件）")
        sec_sim.setObjectName("SectionTitle")
        self._results_lay.addWidget(sec_sim)
        if sim_list:
            for item in sim_list:
                pct = item.get("similarity_pct")
                meta = f"相似度 {pct}%" if pct is not None else ""
                self._results_lay.addWidget(build_candidate_card(
                    item, self._index_root, slot,
                    on_find_similar=self.lookup_item,
                    extra_meta=meta,
                    similar_label="看此款同模",
                    show_rank=False,
                ))
        else:
            lbl = QLabel("当前筛选条件下没有找到相似版型平替，可尝试放宽筛选项。")
            lbl.setObjectName("MutedText")
            self._results_lay.addWidget(lbl)

    def _render_desc_results(self, data: dict[str, Any]) -> None:
        items = data.get("results") or []
        sec = QLabel(f"描述搜索结果：「{data.get('query', '')}」（共 {len(items)} 件）")
        sec.setObjectName("SectionTitle")
        self._results_lay.addWidget(sec)
        if not items:
            self._results_lay.addWidget(build_notice_card("未找到匹配装备", "可尝试更换描述词，或取消上方筛选条件后重试。"))
            return
        for item in items:
            s = str(item.get("slot") or "body")
            pct = item.get("similarity_pct")
            meta = f"{SLOT_TITLES.get(s, s)} · 匹配度 {pct}%" if pct is not None else SLOT_TITLES.get(s, s)
            self._results_lay.addWidget(build_candidate_card(
                item, self._index_root, s,
                on_find_similar=self.lookup_item,
                extra_meta=meta,
                show_rank=False,
            ))
