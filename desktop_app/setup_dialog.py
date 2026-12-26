"""首次运行 / 接口设置对话框：预填 DeepSeek Flash 默认值，提供直达充值链接与连通性探测。"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .config import default_config, is_configured, probe_api, save_config
from .version import DEFAULT_API_BASE_URL, DEFAULT_MODEL, DEFAULT_UPDATE_URL, TOPUP_URL


class SetupDialog(QDialog):
    """API 地址、模型名与 Key 配置弹窗（更新源在后台静默使用默认魔搭源）。"""

    def __init__(self, initial_cfg: dict[str, Any], parent: QWidget | None = None, first_run: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("首次使用配置" if first_run else "接口设置")
        self.setMinimumWidth(600)
        self.setModal(True)
        self._result_cfg: dict[str, Any] = dict(initial_cfg)
        self._build_ui(initial_cfg, first_run)

    def _build_ui(self, cfg: dict[str, Any], first_run: bool) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 20)
        root.setSpacing(14)

        title = QLabel("欢迎使用 鉴别吧鲶鱼精" if first_run else "API 接口设置")
        title.setObjectName("AppTitle")
        root.addWidget(title)

        hint = QLabel("默认已填好 DeepSeek Flash 官方接口；使用默认配置时，只需粘贴 API Key 即可开始鉴定。")
        hint.setWordWrap(True)
        hint.setObjectName("MutedText")
        root.addWidget(hint)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setSpacing(10)

        self.api_url_edit = QLineEdit(str(cfg.get("api_base_url") or DEFAULT_API_BASE_URL))
        self.model_edit = QLineEdit(str(cfg.get("model") or DEFAULT_MODEL))
        self.api_key_edit = QLineEdit(str(cfg.get("api_key") or ""))
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("在此粘贴 sk-... 密钥")

        self.toggle_key_btn = QPushButton("显示")
        self.toggle_key_btn.setCheckable(True)
        self.toggle_key_btn.setFixedWidth(82)
        self.toggle_key_btn.toggled.connect(self._on_toggle_key)
        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.setSpacing(8)
        key_row.addWidget(self.api_key_edit, 1)
        key_row.addWidget(self.toggle_key_btn)
        key_wrap = QWidget()
        key_wrap.setObjectName("KeyRowWrap")
        key_wrap.setLayout(key_row)

        form.addRow("API 地址：", self.api_url_edit)
        form.addRow("模型名称：", self.model_edit)
        form.addRow("API Key：", key_wrap)
        root.addLayout(form)

        topup_row = QHBoxLayout()
        topup_lbl = QLabel("还没有 Key 或需要充值？")
        topup_lbl.setObjectName("MutedText")
        topup_link = QLabel(f'<a href="{TOPUP_URL}" style="color:#2b8cc4;">DeepSeek 开放平台（platform.deepseek.com）</a>')
        topup_link.setOpenExternalLinks(True)
        topup_link.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        topup_btn = QPushButton("直达充值")
        topup_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(TOPUP_URL)))
        topup_row.addWidget(topup_lbl)
        topup_row.addWidget(topup_link, 1)
        topup_row.addWidget(topup_btn)
        root.addLayout(topup_row)

        self.status_lbl = QLabel("密钥仅保存在本机用户配置目录（%LOCALAPPDATA%\\FF14GlamourID\\config.json）。")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setObjectName("ProbeStatus")
        root.addWidget(self.status_lbl)

        btn_row = QHBoxLayout()
        reset_btn = QPushButton("恢复默认")
        reset_btn.clicked.connect(self._on_reset_defaults)
        test_btn = QPushButton("测试连接")
        test_btn.clicked.connect(self._on_test_conn)
        cancel_btn = QPushButton("退出" if first_run else "取消")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("保存并开始使用")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(reset_btn)
        btn_row.addWidget(test_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

        self.api_key_edit.setFocus()

    def _on_toggle_key(self, checked: bool) -> None:
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password)
        self.toggle_key_btn.setText("隐藏" if checked else "显示")

    def _collect_cfg(self) -> dict[str, Any]:
        return {
            "api_base_url": self.api_url_edit.text().strip().rstrip("/") or DEFAULT_API_BASE_URL,
            "model": self.model_edit.text().strip() or DEFAULT_MODEL,
            "api_key": self.api_key_edit.text().strip(),
            "update_url": str(self._result_cfg.get("update_url") or DEFAULT_UPDATE_URL).strip() or DEFAULT_UPDATE_URL,
            "data_dir": str(self._result_cfg.get("data_dir") or "").strip(),
            "theme": str(self._result_cfg.get("theme") or "dark").strip().lower(),
            "timeout_sec": int(self._result_cfg.get("timeout_sec", 120)),
        }

    def _on_reset_defaults(self) -> None:
        d = default_config()
        self.api_url_edit.setText(d["api_base_url"])
        self.model_edit.setText(d["model"])
        self.status_lbl.setText("已恢复默认 DeepSeek Flash 接口与模型名称。")

    def _on_test_conn(self) -> None:
        cfg = self._collect_cfg()
        ok, msg = probe_api(cfg)
        self.status_lbl.setText(msg)
        self.status_lbl.setProperty("state", "ok" if ok else "error")
        self.status_lbl.style().unpolish(self.status_lbl)
        self.status_lbl.style().polish(self.status_lbl)

    def _on_save(self) -> None:
        cfg = self._collect_cfg()
        if not is_configured(cfg):
            QMessageBox.warning(self, "信息不完整", "请至少填写有效的 API Key（sk-...）后再保存。")
            self.api_key_edit.setFocus()
            return
        save_config(cfg)
        self._result_cfg = cfg
        self.accept()

    def result_config(self) -> dict[str, Any]:
        """返回保存后的配置字典。"""
        return dict(self._result_cfg)
