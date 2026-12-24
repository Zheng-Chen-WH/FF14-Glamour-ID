"""用户本地配置读写（存于 %LOCALAPPDATA%\\FF14GlamourID\\config.json，绝不写入打包目录）。"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .version import (
    CONFIG_DIR_NAME,
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_UPDATE_URL,
)


def config_dir() -> Path:
    """解析用户配置目录；测试可通过 FF14_GLAMOUR_CONFIG_DIR 覆盖。"""
    override = os.environ.get("FF14_GLAMOUR_CONFIG_DIR", "").strip()
    if override:
        return Path(override)
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return Path(local_app) / CONFIG_DIR_NAME
    return Path.home() / f".{CONFIG_DIR_NAME.lower()}"


def config_path() -> Path:
    """返回用户 config.json 完整路径。"""
    return config_dir() / "config.json"


def default_config() -> dict[str, Any]:
    """返回默认配置副本（默认 DeepSeek Flash 接口与模型）。"""
    return {
        "api_base_url": DEFAULT_API_BASE_URL,
        "model": DEFAULT_MODEL,
        "api_key": "",
        "update_url": DEFAULT_UPDATE_URL,
        "data_dir": "",
        "theme": "dark",
        "timeout_sec": 120,
    }


def _normalize_config(raw: dict[str, Any]) -> dict[str, Any]:
    base = default_config()
    url = str(raw.get("api_base_url") or DEFAULT_API_BASE_URL).strip().rstrip("/")
    model = str(raw.get("model") or DEFAULT_MODEL).strip()
    key = str(raw.get("api_key") or "").strip()
    raw_update = raw.get("update_url")
    if raw_update is None or not str(raw_update).strip():
        update_url = DEFAULT_UPDATE_URL
    elif str(raw_update).strip().lower() in {"off", "none"}:
        update_url = "off"
    else:
        update_url = str(raw_update).strip()
    try:
        timeout = max(30, int(raw.get("timeout_sec", 120)))
    except (TypeError, ValueError):
        timeout = 120
    data_dir = str(raw.get("data_dir") or "").strip()
    raw_theme = str(raw.get("theme") or "dark").strip().lower()
    theme = raw_theme if raw_theme in {"dark", "light"} else "dark"
    base.update({
        "api_base_url": url or DEFAULT_API_BASE_URL,
        "model": model or DEFAULT_MODEL,
        "api_key": key,
        "update_url": update_url,
        "data_dir": data_dir,
        "theme": theme,
        "timeout_sec": timeout,
    })
    return base


def load_config() -> dict[str, Any]:
    """读取用户配置；文件缺失或损坏时安全回退默认值。"""
    path = config_path()
    if not path.is_file():
        return default_config()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return _normalize_config(data if isinstance(data, dict) else {})
    except (OSError, ValueError):
        return default_config()


def save_config(cfg: dict[str, Any]) -> Path:
    """原子写入用户配置到 config.json，防止中途掉电或崩溃损坏文件。"""
    norm = _normalize_config(cfg)
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(norm, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def is_configured(cfg: dict[str, Any]) -> bool:
    """判断是否已具备发起云端识别所需的最小配置。"""
    return bool(
        str(cfg.get("api_base_url") or "").strip()
        and str(cfg.get("model") or "").strip()
        and str(cfg.get("api_key") or "").strip()
    )


def _endpoint_models_url(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/v1"):
        return f"{clean}/models"
    return f"{clean}/v1/models"


def probe_api(cfg: dict[str, Any], timeout: int = 12) -> tuple[bool, str]:
    """轻量探测 API 连通性与 Key 有效性（不消耗识别 token，绝不在提示中回显 Key）。"""
    norm = _normalize_config(cfg)
    if not norm["api_key"]:
        return False, "请先填写 API Key（sk-...）。"
    url = _endpoint_models_url(norm["api_base_url"])
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {norm['api_key']}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = getattr(resp, "status", 200)
            return True, f"连接成功（HTTP {code}），可正常使用模型 {norm['model']}。"
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return False, f"鉴权失败（HTTP {exc.code}），请检查 API Key 是否正确或已失效。"
        if exc.code == 402:
            return False, "账户余额不足（HTTP 402），请先前往平台充值后再试。"
        if exc.code == 404:
            return True, f"接口已连通（HTTP 404：该服务未公开 /models 列表），可保存后直接测试识别。"
        return False, f"服务端返回异常状态码 HTTP {exc.code}，请检查 API 地址。"
    except Exception as exc:  # noqa: BLE001
        return False, f"网络连接失败：{exc}"
