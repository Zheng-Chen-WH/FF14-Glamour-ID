"""可插拔多模态 VLM 客户端（支持云端 DeepSeek API 与本地 Qwen4 8083 备选）。"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .prompts import (
    QUERY_JSON_SCHEMA,
    RERANK_SYSTEM_3X3,
    SYSTEM_V25,
    USER_QUERY_TWO,
    V25_QUERY_SCHEMA_HINT,
)
from .legs_prompts import (
    LEGS_SCHEMA_HINT,
    RERANK_SYSTEM_LEGS_3X3_V2,
    SYSTEM_LEGS_QUERY_V21,
    USER_LEGS_QUERY_SOLO,
    USER_LEGS_QUERY_V2,
)
from .feet_prompts import (
    FEET_SCHEMA_HINT,
    RERANK_SYSTEM_FEET_GRID,
    SYSTEM_FEET_QUERY,
    USER_FEET_QUERY,
)
from .head_prompts import (
    HEAD_SCHEMA_HINT,
    RERANK_SYSTEM_HEAD_GRID,
    SYSTEM_HEAD_QUERY,
    USER_HEAD_QUERY,
)
from .hands_prompts import (
    HANDS_SCHEMA_HINT,
    RERANK_SYSTEM_HANDS_GRID,
    SYSTEM_HANDS_LOCATOR,
    SYSTEM_HANDS_QUERY,
    USER_HANDS_LOCATOR,
    USER_HANDS_QUERY,
    USER_HANDS_QUERY_V2,
)


@dataclass
class VlmConfig:
    backend: str = "api"
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    timeout_sec: int = 120


def _read_cred_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip().upper()] = v.strip().strip('"').strip("'")
    return out


def load_vlm_config(
    backend: str = "api",
    cred_file: str = "",
    base_url: str = "",
    model: str = "",
    api_key: str = "",
    local_url: str = "http://127.0.0.1:8083/v1",
    local_model: str = "qwen4-35b-a3b-heretic",
    timeout_sec: int = 120,
) -> VlmConfig:
    """加载运行期 VLM 配置；API 密钥仅保留在内存对象中。"""
    mode = (backend or "api").strip().lower()
    if mode == "local_qwen4":
        return VlmConfig(
            backend="local_qwen4",
            base_url=local_url.rstrip("/"),
            model=local_model,
            api_key="",
            timeout_sec=max(60, int(timeout_sec)),
        )
    cred = _read_cred_file(Path(cred_file)) if cred_file else {}
    resolved_url = (base_url or os.environ.get("GEAR_RECOGNIZE_BASE_URL", "") or cred.get("BASE_URL") or "https://api.deepseek.com").rstrip("/")
    resolved_model = model or os.environ.get("GEAR_RECOGNIZE_MODEL", "") or cred.get("MODEL") or "deepseek-flash"
    resolved_key = api_key or os.environ.get("GEAR_RECOGNIZE_API_KEY", "") or cred.get("API_KEY") or ""
    if not resolved_key:
        raise RuntimeError("未配置云端 VLM API Key（请检查 cred_file 或 GEAR_RECOGNIZE_API_KEY）")
    return VlmConfig(
        backend="api",
        base_url=resolved_url,
        model=resolved_model,
        api_key=resolved_key,
        timeout_sec=max(30, int(timeout_sec)),
    )


def _image_part(path: Path) -> dict[str, Any]:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _strip_fences(text: str) -> str:
    s = (text or "").strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.S | re.I)
    return m.group(1).strip() if m else s


def _post_chat(cfg: VlmConfig, payload: dict[str, Any]) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    endpoints = [f"{cfg.base_url}/chat/completions"]
    if not cfg.base_url.endswith("/v1"):
        endpoints.append(f"{cfg.base_url}/v1/chat/completions")
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Exception | None = None
    for url in endpoints:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300].replace("\n", " ")
            if exc.code == 404 and url != endpoints[-1]:
                last_err = RuntimeError(f"VLM 接口 404：{url}")
                continue
            raise RuntimeError(f"VLM 接口错误 HTTP {exc.code}：{detail}") from None
    raise last_err or RuntimeError("VLM 接口调用失败")


def _images_before_text(images: list[Path], text: str) -> list[dict[str, Any]]:
    """按基准实测更优顺序组装多模态消息：图片在前、提示文本在后（HEAD 76 卡 +2 Top-1 / +3 Top-3）。"""
    return [_image_part(p) for p in images] + [{"type": "text", "text": text}]


def _run_vlm_json(cfg: VlmConfig, sys_prompt: str, user_content: list[dict[str, Any]],
                  max_tokens: int, local_schema: dict[str, Any] | None = None, schema_name: str = "out") -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": cfg.model,
        "max_tokens": max_tokens,
        "temperature": 0.0 if cfg.backend == "local_qwen4" else 0.1,
        "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_content}],
    }
    if cfg.backend == "local_qwen4":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        if local_schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": local_schema}}
        else:
            payload["response_format"] = {"type": "json_object"}
    else:
        payload["thinking"] = {"type": "disabled"}
        payload["response_format"] = {"type": "json_object"}
    t0 = time.time()
    data = _post_chat(cfg, payload)
    ch = data["choices"][0]
    return {
        "elapsed": round(time.time() - t0, 2),
        "finish_reason": ch.get("finish_reason"),
        "content": _strip_fences(ch["message"].get("content", "")),
        "usage": data.get("usage"),
    }


def _rerank_schema(topn: int) -> dict[str, Any]:
    return {
        "type": "object", "additionalProperties": False, "required": ["top3"],
        "properties": {"top3": {
            "type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "object", "additionalProperties": False, "required": ["id", "reason"],
                      "properties": {"id": {"type": "integer", "minimum": 1, "maximum": topn}, "reason": {"type": "string"}}},
        }},
    }


def describe_query_v25(images: list[Path], cfg: VlmConfig, feedback: str | None = None) -> dict[str, Any]:
    """生成 Query 的 Schema v2.5 结构化 JSON 描述。"""
    hint = f"\n\n上次输出未通过校验，请修正：{feedback}" if feedback else ""
    return _run_vlm_json(cfg, SYSTEM_V25 + V25_QUERY_SCHEMA_HINT, _images_before_text(images, USER_QUERY_TWO + hint), 2048, QUERY_JSON_SCHEMA, "body_schema_v25")


def _conflict_suffix(conflict_hint: str) -> str:
    txt = (conflict_hint or "").strip()
    return f"\n【跨部位遮挡提示】{txt}" if txt else ""


def rerank_3x3(query_crop: Path, grid_path: Path, cfg: VlmConfig, topn: int = 9,
               dye_hints: list[str] | None = None, conflict_hint: str = "",
               cols: int = 3, rows: int = 3) -> dict[str, Any]:
    """对候选渲染网格（3×3 或 3×2）执行视觉精排并输出 Top-3（可附各格染色与跨部位遮挡提示）。"""
    sys_prompt = RERANK_SYSTEM_3X3.replace("{cols}", str(cols)).replace("{rows}", str(rows)).replace("{n}", str(topn))
    hint_line = ("\n各候选染色属性：" + "，".join(dye_hints)) if dye_hints else ""
    txt = "请比较图1的 BODY 与图2的候选网格，按推荐顺序输出前三名的 JSON。" + hint_line + _conflict_suffix(conflict_hint)
    return _run_vlm_json(cfg, sys_prompt, _images_before_text([query_crop, grid_path], txt), 500, _rerank_schema(topn), "rerank_top3")


def describe_legs_v21(images: list[Path], cfg: VlmConfig, body_summary: str = "",
                      conflict_hint: str = "", feedback: str | None = None) -> dict[str, Any]:
    """生成 Query 的 Schema v2.5-LEGS (v2.1) 描述（支持附带 BODY 素模图 3 与双先验 EQP 提示）。"""
    base_txt = USER_LEGS_QUERY_V2.format(body_summary=body_summary) if len(images) >= 3 else USER_LEGS_QUERY_SOLO
    hint = f"\n\n上次输出未通过校验，请修正：{feedback}" if feedback else ""
    return _run_vlm_json(cfg, SYSTEM_LEGS_QUERY_V21 + "\n" + LEGS_SCHEMA_HINT, _images_before_text(images, base_txt + _conflict_suffix(conflict_hint) + hint), 1200)


def rerank_legs_3x3(legs_crop: Path, grid_path: Path, cfg: VlmConfig, topn: int = 9,
                    dye_hints: list[str] | None = None, body_crop: Path | None = None,
                    body_summary: str = "", conflict_hint: str = "",
                    cols: int = 3, rows: int = 3) -> dict[str, Any]:
    """对 LEGS 候选网格（3×3 或 3×2）执行视觉精排并输出 Top-3（可选附带图 3 BODY 先验与跨部位提示）。"""
    sys_prompt = RERANK_SYSTEM_LEGS_3X3_V2.format(cols=cols, rows=rows, n=topn)
    hint_line = ("；".join(dye_hints)) if dye_hints else "未标注"
    if body_crop and body_crop.is_file():
        prompt_txt = (
            f"图1为待查角色 LEGS 裁剪图，图2为 {topn} 个 LEGS 候选网格，图3为前置识别的 BODY 上衣素模（{body_summary}）。"
            f"请先扣除图3上衣裙摆/尾摆/腰包后再选最匹配的 LEGS。各格染色能力：{hint_line}。只输出 Top-3 裸 JSON。"
        )
        images = [legs_crop, grid_path, body_crop]
    else:
        prompt_txt = f"图1为待查角色 LEGS 裁剪图，图2为 {topn} 个 LEGS 候选网格。各格染色能力：{hint_line}。只输出 Top-3 裸 JSON。"
        images = [legs_crop, grid_path]
    return _run_vlm_json(cfg, sys_prompt, _images_before_text(images, prompt_txt + _conflict_suffix(conflict_hint)), 500, _rerank_schema(topn), "rerank_top3")


def describe_feet_v25(images: list[Path], cfg: VlmConfig, conflict_hint: str = "",
                      feedback: str | None = None) -> dict[str, Any]:
    """生成 Query 的 Schema v2.5-FEET v2 结构化 JSON 描述。"""
    hint = f"\n\n上次输出未通过校验，请修正：{feedback}" if feedback else ""
    return _run_vlm_json(cfg, SYSTEM_FEET_QUERY + "\n" + FEET_SCHEMA_HINT, _images_before_text(images, USER_FEET_QUERY + _conflict_suffix(conflict_hint) + hint), 1100)


def rerank_feet_grid(feet_crop: Path, grid_path: Path, cfg: VlmConfig, cols: int = 3, rows: int = 3,
                     topn: int = 9, dye_hints: list[str] | None = None, conflict_hint: str = "") -> dict[str, Any]:
    """对 FEET 候选网格（3×3 或 3×2）执行视觉精排并输出 Top-3。"""
    sys_prompt = RERANK_SYSTEM_FEET_GRID.format(cols=cols, rows=rows, n=topn)
    hint_line = ("；".join(dye_hints)) if dye_hints else "未标注"
    prompt_txt = f"图1为待查角色 FEET 裁剪图，图2为 {topn} 个候选网格。各格染色能力：{hint_line}。只输出 Top-3 裸 JSON。"
    return _run_vlm_json(cfg, sys_prompt, _images_before_text([feet_crop, grid_path], prompt_txt + _conflict_suffix(conflict_hint)), 520, _rerank_schema(topn), "rerank_top3")


def describe_head_v25(images: list[Path], cfg: VlmConfig, feedback: str | None = None) -> dict[str, Any]:
    """生成 Query 的 Schema v2.5-HEAD 结构化 JSON 描述。"""
    hint = f"\n\n上次输出未通过校验，请修正：{feedback}" if feedback else ""
    return _run_vlm_json(cfg, SYSTEM_HEAD_QUERY + "\n" + HEAD_SCHEMA_HINT, _images_before_text(images, USER_HEAD_QUERY + hint), 1100)


def rerank_head_grid(head_crop: Path, grid_path: Path, cfg: VlmConfig, cols: int = 3, rows: int = 3,
                     topn: int = 9, dye_hints: list[str] | None = None) -> dict[str, Any]:
    """对 HEAD 候选网格（3×3 或 3×2）执行视觉精排并输出 Top-3。"""
    sys_prompt = RERANK_SYSTEM_HEAD_GRID.format(cols=cols, rows=rows, n=topn)
    hint_line = ("；".join(dye_hints)) if dye_hints else "未标注"
    prompt_txt = f"图1为待查角色 HEAD 头部特写，图2为 {topn} 个候选网格。各格染色能力：{hint_line}。只输出 Top-3 裸 JSON。"
    return _run_vlm_json(cfg, sys_prompt, _images_before_text([head_crop, grid_path], prompt_txt), 520, _rerank_schema(topn), "rerank_top3")


def locate_hands_v25(full_path: Path, cfg: VlmConfig) -> dict[str, Any]:
    """先定位主要角色双手（归一化 0..1000 框）再交裁剪器生成 HANDS 特写。"""
    return _run_vlm_json(cfg, SYSTEM_HANDS_LOCATOR, _images_before_text([full_path], USER_HANDS_LOCATOR), 520)


def describe_hands_v25(images: list[Path], cfg: VlmConfig, body_summary: str = "",
                       conflict_hint: str = "", feedback: str | None = None) -> dict[str, Any]:
    """生成 Query 的 Schema v2.5-HANDS 结构化 JSON 描述（支持附带 BODY 素模图 3 与 EQP 提示）。"""
    base_txt = USER_HANDS_QUERY_V2.format(body_summary=body_summary) if len(images) >= 3 else USER_HANDS_QUERY
    hint = f"\n\n上次输出未通过校验，请修正：{feedback}" if feedback else ""
    return _run_vlm_json(cfg, SYSTEM_HANDS_QUERY + "\n" + HANDS_SCHEMA_HINT, _images_before_text(images, base_txt + _conflict_suffix(conflict_hint) + hint), 1100)


def rerank_hands_grid(hands_crop: Path, grid_path: Path, cfg: VlmConfig, cols: int = 3, rows: int = 3,
                      topn: int = 9, dye_hints: list[str] | None = None, body_crop: Path | None = None,
                      body_summary: str = "", conflict_hint: str = "") -> dict[str, Any]:
    """对 HANDS 候选网格（3×3 或 3×2）执行视觉精排并输出 Top-3（支持仅文字先验而不附 BODY 图 3）。"""
    sys_prompt = RERANK_SYSTEM_HANDS_GRID.format(cols=cols, rows=rows, n=topn)
    hint_line = ("；".join(dye_hints)) if dye_hints else "未标注"
    if body_crop and body_crop.is_file():
        prompt_txt = (
            f"图1为待查角色 HANDS 手部特写，图2为 {topn} 个候选网格，图3为前置识别的 BODY 上衣素模（{body_summary}）。"
            f"请先扣除图3上衣自带袖口/蕾丝并忽略龙娘鳞片后再选最匹配的 HANDS。各格染色能力：{hint_line}。只输出 Top-3 裸 JSON。"
        )
        images = [hands_crop, grid_path, body_crop]
    else:
        prior_txt = f"前置上衣袖型参考：{body_summary}，请先扣除上衣自带袖口/蕾丝并忽略龙娘鳞片。" if body_summary else ""
        prompt_txt = f"图1为待查角色 HANDS 手腕至指尖特写（可能为两只手拼接），图2为 {topn} 个候选网格。{prior_txt}各格染色能力：{hint_line}。只输出 Top-3 裸 JSON。"
        images = [hands_crop, grid_path]
    return _run_vlm_json(cfg, sys_prompt, _images_before_text(images, prompt_txt + _conflict_suffix(conflict_hint)), 520, _rerank_schema(topn), "rerank_top3")
