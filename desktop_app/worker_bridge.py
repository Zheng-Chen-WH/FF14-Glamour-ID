"""PySide6 与常驻 CPU worker.py 子进程的异步 JSON 行通信桥接器。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from .maintenance import append_log
from .version import resolve_data_root

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class WorkerBridge(QObject):
    """管理 worker.py 生命周期并把后台 JSON 事件转发为 Qt 信号。"""

    status_changed = Signal(str)
    engine_ready = Signal(str)
    result_ready = Signal(str, dict)
    suggest_ready = Signal(str, dict)
    similar_ready = Signal(str, dict)
    error_occurred = Signal(str, bool)

    def __init__(self, data_root: Path | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._root: Path = data_root if data_root is not None else resolve_data_root()
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._ready = False

    def _locate_worker_cmd(self) -> tuple[list[str], Path]:
        root = self._root
        bundled_py = root / "runtime" / "python" / "python.exe"
        bundled_worker = root / "engine" / "worker.py"
        if bundled_py.is_file() and bundled_worker.is_file():
            return [str(bundled_py), "-u", str(bundled_worker)], root
        src_worker = root / "desktop_app" / "worker.py"
        py_exe = sys.executable if not getattr(sys, "frozen", False) else "python"
        return [str(py_exe), "-u", str(src_worker)], root

    def start(self) -> None:
        """启动本地 CPU 推理子进程并开启后台读线程。"""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            self._ready = False
            cmd, cwd = self._locate_worker_cmd()
            self.status_changed.emit("正在启动本地离线识别引擎...")
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    cwd=str(cwd),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    creationflags=_CREATE_NO_WINDOW,
                )
            except OSError as exc:
                msg = f"无法启动识别引擎：{exc}"
                append_log(self._root, "bridge", msg)
                self.error_occurred.emit(msg, True)
                return
            proc = self._proc
        threading.Thread(target=self._reader_loop, args=(proc,), daemon=True).start()
        threading.Thread(target=self._stderr_drain, args=(proc,), daemon=True).start()

    def _stderr_drain(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        for raw in proc.stderr:
            line = raw.rstrip("\r\n")
            if line:
                append_log(self._root, "worker", line)

    def _reader_loop(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            self._dispatch_msg(msg)
        code = proc.poll()
        with self._lock:
            is_current = self._proc is proc
            if is_current:
                self._ready = False
        if is_current and code not in (None, 0):
            msg = f"识别引擎意外退出（退出码 {code}），可点击重新启动。"
            append_log(self._root, "bridge", msg)
            self.error_occurred.emit(msg, True)

    def _dispatch_msg(self, msg: dict[str, Any]) -> None:
        mtype = str(msg.get("type") or "")
        if mtype == "status":
            self.status_changed.emit(str(msg.get("message") or ""))
        elif mtype == "ready":
            with self._lock:
                self._ready = True
            self.engine_ready.emit(str(msg.get("index_version") or ""))
        elif mtype == "result":
            self.result_ready.emit(str(msg.get("id") or ""), dict(msg.get("data") or {}))
        elif mtype == "suggest_result":
            self.suggest_ready.emit(str(msg.get("id") or ""), dict(msg.get("data") or {}))
        elif mtype == "similar_result":
            self.similar_ready.emit(str(msg.get("id") or ""), dict(msg.get("data") or {}))
        elif mtype == "error":
            err_msg = str(msg.get("error") or "未知错误")
            append_log(self._root, "worker-error", err_msg)
            self.error_occurred.emit(err_msg, bool(msg.get("fatal")))

    def is_ready(self) -> bool:
        with self._lock:
            return self._ready and self._proc is not None and self._proc.poll() is None

    def send_recognize(self, image_path: str, slot: str, cfg: dict[str, Any]) -> str | None:
        """向子进程发送识别请求并返回请求 ID；引擎未就绪返回 None。"""
        req_id = uuid.uuid4().hex[:12]
        payload = {"id": req_id, "cmd": "recognize", "image": image_path, "slot": slot, "config": cfg}
        if not self._send_json(payload):
            self.error_occurred.emit("本地识别引擎尚未就绪，请稍候再试。", False)
            return None
        return req_id

    def send_suggest(self, query: str, slot: str = "all", limit: int = 16) -> str | None:
        """发送装备名联想补全请求（纯离线毫秒级）。"""
        req_id = uuid.uuid4().hex[:12]
        payload = {"id": req_id, "cmd": "suggest", "query": query, "slot": slot, "limit": limit}
        return req_id if self._send_json(payload) else None

    def send_similar_item(
        self,
        slot: str = "all",
        item_id: int = 0,
        name: str = "",
        group_key: str = "",
        variant_id: str = "",
        filters: dict[str, bool] | None = None,
        limit: int = 12,
    ) -> str | None:
        """发送指定装备的真·同模与相似版型平替查询请求。"""
        req_id = uuid.uuid4().hex[:12]
        payload = {
            "id": req_id, "cmd": "similar_item", "slot": slot,
            "item_id": int(item_id or 0), "name": name,
            "group_key": group_key, "variant_id": variant_id,
            "filters": dict(filters or {}), "limit": int(limit),
        }
        return req_id if self._send_json(payload) else None

    def send_similar_desc(
        self,
        query: str,
        slot: str = "all",
        filters: dict[str, bool] | None = None,
        limit: int = 12,
    ) -> str | None:
        """发送自由中文外观描述搜索请求。"""
        req_id = uuid.uuid4().hex[:12]
        payload = {
            "id": req_id, "cmd": "similar_desc", "query": query,
            "slot": slot, "filters": dict(filters or {}), "limit": int(limit),
        }
        return req_id if self._send_json(payload) else None

    def _send_json(self, payload: dict[str, Any]) -> bool:
        with self._lock:
            if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
                return False
            try:
                self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
                return True
            except OSError:
                return False

    def stop(self) -> None:
        """优雅关闭子进程。"""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._ready = False
        if proc is None:
            return
        try:
            if proc.stdin is not None and proc.poll() is None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.terminate()

    def restart(self) -> None:
        """重启推理引擎（用于索引热更新完成或异常恢复后）。"""
        self.stop()
        self.start()
