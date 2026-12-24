"""魔搭 / HTTP 自动更新核心：直连优先绕代理、多线程 Range 并发下载、SHA-256 校验与原子切换。"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

_DIRECT_DOMAINS = ("modelscope.cn", "aliyuncs.com")
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_RANGE_THRESHOLD_BYTES = 8 * 1024 * 1024
_CHUNK_BYTES = 8 * 1024 * 1024


def _should_prefer_direct(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in _DIRECT_DOMAINS)


def open_url_prefer_direct(req: urllib.request.Request, timeout: int = 30):
    """国内 CDN 域名优先绕过系统代理直连；直连失败时自动回退系统代理。"""
    if _should_prefer_direct(req.full_url):
        try:
            return _DIRECT_OPENER.open(req, timeout=timeout), True
        except Exception:  # noqa: BLE001
            pass
    return urllib.request.urlopen(req, timeout=timeout), False


def parse_version(ver: str) -> tuple[Any, ...]:
    """将 '1.0.2' 或 '7.4-v3' 解析为可比较的数字/文本元组。"""
    parts = re.findall(r"\d+|[a-zA-Z]+", str(ver or "").strip().lower())
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def is_newer(remote: str, local: str) -> bool:
    """判断远端版本号是否严格高于本地版本。"""
    if not str(remote or "").strip():
        return False
    return parse_version(remote) > parse_version(local)


def check_updates(manifest_url: str, local_app: str, local_index: str, timeout: int = 12) -> dict[str, Any]:
    """拉取远端 version.json 并比较应用版本与装备索引版本。"""
    url = str(manifest_url or "").strip()
    if not url:
        return {"ok": False, "error": "未配置更新源 URL。"}
    req = urllib.request.Request(url, headers={"User-Agent": "FF14GlamourID-Updater/1.0"})
    try:
        resp, _ = open_url_prefer_direct(req, timeout=timeout)
        with resp:
            manifest = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"检查更新失败：{exc}"}
    app_info = manifest.get("app") if isinstance(manifest.get("app"), dict) else {}
    idx_info = manifest.get("index") if isinstance(manifest.get("index"), dict) else {}
    has_app = is_newer(str(app_info.get("version") or ""), local_app) and bool(app_info.get("url"))
    has_idx = is_newer(str(idx_info.get("version") or ""), local_index) and bool(idx_info.get("url"))
    return {
        "ok": True,
        "manifest": manifest,
        "has_app_update": has_app,
        "has_index_update": has_idx,
        "app": app_info,
        "index": idx_info,
        "notes": str(manifest.get("notes") or ""),
    }


def sha256_file(path: Path) -> str:
    """流式计算本地文件 SHA-256（小写十六进制）。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _probe_range_support(url: str, timeout: int = 20) -> tuple[str, int, bool]:
    """发送 Range: bytes=0-0 探针解析 302 最终 CDN 直链、总大小与 206 支持情况。"""
    req = urllib.request.Request(url, headers={"User-Agent": "FF14GlamourID-Updater/1.0", "Range": "bytes=0-0"})
    try:
        resp, used_direct = open_url_prefer_direct(req, timeout=timeout)
        with resp:
            final_url = resp.geturl() or url
            status = getattr(resp, "status", 200)
            cr = resp.headers.get("Content-Range") or ""
            m = re.search(r"/(\d+)\s*$", cr)
            if status == 206 and m:
                return final_url, int(m.group(1)), used_direct
            cl = int(resp.headers.get("Content-Length") or 0)
            return final_url, cl, used_direct
    except Exception:  # noqa: BLE001
        return url, 0, _should_prefer_direct(url)


def _download_single_stream(
    url: str, tmp: Path, on_progress: Callable[[int, int], None] | None, timeout: int
) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "FF14GlamourID-Updater/1.0"})
    resp, _ = open_url_prefer_direct(req, timeout=timeout)
    with resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_cb = 0.0
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if on_progress and (now - last_cb >= 0.1 or done == total):
                last_cb = now
                on_progress(done, total)


def _download_range_chunk(
    cdn_url: str, used_direct: bool, start: int, end: int, tmp: Path,
    timeout: int, report: Callable[[int], None],
) -> None:
    last_err: Exception | None = None
    for attempt in range(3):
        got_this_try = 0
        try:
            req = urllib.request.Request(
                cdn_url,
                headers={"User-Agent": "FF14GlamourID-Updater/1.0", "Range": f"bytes={start}-{end}"},
            )
            opener = _DIRECT_OPENER if used_direct else urllib.request.build_opener()
            with opener.open(req, timeout=timeout) as resp, tmp.open("r+b") as out:
                if getattr(resp, "status", 200) != 206:
                    raise RuntimeError(f"分片响应非 206（HTTP {getattr(resp, 'status', 0)}）")
                out.seek(start)
                while True:
                    buf = resp.read(256 * 1024)
                    if not buf:
                        break
                    out.write(buf)
                    got_this_try += len(buf)
                    report(len(buf))
            if got_this_try != (end - start + 1):
                raise RuntimeError(f"分片长度不完整：{got_this_try}/{end - start + 1}")
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if got_this_try:
                report(-got_this_try)
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"分片 {start}-{end} 连续重试失败：{last_err}")


def _download_parallel_range(
    cdn_url: str, used_direct: bool, total: int, tmp: Path, workers: int,
    on_progress: Callable[[int, int], None] | None, timeout: int,
) -> None:
    with tmp.open("wb") as out:
        out.truncate(total)
    ranges = [(s, min(total - 1, s + _CHUNK_BYTES - 1)) for s in range(0, total, _CHUNK_BYTES)]
    lock = threading.Lock()
    state = {"done": 0, "last_cb": 0.0}

    def report(delta: int) -> None:
        with lock:
            state["done"] = max(0, state["done"] + delta)
            now = time.monotonic()
            if on_progress and (now - state["last_cb"] >= 0.1 or state["done"] >= total):
                state["last_cb"] = now
                on_progress(state["done"], total)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, min(workers, len(ranges)))) as ex:
        futs = [ex.submit(_download_range_chunk, cdn_url, used_direct, s, e, tmp, timeout, report) for s, e in ranges]
        for fut in futs:
            fut.result()


def download_and_verify(
    url: str,
    dest: Path,
    expected_sha256: str = "",
    on_progress: Callable[[int, int], None] | None = None,
    timeout: int = 120,
    workers: int = 6,
) -> Path:
    """下载更新包（支持魔搭直连 + 多线程 Range 并发）并执行 SHA-256 强制校验。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        cdn_url, total, used_direct = _probe_range_support(url, timeout=min(30, timeout))
        if workers > 1 and total >= _RANGE_THRESHOLD_BYTES:
            try:
                _download_parallel_range(cdn_url, used_direct, total, tmp, workers, on_progress, timeout)
            except Exception:  # noqa: BLE001
                _download_single_stream(url, tmp, on_progress, timeout)
        else:
            _download_single_stream(url, tmp, on_progress, timeout)
        expected = expected_sha256.strip().lower()
        if expected:
            actual = sha256_file(tmp)
            if actual != expected:
                raise ValueError(f"SHA-256 校验不匹配（期望 {expected[:12]}…，实际 {actual[:12]}…）")
        os.replace(tmp, dest)
        return dest
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _resolve_zip_index_root(extracted: Path) -> Path:
    if (extracted / "body").is_dir():
        return extracted
    nested = extracted / "gear_index"
    if (nested / "body").is_dir():
        return nested
    subs = [p for p in extracted.iterdir() if p.is_dir()]
    if len(subs) == 1 and (subs[0] / "body").is_dir():
        return subs[0]
    raise ValueError("索引更新包结构无效：未找到 body/ 等槽位目录。")


def apply_index_update(zip_path: Path, index_dir: Path, new_version: str = "") -> None:
    """解压新索引包并执行原子目录切换；切换失败时自动回滚旧索引。"""
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir = index_dir.with_name(f"{index_dir.name}.bak")
    stage_parent = Path(tempfile.mkdtemp(prefix="idx_stage_", dir=str(index_dir.parent)))
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(stage_parent)
        src_root = _resolve_zip_index_root(stage_parent)
        if new_version:
            (src_root / "version.json").write_text(json.dumps({"index_version": new_version}, ensure_ascii=False, indent=2), encoding="utf-8")
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        had_old = index_dir.exists()
        if had_old:
            os.replace(index_dir, backup_dir)
        try:
            os.replace(src_root, index_dir)
        except Exception:
            if had_old and backup_dir.exists() and not index_dir.exists():
                os.replace(backup_dir, index_dir)
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent, ignore_errors=True)


def extract_app_update(zip_path: Path, stage_dir: Path) -> Path:
    """将应用更新 zip 解压到临时目录；若为单文件 EXE 包则返回该 EXE 路径。"""
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(stage_dir)
    exes = list(stage_dir.glob("*.exe"))
    if len(exes) == 1 and not (stage_dir / "_internal").is_dir():
        return exes[0]
    subs = [p for p in stage_dir.iterdir() if p.is_dir()]
    if len(subs) == 1:
        for exe_name in ("鉴别吧鲶鱼精.exe", "FF14幻化识别器.exe"):
            if not (stage_dir / exe_name).is_file() and (subs[0] / exe_name).is_file():
                return subs[0]
    return stage_dir


def launch_app_updater(data_root: Path, src_path: Path, exe_path: Path) -> None:
    """启动更新器等待主程序及 PyInstaller 父引导进程退出后覆盖新版本并自动重启。"""
    dst_arg = exe_path if src_path.is_file() else exe_path.resolve().parent
    bundled_py = data_root / "runtime" / "python" / "python.exe"
    upd_script = data_root / "engine" / "updater_bin.py"
    fallback_exe = exe_path.resolve().parent / "updater.exe"
    ppid_args = ["--ppid", str(os.getppid())] if getattr(sys, "frozen", False) else []
    if bundled_py.is_file() and upd_script.is_file():
        cmd = [str(bundled_py), str(upd_script), "--pid", str(os.getpid()), *ppid_args, "--src", str(src_path), "--dst", str(dst_arg), "--restart", str(exe_path)]
    elif fallback_exe.is_file():
        cmd = [str(fallback_exe), "--pid", str(os.getpid()), *ppid_args, "--src", str(src_path), "--dst", str(dst_arg), "--restart", str(exe_path)]
    else:
        raise FileNotFoundError("未找到可用的自动更新组件（engine/updater_bin.py 或 updater.exe）。")
    flags = 0x00000008 if os.name == "nt" else 0
    subprocess.Popen(cmd, cwd=str(data_root), creationflags=flags)
