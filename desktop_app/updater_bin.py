"""独立更新器（纯标准库）：支持单文件 EXE 替换或绿色目录覆盖，等待主进程退出并自动重启。"""
from __future__ import annotations

import argparse
import ctypes
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROTECTED_DIRS = {"models", "data", "runtime", "cache"}
SYNCHRONIZE = 0x00100000


def _wait_pid_exit(pid: int, timeout_sec: float = 30.0) -> None:
    if pid <= 0 or sys.platform != "win32":
        return
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(SYNCHRONIZE, False, int(pid))
    if not handle:
        return
    try:
        k32.WaitForSingleObject(handle, int(timeout_sec * 1000))
    finally:
        k32.CloseHandle(handle)


def _copy_with_retry(src_file: Path, dst_file: Path, attempts: int = 12) -> None:
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        try:
            shutil.copy2(src_file, dst_file)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5)


def _copy_tree_safe(src: Path, dst: Path) -> None:
    for item in src.iterdir():
        if item.name.lower() in PROTECTED_DIRS:
            continue
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            if item.name.lower() == "updater.exe":
                continue
            _copy_with_retry(item, target)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FF14 幻化装备识别器独立自动更新器")
    ap.add_argument("--pid", type=int, default=0, help="待等待退出的主程序 PID")
    ap.add_argument("--src", required=True, help="新版本 EXE 文件或解压目录")
    ap.add_argument("--dst", required=True, help="目标 EXE 文件或安装目录")
    ap.add_argument("--restart", default="", help="更新完成后重新启动的 EXE 路径")
    args = ap.parse_args(argv)

    src, dst = Path(args.src), Path(args.dst)
    if not src.exists():
        print(f"[updater] 源路径不存在: {src}", file=sys.stderr)
        return 1

    print(f"[updater] 等待主程序 PID={args.pid} 退出...")
    _wait_pid_exit(args.pid)
    time.sleep(0.4)

    if src.is_file():
        target = dst if dst.suffix.lower() == ".exe" else (dst / src.name)
        print(f"[updater] 正在替换单文件程序 -> {target}")
        _copy_with_retry(src, target)
    else:
        if not dst.is_dir():
            print(f"[updater] 目标目录不存在: {dst}", file=sys.stderr)
            return 1
        print("[updater] 正在覆盖应用目录（保留 models/data/runtime/cache）...")
        _copy_tree_safe(src, dst)
    print("[updater] 更新完成。")

    if args.restart and Path(args.restart).is_file():
        subprocess.Popen([args.restart], cwd=str(Path(args.restart).resolve().parent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
