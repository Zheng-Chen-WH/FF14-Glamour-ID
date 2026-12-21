"""Cloudflare R2 发布打包脚本：生成 index zip、app zip、SHA-256 与 version.json。"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORTABLE_DIR = ROOT / "dist" / "FF14GlamourID"
RELEASE_DIR = ROOT / "r2_release"
APP_SKIP_DIRS = {"models", "data", "runtime", "cache"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _zip_dir(src_dir: Path, zip_path: Path, skip_top: set[str] | None = None) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(src_dir.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(src_dir)
            if skip_top and rel.parts[0].lower() in skip_top:
                continue
            zf.write(item, rel.as_posix())


def build_release(app_version: str, index_version: str, public_base_url: str, notes: str) -> Path:
    """从 dist/FF14GlamourID 生成可直接上传 Cloudflare R2 的发布产物。"""
    if not PORTABLE_DIR.is_dir():
        raise FileNotFoundError(f"未找到便携版构建目录：{PORTABLE_DIR}（请先运行 build_portable.py）")
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    base = public_base_url.rstrip("/")

    idx_name = f"index-v{index_version}.zip"
    idx_zip = RELEASE_DIR / idx_name
    print(f"[r2] 打包索引更新包：{idx_zip.name}")
    _zip_dir(PORTABLE_DIR / "data" / "gear_index", idx_zip)
    idx_sha = _sha256(idx_zip)

    app_name = f"app-v{app_version}.zip"
    app_zip = RELEASE_DIR / app_name
    print(f"[r2] 打包轻量程序更新包（不含 models/data/runtime）：{app_zip.name}")
    _zip_dir(PORTABLE_DIR, app_zip, skip_top=APP_SKIP_DIRS)
    app_sha = _sha256(app_zip)

    manifest = {
        "app": {
            "version": app_version,
            "url": f"{base}/{app_name}" if base else app_name,
            "sha256": app_sha,
            "size_bytes": app_zip.stat().st_size,
        },
        "index": {
            "version": index_version,
            "url": f"{base}/{idx_name}" if base else idx_name,
            "sha256": idx_sha,
            "size_bytes": idx_zip.stat().st_size,
        },
        "notes": notes,
    }
    ver_path = RELEASE_DIR / "version.json"
    ver_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[r2] 已生成发布清单：{ver_path}")
    return ver_path


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 Cloudflare R2 自动更新发布包")
    ap.add_argument("--app-version", default="1.0.0", help="应用版本号")
    ap.add_argument("--index-version", default="7.4-v3", help="装备索引版本号")
    ap.add_argument("--base-url", default="https://your-r2-domain.example.com", help="R2 公开访问根域名")
    ap.add_argument("--notes", default="初始便携版发布", help="更新说明")
    args = ap.parse_args()
    build_release(args.app_version, args.index_version, args.base_url, args.notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
