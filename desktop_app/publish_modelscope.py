"""魔搭社区（ModelScope）发布打包脚本：生成单文件免解压 EXE、热更新包、离线分包与 version.json。"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PORTABLE_DIR = ROOT / "dist" / "FF14GlamourID"
RELEASE_DIR = ROOT / "ms_release"
VISION_MODELS = ("facebook--dinov3-vitb16-pretrain-lvd1689m", "usyd-community--vitpose-base-simple")
DEFAULT_REPO = "Dendrobiumnobile/ff14-glamour-id-releases"
DEFAULT_NOTES = (
    "鉴别吧鲶鱼精 v1.0.2（索引 7.4-v5）："
    "1) 界面体验升级：浅色模式换为护眼浅米黄色调，同步放大深/浅双主题字号与控件比例、收紧多余留白，右侧空态升级为居中三步引导；"
    "2) 五部位识别精度提升（零重建索引）：手部单手自适应放大修复留白、鞋靴非对称靴筒惩罚与灰度权重优化、"
    "头部增强 7.0 脸部配饰/护目镜/非种族角饰提示词、下装移除裤长过杀惩罚、上衣增加拉拉肥领肩保护+反同色偏见重排+条件触发两段 Top-18 精排"
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _zip_dirs(
    sources: list[tuple[Path, str]],
    zip_path: Path,
    compress: int = zipfile.ZIP_DEFLATED,
) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    level = 6 if compress == zipfile.ZIP_DEFLATED else None
    with zipfile.ZipFile(zip_path, "w", compression=compress, compresslevel=level) as zf:
        for src_dir, prefix in sources:
            if not src_dir.is_dir():
                raise FileNotFoundError(f"缺少打包源目录：{src_dir}")
            for item in sorted(src_dir.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(src_dir)
                arcname = f"{prefix}/{rel.as_posix()}" if prefix else rel.as_posix()
                zf.write(item, arcname)
    return zip_path


def _pkg_entry(file_path: Path, base_url: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "url": f"{base_url}/{file_path.name}",
        "sha256": _sha256(file_path),
        "size_bytes": file_path.stat().st_size,
    }
    if extra:
        entry.update(extra)
    return entry


def _build_heavy_packs(portable_dir: Path, release_dir: Path, base_url: str, skip_heavy: bool) -> dict[str, dict[str, Any]]:
    specs = [
        ("runtime", "CPU Python 推理运行时", "runtime-cpu-v1.zip", "runtime",
         [(portable_dir / "runtime", "runtime")], zipfile.ZIP_DEFLATED),
        ("bge_m3", "BGE-M3 文本向量模型 (fp16)", "model-bge-m3-fp16.zip", "models/BAAI--bge-m3",
         [(portable_dir / "models" / "BAAI--bge-m3", "BAAI--bge-m3")], zipfile.ZIP_STORED),
        ("vision", "DINOv3 + ViTPose 视觉模型", "model-vision-v1.zip", "models",
         [(portable_dir / "models" / m, m) for m in VISION_MODELS], zipfile.ZIP_STORED),
    ]
    out: dict[str, dict[str, Any]] = {}
    for key, label, fname, target_subdir, sources, comp in specs:
        zpath = release_dir / fname
        if skip_heavy and zpath.is_file():
            print(f"[modelscope] 复用已有分包：{fname}")
        else:
            print(f"[modelscope] 打包初始化分包：{fname}")
            _zip_dirs(sources, zpath, compress=comp)
        out[key] = _pkg_entry(zpath, base_url, {"label": label, "target_subdir": target_subdir})
    return out


def build_release(
    app_version: str = "1.0.2",
    index_version: str = "7.4-v5",
    repo: str = DEFAULT_REPO,
    notes: str = DEFAULT_NOTES,
    portable_dir: Path = PORTABLE_DIR,
    release_dir: Path = RELEASE_DIR,
    skip_heavy: bool = False,
) -> Path:
    """生成单文件 EXE 分发产物、热更新 zip、离线资源分包与 version.json。"""
    if not portable_dir.is_dir():
        raise FileNotFoundError(f"未找到便携版构建目录：{portable_dir}（请先运行 build_portable.py）")
    exe_src = portable_dir / "鉴别吧鲶鱼精.exe"
    if not exe_src.is_file():
        raise FileNotFoundError(f"未找到单文件 EXE：{exe_src}")
    release_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"https://www.modelscope.cn/datasets/{repo.strip('/')}/resolve/master"

    lite_exe = release_dir / f"鉴别吧鲶鱼精-v{app_version}.exe"
    print(f"[modelscope] 输出单文件免解压 EXE：{lite_exe.name}")
    shutil.copy2(exe_src, lite_exe)

    app_zip = release_dir / f"app-v{app_version}.zip"
    print(f"[modelscope] 打包单文件自更新包：{app_zip.name}")
    with zipfile.ZipFile(app_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(exe_src, "鉴别吧鲶鱼精.exe")
    app_entry = _pkg_entry(app_zip, base_url, {"version": app_version})

    idx_zip = release_dir / f"index-v{index_version}.zip"
    print(f"[modelscope] 打包索引更新包：{idx_zip.name}")
    _zip_dirs([(portable_dir / "data" / "gear_index", "")], idx_zip)
    idx_entry = _pkg_entry(idx_zip, base_url, {"version": index_version})

    # 默认清理旧版本及旧品牌名产物（仅在本次新版产物均已生成后执行，避免误删重型共享分包）
    keep_names = {lite_exe.name, app_zip.name, idx_zip.name}
    for pattern in ("鉴别吧鲶鱼精-v*.exe", "FF14幻化识别器-v*.exe", "app-v*.zip", "index-v*.zip", "FF14GlamourID-v*-Lite.zip"):
        for old_file in release_dir.glob(pattern):
            if old_file.is_file() and old_file.name not in keep_names:
                print(f"[modelscope] 清理旧版本产物：{old_file.name}")
                old_file.unlink(missing_ok=True)

    bootstrap = _build_heavy_packs(portable_dir, release_dir, base_url, skip_heavy=skip_heavy)
    bootstrap["index"] = {
        **idx_entry,
        "label": "五部位装备特征索引库",
        "target_subdir": "data/gear_index",
    }

    manifest = {
        "app": app_entry,
        "index": idx_entry,
        "lite": _pkg_entry(lite_exe, base_url, {"version": app_version}),
        "bootstrap": bootstrap,
        "notes": notes,
    }
    ver_path = release_dir / "version.json"
    ver_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[modelscope] 已生成发布清单：{ver_path}")
    return ver_path


def main() -> int:
    ap = argparse.ArgumentParser(description="生成魔搭社区（ModelScope）单文件免解压版发布包")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="魔搭公开数据集路径（namespace/dataset）")
    ap.add_argument("--app-version", default="1.0.2", help="应用版本号")
    ap.add_argument("--index-version", default="7.4-v5", help="装备索引版本号")
    ap.add_argument("--notes", default=DEFAULT_NOTES, help="更新说明")
    ap.add_argument("--skip-heavy", action="store_true", help="复用已有的 runtime/model 分包 zip")
    args = ap.parse_args()
    build_release(args.app_version, args.index_version, args.repo, args.notes, skip_heavy=args.skip_heavy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
