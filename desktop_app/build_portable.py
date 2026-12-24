"""构建单文件免解压 EXE 与离线目录，运行与模型资产的来源目录可用环境变量覆盖。"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST_ROOT = ROOT / "dist"
OUT_DIR = DIST_ROOT / "FF14GlamourID"
WORK_DIR = DIST_ROOT / "_pyinstaller_build"
ONEFILE_EXE = DIST_ROOT / "鉴别吧鲶鱼精.exe"

RUNTIME_PYTHON_DIR = Path(os.environ.get(
    "FF14_GLAMOUR_RUNTIME_PYTHON_DIR", str(ROOT / "vendor" / "runtime" / "python"),
))
RUNTIME_SITE_PACKAGES_DIR = Path(os.environ.get(
    "FF14_GLAMOUR_RUNTIME_SITE_PACKAGES_DIR", str(ROOT / "vendor" / "runtime" / "site-packages"),
))
VISION_MODELS_DIR = Path(os.environ.get(
    "FF14_GLAMOUR_VISION_MODELS_DIR", str(ROOT / "vendor" / "models"),
))
BGE_CACHE_HUB = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3" / "snapshots"
EXCLUDE_MODS = ["torch", "torchvision", "numpy", "PIL", "transformers", "scipy", "matplotlib", "tkinter", "unittest", "pydoc"]
INDEX_VERSION = "7.4-v5"


def _copy_dir(src: Path, dst: Path, extra_ignores: tuple[str, ...] = ()) -> None:
    if not src.is_dir():
        raise FileNotFoundError(f"缺少源目录：{src}")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store", *extra_ignores)
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def _prepare_engine_dir(dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    _copy_dir(ROOT / "tools" / "gear_recognize", dst / "tools" / "gear_recognize", extra_ignores=("audit_db.py", "pack_*.py"))
    (dst / "tools" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(ROOT / "desktop_app" / "worker.py", dst / "worker.py")
    shutil.copy2(ROOT / "desktop_app" / "updater_bin.py", dst / "updater_bin.py")
    return dst


def _build_onefile_exe(staged_engine: Path) -> Path:
    sep = ";" if os.name == "nt" else ":"
    qss = ROOT / "desktop_app" / "theme.qss"
    qss_light = ROOT / "desktop_app" / "theme_light.qss"
    assets_dir = ROOT / "desktop_app" / "assets"
    icon_ico = assets_dir / "app_icon.ico"
    icon_png = assets_dir / "app_icon.png"
    stage_dist = WORK_DIR / "dist_onefile"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--onefile", "--windowed",
        "--name", "鉴别吧鲶鱼精",
        "--distpath", str(stage_dist),
        "--workpath", str(WORK_DIR / "onefile"),
        "--specpath", str(WORK_DIR / "specs"),
        "--paths", str(ROOT),
        "--add-data", f"{qss}{sep}.",
        "--add-data", f"{qss_light}{sep}.",
        "--add-data", f"{staged_engine}{sep}bundled_engine",
    ]
    if icon_ico.is_file():
        cmd.extend(["--icon", str(icon_ico), "--add-data", f"{icon_ico}{sep}."])
    if icon_png.is_file():
        cmd.extend(["--add-data", f"{icon_png}{sep}."])
    for mod in EXCLUDE_MODS:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "desktop_app" / "main.py"))
    print("[build] 运行 PyInstaller (--onefile): 鉴别吧鲶鱼精.exe")
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    built_exe = stage_dist / "鉴别吧鲶鱼精.exe"
    if not built_exe.is_file():
        raise FileNotFoundError(f"PyInstaller 未生成单文件 EXE：{built_exe}")
    DIST_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_exe, ONEFILE_EXE)
    shutil.copy2(built_exe, OUT_DIR / "鉴别吧鲶鱼精.exe")
    # 清理旧品牌名 EXE 残留与旧 --onedir 残留产物
    (DIST_ROOT / "FF14幻化识别器.exe").unlink(missing_ok=True)
    (OUT_DIR / "FF14幻化识别器.exe").unlink(missing_ok=True)
    old_internal = OUT_DIR / "_internal"
    if old_internal.exists():
        shutil.rmtree(old_internal, ignore_errors=True)
    (OUT_DIR / "updater.exe").unlink(missing_ok=True)
    shutil.copy2(qss, OUT_DIR / "theme.qss")
    shutil.copy2(qss_light, OUT_DIR / "theme_light.qss")
    return ONEFILE_EXE


def _bundle_runtime() -> None:
    rt_root = OUT_DIR / "runtime"
    print("[build] 复制便携 CPU Python 运行时与 site-packages...")
    _copy_dir(RUNTIME_PYTHON_DIR, rt_root / "python")
    _copy_dir(RUNTIME_SITE_PACKAGES_DIR, rt_root / "site-packages")
    pth_content = "python312.zip\n.\n..\\site-packages\n..\\..\\engine\nimport site\n"
    (rt_root / "python" / "python312._pth").write_text(pth_content, encoding="utf-8")
    # 补齐 MSVCP140 动态库，避免未安装 VC++ 运行库的新电脑加载 torch 报错
    for dll in ("MSVCP140.dll", "MSVCP140_1.dll"):
        target = rt_root / "python" / dll.lower()
        for src in (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / dll,):
            if src.is_file():
                shutil.copy2(src, target)
                break


def _bundle_engine(staged_engine: Path) -> None:
    eng = OUT_DIR / "engine"
    if eng.exists():
        shutil.rmtree(eng)
    print("[build] 同步推理引擎代码与内置更新脚本...")
    _copy_dir(staged_engine, eng)


def _find_bge_snapshot_files() -> tuple[Path, Path]:
    if not BGE_CACHE_HUB.is_dir():
        raise FileNotFoundError(f"未找到本地 BGE-M3 缓存目录：{BGE_CACHE_HUB}")
    tok_dir: Path | None = None
    weight_file: Path | None = None
    for snap in sorted(BGE_CACHE_HUB.iterdir()):
        if not snap.is_dir():
            continue
        if (snap / "tokenizer.json").is_file() and (snap / "config.json").is_file():
            tok_dir = snap
        if (snap / "model.safetensors").is_file():
            weight_file = snap / "model.safetensors"
        elif weight_file is None and (snap / "pytorch_model.bin").is_file():
            weight_file = snap / "pytorch_model.bin"
    if tok_dir is None or weight_file is None:
        raise FileNotFoundError("BGE-M3 缓存缺少 tokenizer 或权重文件。")
    return tok_dir, weight_file


def _export_bge_fp16(dst: Path, force: bool = False) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    out_st = dst / "model.safetensors"
    if out_st.is_file() and out_st.stat().st_size > 900 * 1024 * 1024 and not force:
        print(f"[build] 复用已导出的 BGE-M3 fp16 权重：{out_st}")
        return
    tok_dir, weight_file = _find_bge_snapshot_files()
    for item in tok_dir.iterdir():
        if item.name in {"model.safetensors", "pytorch_model.bin"}:
            continue
        target = dst / item.name
        if item.is_dir():
            _copy_dir(item, target)
        else:
            shutil.copy2(item, target)
    print(f"[build] 正在将 BGE-M3 导出为 fp16 safetensors（源：{weight_file.name}）...")
    code = (
        "import sys, torch\n"
        "from safetensors.torch import load_file, save_file\n"
        "src, dst = sys.argv[1], sys.argv[2]\n"
        "sd = load_file(src) if src.endswith('.safetensors') else torch.load(src, map_location='cpu', weights_only=True)\n"
        "fp16 = {k: (v.to(torch.float16) if torch.is_floating_point(v) else v) for k, v in sd.items()}\n"
        "save_file(fp16, dst)\n"
        "print('EXPORT_FP16_OK', len(fp16))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        script = Path(tf.name)
    try:
        py_cpu = OUT_DIR / "runtime" / "python" / "python.exe"
        subprocess.run([str(py_cpu), str(script), str(weight_file), str(out_st)], check=True)
    finally:
        script.unlink(missing_ok=True)


def _bundle_models(force: bool = False) -> None:
    models_out = OUT_DIR / "models"
    _export_bge_fp16(models_out / "BAAI--bge-m3", force=force)
    for name in ("facebook--dinov3-vitb16-pretrain-lvd1689m", "usyd-community--vitpose-base-simple"):
        dst = models_out / name
        if dst.is_dir() and not force:
            print(f"[build] 复用已打包模型：{dst}")
            continue
        print(f"[build] 复制离线模型：{name}")
        _copy_dir(VISION_MODELS_DIR / name, dst)


def _bundle_index() -> None:
    dst = OUT_DIR / "data" / "gear_index"
    if dst.exists():
        shutil.rmtree(dst)
    print("[build] 复制五部位装备索引...")
    _copy_dir(ROOT / "data" / "gear_index", dst)
    (dst / "version.json").write_text(
        json.dumps({"index_version": INDEX_VERSION}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_readme() -> None:
    text = (
        "鉴别吧鲶鱼精 — FF14 幻化识别与同模工具（单文件免解压版 / 完整离线目录两用）\n"
        "=====================================================================\n\n"
        "1. 轻量免解压用法：直接把单个「鉴别吧鲶鱼精.exe」发给朋友或放到桌面双击即可。\n"
        "   - 首次运行只需填入自己的 DeepSeek sk-... Key，然后会提示下载一次性离线资源（支持改选 D 盘）。\n"
        "   - 默认离线数据存放在 %LOCALAPPDATA%\\FF14GlamourID，绝不弄乱桌面；下完后永久离线运行。\n\n"
        "2. 完整离线用法：直接把整个 FF14GlamourID 文件夹拷到另一台 64 位 Windows 电脑，双击即秒开。\n"
        "3. 充值与获取 Key 地址：https://platform.deepseek.com/\n"
        "4. 更新源默认使用魔搭社区（ModelScope）公开数据集；如需关闭自动检查，可在「接口设置」填入 off。\n"
    )
    (OUT_DIR / "使用说明.txt").write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="构建单文件 鉴别吧鲶鱼精.exe 与离线便携目录")
    ap.add_argument("--force-models", action="store_true", help="强制重新导出与复制模型文件")
    args = ap.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    staged_engine = _prepare_engine_dir(WORK_DIR / "bundled_engine")
    _build_onefile_exe(staged_engine)
    _bundle_runtime()
    _bundle_engine(staged_engine)
    _bundle_models(force=args.force_models)
    _bundle_index()
    _write_readme()
    shutil.rmtree(WORK_DIR, ignore_errors=True)
    print(f"[build] 完成！单文件 EXE：{ONEFILE_EXE}；完整离线目录：{OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
