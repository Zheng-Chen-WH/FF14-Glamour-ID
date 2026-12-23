"""常驻本地 CPU 推理引擎进程：离线加载 3 模型与 5 槽位索引，通过 stdin/stdout JSON 行通信。"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

# 保存协议输出通道，并将第三方库的杂散 stdout 重定向到 stderr，避免破坏 JSON 行协议
_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr


def _emit(payload: dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _resolve_layout() -> tuple[Path, Path, Path, Path]:
    here = Path(__file__).resolve().parent
    if (here / "tools" / "gear_recognize").is_dir():
        root = here.parent
        engine_root = here
    else:
        root = here.parent
        engine_root = root
    if str(engine_root) not in sys.path:
        sys.path.insert(0, str(engine_root))
    return root, root / "data" / "gear_index", root / "models", root / "cache" / "outputs"


def _configure_offline_env(models_dir: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    bge_dir = models_dir / "BAAI--bge-m3"
    if bge_dir.is_dir():
        os.environ["GEAR_RECOGNIZE_BGE_DIR"] = str(bge_dir)


def _preload_all(index_root: Path, models_dir: Path) -> tuple[dict[str, Any], Any]:
    from tools.gear_recognize.cropper import _load_vitpose_cpu
    from tools.gear_recognize.feet_retrieval import FeetRetriever
    from tools.gear_recognize.hands_retrieval import HandsRetriever
    from tools.gear_recognize.head_retrieval import HeadRetriever
    from tools.gear_recognize.legs_retrieval import LegsRetriever
    from tools.gear_recognize.retrieval import BodyRetriever, _load_bge_cpu, load_dinov3_cpu
    from tools.gear_recognize.similar import SimilarEngine

    _emit({"type": "status", "message": "正在离线加载文本向量模型 (BGE-M3)..."})
    _load_bge_cpu()
    _emit({"type": "status", "message": "正在离线加载视觉模型 (DINOv3)..."})
    load_dinov3_cpu(models_dir / "facebook--dinov3-vitb16-pretrain-lvd1689m")
    _emit({"type": "status", "message": "正在离线加载人体姿态模型 (ViTPose)..."})
    _load_vitpose_cpu(models_dir / "usyd-community--vitpose-base-simple")

    _emit({"type": "status", "message": "正在预热五部位装备索引..."})
    retrievers = {
        "head": HeadRetriever(index_root / "head"),
        "body": BodyRetriever(index_root / "body"),
        "hands": HandsRetriever(index_root / "hands"),
        "legs": LegsRetriever(index_root / "legs"),
        "feet": FeetRetriever(index_root / "feet"),
    }
    sim_engine = SimilarEngine(index_root, retrievers=retrievers)
    return retrievers, sim_engine


def _handle_recognize(req: dict[str, Any], index_root: Path, models_dir: Path, out_dir: Path) -> dict[str, Any]:
    from tools.gear_recognize import recognize as rec
    from tools.gear_recognize.vlm_client import load_vlm_config

    slot = str(req.get("slot") or "outfit").strip().lower()
    image_path = Path(str(req.get("image") or ""))
    if not image_path.is_file():
        return {"ok": False, "error": f"找不到待识别图片：{image_path}"}
    cfg_raw = req.get("config") or {}
    vcfg = load_vlm_config(
        backend="api",
        base_url=str(cfg_raw.get("api_base_url") or ""),
        model=str(cfg_raw.get("model") or ""),
        api_key=str(cfg_raw.get("api_key") or ""),
        timeout_sec=int(cfg_raw.get("timeout_sec", 120)),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if slot == "outfit":
        return rec.recognize_outfit(image_path, index_root, models_dir, out_dir, vcfg)
    if slot == "head":
        return rec.recognize_head(image_path, index_root / "head", models_dir, out_dir, vcfg)
    if slot == "body":
        return rec.recognize_body(image_path, index_root / "body", models_dir, out_dir, vcfg)
    if slot == "hands":
        return rec.recognize_hands(image_path, index_root / "hands", models_dir, out_dir, vcfg, body_index_dir=index_root / "body")
    if slot == "legs":
        return rec.recognize_legs(image_path, index_root / "legs", models_dir, out_dir, vcfg, body_index_dir=index_root / "body")
    if slot == "feet":
        return rec.recognize_feet(image_path, index_root / "feet", models_dir, out_dir, vcfg)
    return {"ok": False, "error": f"不支持的部位：{slot}"}


def _read_index_version(index_root: Path) -> str:
    vf = index_root / "version.json"
    if vf.is_file():
        try:
            data = json.loads(vf.read_text(encoding="utf-8"))
            ver = str(data.get("index_version") or data.get("version") or "").strip()
            if ver:
                return ver
        except (OSError, ValueError):
            pass
    mf = index_root / "item_meta.json"
    if mf.is_file():
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
            ver = str(data.get("version") or "").strip()
            if ver:
                return ver
        except (OSError, ValueError):
            pass
    return ""


def _handle_similar_cmd(cmd: str, msg: dict[str, Any], sim_engine: Any) -> dict[str, Any]:
    flt = msg.get("filters") or {}
    slot = str(msg.get("slot") or "all").strip().lower()
    limit = int(msg.get("limit") or 12)
    if cmd == "suggest":
        items = sim_engine.suggest_items(str(msg.get("query") or ""), slot=slot, limit=limit)
        return {"ok": True, "mode": "suggest", "items": items}
    if cmd == "similar_item":
        return sim_engine.find_similar_by_item(
            slot=slot,
            item_id=int(msg.get("item_id") or 0),
            name=str(msg.get("name") or ""),
            group_key=str(msg.get("group_key") or ""),
            variant_id=str(msg.get("variant_id") or ""),
            filters=flt,
            limit=limit,
        )
    if cmd == "similar_desc":
        return sim_engine.search_by_description(
            str(msg.get("query") or ""),
            slot=slot,
            filters=flt,
            limit=limit,
        )
    return {"ok": False, "error": f"不支持的同模检索指令：{cmd}"}


def main() -> int:
    root, index_root, models_dir, out_dir = _resolve_layout()
    _configure_offline_env(models_dir)
    try:
        _retrievers, sim_engine = _preload_all(index_root, models_dir)
        _emit({"type": "ready", "root": str(root), "index_version": _read_index_version(index_root)})
    except Exception as exc:  # noqa: BLE001
        _emit({"type": "error", "fatal": True, "error": f"本地离线引擎初始化失败：{exc}"})
        traceback.print_exc(file=sys.stderr)
        return 1

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as exc:
            _emit({"type": "error", "error": f"请求 JSON 解析失败：{exc}"})
            continue
        cmd = str(msg.get("cmd") or "").strip().lower()
        req_id = msg.get("id")
        if cmd == "ping":
            _emit({"type": "pong", "id": req_id})
        elif cmd == "quit":
            _emit({"type": "bye", "id": req_id})
            return 0
        elif cmd == "recognize":
            slot = str(msg.get("slot") or "outfit")
            _emit({"type": "status", "id": req_id, "message": f"正在识别 {slot.upper()}..."})
            try:
                res = _handle_recognize(msg, index_root, models_dir, out_dir)
                _emit({"type": "result", "id": req_id, "data": res})
            except Exception as exc:  # noqa: BLE001
                _emit({"type": "error", "id": req_id, "error": str(exc)})
                traceback.print_exc(file=sys.stderr)
        elif cmd in ("suggest", "similar_item", "similar_desc"):
            try:
                res = _handle_similar_cmd(cmd, msg, sim_engine)
                ev_type = "suggest_result" if cmd == "suggest" else "similar_result"
                _emit({"type": ev_type, "id": req_id, "data": res})
            except Exception as exc:  # noqa: BLE001
                ev_type = "suggest_result" if cmd == "suggest" else "similar_result"
                _emit({"type": ev_type, "id": req_id, "data": {"ok": False, "error": str(exc)}})
                traceback.print_exc(file=sys.stderr)
        else:
            _emit({"type": "error", "id": req_id, "error": f"未知指令：{cmd}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
