import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import time
import wave
import json
import datetime
import asyncio
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from pathlib import Path
from urllib.parse import unquote
import re
import shutil
import tempfile
import uuid
import threading
from typing import Any, Dict, List, Optional
from app_version import APP_VERSION
from asr_providers import asr_model_label, create_asr_provider
from llm_openai_compat import build_openai_base_url, list_openai_models, openai_chat_text
from memo_ai_prompts import normalize_memo_ai_settings
from memo_templates import load_memo_templates
from auto_recording import normalize_auto_recording, within_schedule, RecordingSession
from session_store import SessionIndex, parse_session_name, decode_chart_id

from client_auth import ClientAuth, USERS_FILE, current_recorder, server_host
import numpy as np
from fastapi import Depends, FastAPI, WebSocket, WebSocketDisconnect, Body, Request
from starlette.requests import HTTPConnection
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from tools.analysis_tools.app import app as analysis_tools_app
from tools.correction_tool.app import app as correction_tool_app
from tools.so_labeler.app import app as so_labeler_app
import uvicorn
from faster_whisper import WhisperModel
import hashlib
# from datetime import datetime, timedelta

"""
=========================
この版での修正点（重要）
=========================
[1] llm.json を廃止し、config.json の llm.prompts をそのまま使う
    - items変換/正規化/旧形式互換などは全部削除
    - /api/llm/prompts は config の prompts を列挙するだけ

[2] models.json を廃止し、config.json の asr.models をそのまま使う
    - load_models_registry() は config から読む
    - model_id は config の asr.model_id のまま（default_model は作らない）

[3] 既存の ASR→jsonl、LLM→jsonl good以上抽出の流れは維持
    - LLM問い合わせは jsonl から min_quality 以上のみ送信（現状通り）
"""
# -------------------------
# App version (server software version)
# -------------------------
# ここを書き換えるだけでUI表示が変わる（config.json には置かない）
# -------------------------
# Config
# -------------------------
def get_app_dir() -> Path:
    # PyInstaller等で frozen のときは exe の場所
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    # 通常実行時はこの .py の場所
    return Path(__file__).resolve().parent

APP_DIR = get_app_dir()
CONFIG_PATH = APP_DIR / "config.json"
CONFIG_SAMPLE_PATH = APP_DIR / "config.json.sample"

_CONFIG_CACHE: Optional[dict] = None


def ensure_file_from_sample(path: Path) -> None:
    sample_path = path.with_name(f"{path.name}.sample")
    if path.exists():
        return
    if not sample_path.exists():
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sample_path, path)
    except Exception as e:
        raise RuntimeError(f"failed to copy {sample_path.name} -> {path.name}: {e}")

def load_config(force_reload: bool = False) -> dict:
    global _CONFIG_CACHE

    if _CONFIG_CACHE is not None and not force_reload:
        return _CONFIG_CACHE

    if not CONFIG_PATH.exists():
        # 初回起動: config.json が無ければ sample から生成（既存を上書きしない）
        if CONFIG_SAMPLE_PATH.exists():
            try:
                shutil.copyfile(CONFIG_SAMPLE_PATH, CONFIG_PATH)
            except Exception as e:
                raise RuntimeError(f"failed to copy config.json.sample -> config.json: {e}")
        else:
            raise FileNotFoundError(
                f"config.json not found: {CONFIG_PATH} (and sample not found: {CONFIG_SAMPLE_PATH})"
            )

    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    # 必須キー検証
    if "asr" not in cfg:
        raise ValueError("config.json missing 'asr' section")
    if "llm" not in cfg:
        raise ValueError("config.json missing 'llm' section")

    # llm.prompts 必須（空でもよいが、dictであること）
    llm = cfg.get("llm") or {}
    prompts = llm.get("prompts")
    if prompts is None:
        raise ValueError("config.json missing 'llm.prompts'")
    if not isinstance(prompts, dict):
        raise ValueError("config.json 'llm.prompts' must be an object/dict")

    # asr.models 必須（空はダメ：モデルが選べない）
    asr = cfg.get("asr") or {}
    models = asr.get("models")
    if models is None:
        raise ValueError("config.json missing 'asr.models'")
    if not isinstance(models, dict):
        raise ValueError("config.json 'asr.models' must be an object/dict")

    _CONFIG_CACHE = cfg
    return cfg

CFG = load_config()
AUTO_RECORDING = normalize_auto_recording(CFG.get("auto_recording"))


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
def resolve_relpath(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (APP_DIR / p)

OUTPUTS_DIR = resolve_relpath(CFG.get("outputs_dir", "data/sessions"))
WAV_DIR = resolve_relpath(CFG.get("wav_dir", "data/wav"))
MEMO_OUTPUTS_DIR = resolve_relpath(CFG.get("memo_outputs_dir", "data/memo/outputs"))
MEMO_TEMPLATES_PATH = resolve_relpath(CFG.get("memo_templates_path", "memo_templates.json"))
PATIENT_DATA_PATH = resolve_relpath(CFG.get("patient_data_path", "data/patient_data.jsonl"))
ensure_dir(OUTPUTS_DIR)
ensure_dir(WAV_DIR)
ensure_dir(MEMO_OUTPUTS_DIR)
ensure_file_from_sample(MEMO_TEMPLATES_PATH)
PATIENT_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

_SESSION_INDEX = None
_SESSION_INDEX_LOCK = threading.RLock()


def get_session_index() -> SessionIndex:
    global _SESSION_INDEX
    # Also keeps isolated/test data roots from sharing an index.
    with _SESSION_INDEX_LOCK:
        if (_SESSION_INDEX is None or _SESSION_INDEX.outputs_dir != OUTPUTS_DIR
                or _SESSION_INDEX.llm_dir != LLM_DIR):
            index = SessionIndex(OUTPUTS_DIR, LLM_DIR)
            index.reconcile()
            _SESSION_INDEX = index
        return _SESSION_INDEX


def index_session_event(path, obj):
    if obj.get("type") in {"session_start", "approved"}:
        get_session_index().record_event(Path(path), obj)

CORRECTION_RULES_PATH = resolve_relpath(CFG.get("correction_rules_path", "corrections.json"))
CORRECTIONS_DIR = resolve_relpath(CFG.get("corrections_dir", "data/corrections"))
ensure_dir(CORRECTIONS_DIR)
_CORRECTION_CACHE: Optional[dict] = None
_CORRECTION_CACHE_MTIME_NS: Optional[int] = None

def load_correction_rules(force_reload: bool = False) -> dict:
    global _CORRECTION_CACHE, _CORRECTION_CACHE_MTIME_NS

    ensure_file_from_sample(CORRECTION_RULES_PATH)

    current_mtime_ns: Optional[int] = None
    if CORRECTION_RULES_PATH.exists():
        try:
            current_mtime_ns = CORRECTION_RULES_PATH.stat().st_mtime_ns
        except OSError:
            current_mtime_ns = None

    if (
        _CORRECTION_CACHE is not None
        and not force_reload
        and _CORRECTION_CACHE_MTIME_NS == current_mtime_ns
    ):
        return _CORRECTION_CACHE

    if not CORRECTION_RULES_PATH.exists():
        # ルールが無いなら「何もしない」扱いにする
        _CORRECTION_CACHE = {"version": None}
        _CORRECTION_CACHE_MTIME_NS = None
        return _CORRECTION_CACHE

    with CORRECTION_RULES_PATH.open("r", encoding="utf-8") as f:
        rules = json.load(f)

    if not isinstance(rules, dict):
        raise ValueError("corrections.json must be an object")

    _CORRECTION_CACHE = rules
    _CORRECTION_CACHE_MTIME_NS = current_mtime_ns
    return rules


def _effective_correction_rules(rules: dict, model_name: Optional[str] = None) -> dict:
    effective = dict(rules or {})
    model_rules = effective.pop("model_rules", None) or {}
    scoped = model_rules.get(model_name or "", {}) if isinstance(model_rules, dict) else {}
    if not isinstance(scoped, dict):
        scoped = {}

    base_replacements = effective.get("replacements") or {}
    scoped_replacements = scoped.get("replacements") or {}
    effective["replacements"] = {
        **(base_replacements if isinstance(base_replacements, dict) else {}),
        **(scoped_replacements if isinstance(scoped_replacements, dict) else {}),
    }

    base_regex = effective.get("regex_replacements") or []
    scoped_regex = scoped.get("regex_replacements") or []
    effective["regex_replacements"] = [
        *(base_regex if isinstance(base_regex, list) else []),
        *(scoped_regex if isinstance(scoped_regex, list) else []),
    ]

    base_blacklist = effective.get("blacklist_words") or []
    scoped_blacklist = scoped.get("blacklist_words") or []
    effective["blacklist_words"] = [
        *(base_blacklist if isinstance(base_blacklist, list) else []),
        *(scoped_blacklist if isinstance(scoped_blacklist, list) else []),
    ]

    base_drop = effective.get("drop_regex") or []
    scoped_drop = scoped.get("drop_regex") or []
    effective["drop_regex"] = [
        *(base_drop if isinstance(base_drop, list) else []),
        *(scoped_drop if isinstance(scoped_drop, list) else []),
    ]

    if "min_chars_per_line" in scoped:
        effective["min_chars_per_line"] = scoped.get("min_chars_per_line")

    return effective


def detect_asr_model_from_jsonl(jsonl_path: Path) -> Optional[str]:
    counts: dict[str, int] = {}
    session_start_model: Optional[str] = None
    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("type") == "session_start":
                    meta = row.get("meta") or {}
                    asr_meta = meta.get("asr") or {}
                    model_name = str(asr_meta.get("model_name") or "").strip()
                    if model_name and not session_start_model:
                        session_start_model = model_name
                if row.get("type") != "asr":
                    continue
                asr_cfg = row.get("asr_cfg") or {}
                model_name = str(asr_cfg.get("model_name") or "").strip()
                if not model_name:
                    continue
                counts[model_name] = counts.get(model_name, 0) + 1
    except Exception:
        return None
    if not counts:
        return session_start_model
    return max(counts.items(), key=lambda item: item[1])[0]

def _sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()

def apply_corrections(text: str, rules: dict, model_name: Optional[str] = None) -> tuple[str, dict]:
    """
    行単位で補正:
      - replacements（単純置換）
      - regex_replacements（正規表現置換）
      - blacklist_words（単語除去）
      - drop_regex / min_chars_per_line（行の破棄）
    """
    if not text:
        return text, {"changed": False, "lines_in": 0, "lines_out": 0}

    rules = _effective_correction_rules(rules, model_name=model_name)

    repl = rules.get("replacements") or {}
    if not isinstance(repl, dict):
        repl = {}

    regex_repls = rules.get("regex_replacements") or []
    if not isinstance(regex_repls, list):
        regex_repls = []

    blacklist = rules.get("blacklist_words") or []
    if not isinstance(blacklist, list):
        blacklist = []

    drop_regex = rules.get("drop_regex") or []
    if not isinstance(drop_regex, list):
        drop_regex = []

    min_chars = rules.get("min_chars_per_line")
    try:
        min_chars = int(min_chars) if min_chars is not None else 0
    except Exception:
        min_chars = 0

    # 事前コンパイル
    compiled_drop = []
    for pat in drop_regex:
        try:
            compiled_drop.append(re.compile(pat))
        except Exception:
            pass

    compiled_regex_repls = []
    for it in regex_repls:
        if not isinstance(it, dict):
            continue
        pat = it.get("pattern")
        rep = it.get("repl", "")
        if not isinstance(pat, str):
            continue
        try:
            compiled_regex_repls.append((re.compile(pat), str(rep)))
        except Exception:
            pass

    lines = text.splitlines()
    out_lines: list[str] = []

    changed_count = 0
    dropped_count = 0

    for line in lines:
        s = line.strip()
        if not s:
            continue

        before = s

        # 単純置換
        for a, b in repl.items():
            if not isinstance(a, str) or not isinstance(b, str) or not a:
                continue
            s = s.replace(a, b)

        # 正規表現置換
        for cre, rep in compiled_regex_repls:
            s = cre.sub(rep, s)

        # blacklist除去（部分一致で消す簡易版）
        for w in blacklist:
            if isinstance(w, str) and w:
                s = s.replace(w, "")

        s = s.strip()
        if not s:
            dropped_count += 1
            continue

        if min_chars > 0 and len(s) < min_chars:
            dropped_count += 1
            continue

        drop_hit = False
        for cre in compiled_drop:
            if cre.match(s):
                drop_hit = True
                break
        if drop_hit:
            dropped_count += 1
            continue

        if s != before:
            changed_count += 1

        out_lines.append(s)

    out_text = "\n".join(out_lines).strip() + ("\n" if out_lines else "")
    stats = {
        "changed": (out_text != (text.strip() + ("\n" if text.strip() else ""))),
        "lines_in": len(lines),
        "lines_out": len(out_lines),
        "changed_lines": changed_count,
        "dropped_lines": dropped_count,
        "rules_version": rules.get("version"),
    }
    return out_text, stats

def append_jsonl_line(jsonl_path: Path, obj: dict):
    if "recorded_by" not in obj and current_recorder.get() is not None:
        obj = {**obj, "recorded_by": current_recorder.get()}
    s = json.dumps(obj, ensure_ascii=False)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(s + "\n")
    index_session_event(jsonl_path, obj)


# -------------------------
# Logging / time
# -------------------------
def log(msg: str):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

def now_stamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# -------------------------
# Session manager (single global session)
# -------------------------
CURRENT = {
    "patient_id": None,
    "chart_branch": None,
    "source_chart_id": None,
    "session_stamp": None,
    "text_path": None,
    "jsonl_path": None,
    "full_text": "",

    "asr": {
        "model_name": None,
        "model_path": None,
        "language": "ja",
        "temperature": 0.0,
        "prompt": "",
    },

    "dict": {
        "version": None,
        "rules_path": None,
        "applied_count": 0,
    },
    "edits": {
        "enabled": True,
        "count": 0,
    }
}

def _normalize_jsonl_text(v: str) -> str:
    """
    JSONL安全化：改行・タブ等をスペースに潰し、連続空白を整理。
    1行=1JSON を壊さないための責務を append_jsonl に閉じ込める。
    """
    if not isinstance(v, str):
        return v
    v = v.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    v = re.sub(r"\s{2,}", " ", v)
    return v.strip()


def append_jsonl(obj: dict, jsonl_path: str):
    # text / transcript / summary など「改行が入りうるフィールド」を安全化
    for k in ("text", "transcript", "summary"):
        if k in obj and isinstance(obj[k], str):
            obj[k] = _normalize_jsonl_text(obj[k])

    append_jsonl_line(Path(jsonl_path), obj)


def append_text_line(text_path: str, s: str):
    with open(text_path, "a", encoding="utf-8") as f:
        f.write(s + "\n")

def ensure_unknown_session():
    pid = (CURRENT.get("patient_id") or "").strip()
    has_paths = bool(CURRENT.get("text_path")) and bool(CURRENT.get("jsonl_path"))
    if not pid:
        new_session("unknown")
    elif not has_paths:
        # Patient is known but session files are not assigned yet.
        # Start a fresh session to avoid None-path writes.
        new_session(pid, CURRENT.get("chart_branch"), CURRENT.get("source_chart_id"))

def new_session(patient_id: str, chart_branch: int | None = None, source_chart_id: str | None = None):
    stamp = now_stamp()
    prefix = patient_id if chart_branch is None else f"{patient_id}_b{chart_branch}"
    stem = f"{prefix}_{stamp}"
    # Exclusive creation prevents rapid same-second switches from merging sessions.
    while True:
        txt = OUTPUTS_DIR / f"{stem}.txt"
        js = OUTPUTS_DIR / f"{stem}.jsonl"
        if js.exists():
            stem = f"{prefix}_{stamp}_c{uuid.uuid4().hex}"
            continue
        try:
            with txt.open("x", encoding="utf-8"):
                pass
            break
        except FileExistsError:
            stem = f"{prefix}_{stamp}_c{uuid.uuid4().hex}"
    CURRENT["patient_id"] = patient_id
    CURRENT["chart_branch"] = chart_branch
    CURRENT["source_chart_id"] = source_chart_id
    CURRENT["session_stamp"] = stamp
    CURRENT["text_path"] = str(txt)
    CURRENT["jsonl_path"] = str(js)
    CURRENT["full_text"] = ""

    # ★ Create the empty txt file so the frontend list_sessions can find it immediately
    txt.touch(exist_ok=True)

    session_meta = {
        "asr": dict(CURRENT.get("asr", {})),
        "dict": dict(CURRENT.get("dict", {})),
        "edits": dict(CURRENT.get("edits", {})),
    }

    append_jsonl(
        {
            "type": "session_start",
            "ts": now_iso(),
            "patient_id": patient_id,
            "chart_branch": chart_branch,
            "source_chart_id": source_chart_id,
            "session_id": stem,
            "stamp": stamp,
            "meta": session_meta,
        },
        CURRENT["jsonl_path"]
    )


ASR_TARGET_ID_RE = re.compile(r"^[0-9A-Za-z_-]{1,160}$")


def normalize_asr_target(target: dict) -> dict:
    """Validate the logical destination carried by an ASR job."""
    target_type = str((target or {}).get("type") or "").strip().lower()
    target_id = str((target or {}).get("id") or "").strip()
    if target_type not in {"session", "memo"}:
        raise ValueError(f"unknown ASR target type: {target_type}")
    if not ASR_TARGET_ID_RE.fullmatch(target_id):
        raise ValueError("invalid ASR target id")
    return {"type": target_type, "id": target_id}


def current_session_target() -> dict:
    ensure_unknown_session()
    text_path = Path(str(CURRENT["text_path"]))
    return {"type": "session", "id": text_path.stem}


def _memo_paths(memo_id: str) -> dict[str, Path]:
    normalized = normalize_asr_target({"type": "memo", "id": memo_id})
    stem = normalized["id"]
    return {
        "draft_path": MEMO_OUTPUTS_DIR / f"{stem}.draft.txt",
        "meta_path": MEMO_OUTPUTS_DIR / f"{stem}.meta.json",
    }


def load_memo_meta(memo_id: str) -> dict:
    paths = _memo_paths(memo_id)
    if not paths["meta_path"].is_file():
        raise FileNotFoundError(f"memo not found: {memo_id}")
    with paths["meta_path"].open("r", encoding="utf-8") as f:
        value = json.load(f)
    return value if isinstance(value, dict) else {}


def resolve_asr_target(target: dict, *, require_existing: bool = True) -> dict:
    """Resolve a logical target to server-owned paths; clients never provide paths."""
    normalized = normalize_asr_target(target)
    target_type = normalized["type"]
    target_id = normalized["id"]

    if target_type == "session":
        text_path = OUTPUTS_DIR / f"{target_id}.txt"
        jsonl_path = OUTPUTS_DIR / f"{target_id}.jsonl"
        if require_existing and (not text_path.is_file() or not jsonl_path.is_file()):
            raise FileNotFoundError(f"session not found: {target_id}")
        parsed = parse_session_name(text_path.name)
        patient_id = parsed["patient_id"] if parsed else "unknown"
        return {
            **normalized,
            "patient_id": patient_id,
            "chart_branch": parsed["chart_branch"] if parsed else None,
            "text_path": text_path,
            "jsonl_path": jsonl_path,
            "wav_dir": WAV_DIR,
        }

    paths = _memo_paths(target_id)
    if require_existing and not paths["meta_path"].is_file():
        raise FileNotFoundError(f"memo not found: {target_id}")
    meta = load_memo_meta(target_id) if paths["meta_path"].is_file() else {}
    return {
        **normalized,
        "patient_id": str(meta.get("patient_id") or ""),
        "draft_path": paths["draft_path"],
    }

def _today_yyyymmdd() -> str:
    return datetime.datetime.now().strftime("%Y%m%d")

def find_latest_session_txt_for_patient_today(patient_id: str, chart_branch: int | None = None) -> str | None:
    """
    outputs_dir から「同一患者・同一日」の最新セッション(txt)を探す。
    例: 123456_20260303_101010.txt のような命名を前提。
    """
    return get_session_index().latest_today(patient_id, chart_branch, _today_yyyymmdd())

def append_resume_marker(*, txt_path: str, jsonl_path: str, patient_id: str, stamp: str):
    ts = datetime.datetime.now()
    line = f"==== {ts.strftime('%Y/%m/%d %H:%M:%S')} 再開 ===="
    append_text_line(txt_path, line)
    append_jsonl({
        "type": "resume",
        "ts": now_iso(),
        "patient_id": patient_id,
        "stamp": stamp,
        "text": line,   # JSONLは1行化されるので安全 :contentReference[oaicite:7]{index=7}
    }, jsonl_path)

def append_asr_config_event(reason: str):
    try:
        if CURRENT.get("jsonl_path"):
            append_jsonl({
                "type": "asr_config",
                "ts": now_iso(),
                "patient_id": CURRENT.get("patient_id"),
                "stamp": CURRENT.get("session_stamp"),
                "reason": reason,
                "asr": dict(CURRENT.get("asr", {})),
            }, CURRENT["jsonl_path"])
    except Exception as e:
        log(f"[ASR] append_asr_config_event failed: {e}")

# -------------------------
# LLM (OpenAI-compatible API) - config.json の llm から読む
# -------------------------
LLM_CFG = CFG.get("llm", {}) or {}

LLM_SERVER = str(LLM_CFG.get("server") or "").strip()
LLM_PORT = int(LLM_CFG.get("port") or 11434)
LLM_USE_HTTPS = bool(LLM_CFG.get("use_https", False))
if LLM_SERVER:
    LLM_BASE_URL = build_openai_base_url(LLM_SERVER, LLM_PORT, use_https=LLM_USE_HTTPS)
else:
    # 旧設定からの移行期間だけ base_url / host も読み取る。
    LLM_BASE_URL = str(LLM_CFG.get("base_url") or LLM_CFG.get("host") or "http://127.0.0.1:11434/v1").strip()
LLM_API_KEY = str(LLM_CFG.get("api_key") or "").strip()
LLM_API_KEY_ENV = str(LLM_CFG.get("api_key_env") or "").strip()
if not LLM_API_KEY and LLM_API_KEY_ENV:
    LLM_API_KEY = os.environ.get(LLM_API_KEY_ENV, "").strip()
LLM_MODEL_DEFAULT = (LLM_CFG.get("model_default") or "local-model").strip()
LLM_TIMEOUT = float(LLM_CFG.get("timeout") or 120.0)
LLM_TEMPERATURE = float(LLM_CFG.get("temperature") or 0.0)
LLM_TOP_P = float(LLM_CFG.get("top_p") or 0.9)
_LLM_REASONING_ENABLED_RAW = LLM_CFG.get("reasoning_enabled")
LLM_REASONING_ENABLED: Optional[bool] = (
    _LLM_REASONING_ENABLED_RAW if isinstance(_LLM_REASONING_ENABLED_RAW, bool) else None
)

# 難聴字幕の翻訳は、通常の要約LLMとは独立したモデル・接続先を利用できる。
# 未指定の接続項目だけ llm 設定を継承するため、モデル名だけを分ける運用も可能。
HEARING_TRANSLATION_CFG = CFG.get("hearing_translation", {}) or {}
HEARING_TRANSLATION_ENABLED = bool(HEARING_TRANSLATION_CFG.get("enabled", True))
HEARING_TRANSLATION_MODEL = str(
    HEARING_TRANSLATION_CFG.get("model") or LLM_MODEL_DEFAULT
).strip()
_HEARING_TRANSLATION_SERVER = str(HEARING_TRANSLATION_CFG.get("server") or "").strip()
if _HEARING_TRANSLATION_SERVER:
    HEARING_TRANSLATION_BASE_URL = build_openai_base_url(
        _HEARING_TRANSLATION_SERVER,
        int(HEARING_TRANSLATION_CFG.get("port") or 11434),
        use_https=bool(HEARING_TRANSLATION_CFG.get("use_https", False)),
    )
else:
    HEARING_TRANSLATION_BASE_URL = str(
        HEARING_TRANSLATION_CFG.get("base_url") or LLM_BASE_URL
    ).strip()
HEARING_TRANSLATION_API_KEY = str(HEARING_TRANSLATION_CFG.get("api_key") or "").strip()
_HEARING_TRANSLATION_API_KEY_ENV = str(
    HEARING_TRANSLATION_CFG.get("api_key_env") or ""
).strip()
if not HEARING_TRANSLATION_API_KEY and _HEARING_TRANSLATION_API_KEY_ENV:
    HEARING_TRANSLATION_API_KEY = os.environ.get(_HEARING_TRANSLATION_API_KEY_ENV, "").strip()
if not HEARING_TRANSLATION_API_KEY and not (
    "api_key" in HEARING_TRANSLATION_CFG or "api_key_env" in HEARING_TRANSLATION_CFG
):
    HEARING_TRANSLATION_API_KEY = LLM_API_KEY
HEARING_TRANSLATION_TIMEOUT = float(
    HEARING_TRANSLATION_CFG.get("timeout") or LLM_TIMEOUT
)
_HEARING_TRANSLATION_REASONING_RAW = HEARING_TRANSLATION_CFG.get("reasoning_enabled")
HEARING_TRANSLATION_REASONING_ENABLED: Optional[bool] = (
    _HEARING_TRANSLATION_REASONING_RAW
    if isinstance(_HEARING_TRANSLATION_REASONING_RAW, bool)
    else None
)

# Whisper ASR uses asyncio's default worker pool. Translation gets its own
# single worker so a slow LLM request cannot occupy the ASR execution lane.
_HEARING_TRANSLATION_EXECUTOR = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="hearing-translation",
)


def _normalize_hearing_translation_languages(raw: Any) -> List[Dict[str, str]]:
    default_languages = [
        {"id": "en", "label": "英語", "name": "English"},
        {"id": "zh", "label": "中国語", "name": "Simplified Chinese"},
        {"id": "ko", "label": "韓国語", "name": "Korean"},
    ]
    if raw is None:
        return default_languages
    if not isinstance(raw, list):
        return default_languages

    languages: List[Dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        language_id = str(item.get("id") or "").strip()
        label = str(item.get("label") or "").strip()
        name = str(item.get("name") or "").strip()
        if not language_id or not label or not name or language_id in seen:
            continue
        if len(language_id) > 24 or len(name) > 80:
            continue
        seen.add(language_id)
        languages.append({"id": language_id, "label": label, "name": name})
    return languages or default_languages


HEARING_TRANSLATION_LANGUAGES = _normalize_hearing_translation_languages(
    HEARING_TRANSLATION_CFG.get("languages")
)
HEARING_TRANSLATION_DEFAULT_LANGUAGE = str(
    HEARING_TRANSLATION_CFG.get("default_language")
    or HEARING_TRANSLATION_LANGUAGES[0]["id"]
).strip()
if HEARING_TRANSLATION_DEFAULT_LANGUAGE not in {
    item["id"] for item in HEARING_TRANSLATION_LANGUAGES
}:
    HEARING_TRANSLATION_DEFAULT_LANGUAGE = HEARING_TRANSLATION_LANGUAGES[0]["id"]

LLM_PROMPTS: Dict[str, Dict[str, Any]] = LLM_CFG.get("prompts", {})  # ★ dictのまま
LLM_DEFAULT_PROMPT_ID = (LLM_CFG.get("default_prompt_id") or "soap_v1").strip()
_CONFIG_SAMPLE: dict = {}
if CONFIG_SAMPLE_PATH.exists():
    with CONFIG_SAMPLE_PATH.open("r", encoding="utf-8") as f:
        _CONFIG_SAMPLE = json.load(f)
MEMO_LLM_PROMPTS, MEMO_LLM_DEFAULT_PROMPT_ID = normalize_memo_ai_settings(CFG, _CONFIG_SAMPLE)

LLM_DIR = resolve_relpath(CFG.get("llm_outputs_dir", "data/llm"))
ensure_dir(LLM_DIR)

def _safe_name(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("/", "_").replace("\\", "_").replace(":", "_")
    s = re.sub(r"[^0-9A-Za-z._-]+", "_", s)
    return s[:120] if len(s) > 120 else s

def _session_from_jsonl_name(path: Path) -> dict[str, Any]:
    info = parse_session_name(path.name)
    if not info:
        return {"patient_id": CURRENT.get("patient_id") or "unknown", "stamp": CURRENT.get("session_stamp") or ""}
    return info

def generate_llm_text(*, model: str, prompt: str, timeout_sec: float,
                      temperature: float, top_p: float) -> str:
    text, payload = openai_chat_text(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        model=model,
        prompt=prompt,
        timeout_sec=timeout_sec,
        temperature=temperature,
        top_p=top_p,
        reasoning_enabled=LLM_REASONING_ENABLED,
    )
    log(f"[LLM] id={payload.get('id', '')} model={payload.get('model', model)} response_len={len(text)}")
    return text

def list_prompt_items_from_cfg() -> Dict[str, Any]:
    """
    ★ items変換なし。configの prompts(dict) をそのまま列挙する。
    """
    items = []
    for pid, v in (LLM_PROMPTS or {}).items():
        if not isinstance(pid, str) or not pid.strip():
            continue
        label = pid
        if isinstance(v, dict):
            label = (v.get("label") or pid)
        items.append({"id": pid, "label": label})
    items.sort(key=lambda x: x["id"])

    default_id = LLM_DEFAULT_PROMPT_ID
    if default_id not in (LLM_PROMPTS or {}):
        # defaultが存在しないときは先頭or soap_v1
        default_id = items[0]["id"] if items else "soap_v1"

    return {"default": default_id, "items": items}

def build_prompt_from_cfg(prompt_id: str, asr_text: str) -> str:
    """
    ★ configの llm.prompts からテンプレを取得し、{asr_text} を埋める。
    """
    tpl = None
    if isinstance(LLM_PROMPTS, dict):
        v = LLM_PROMPTS.get(prompt_id)
        if isinstance(v, dict):
            tpl = v.get("template")

    if not tpl:
        tpl = '''以下は医者と患者の診察室での会話で主に医者の発言部分ですが、音声認識で一部同音異義語の書き違いがあります。
これを考慮して、SOAP形式にまとめてください。勝手に内容を追加せず喋った内容に沿って記述し、わからないことは記載しないでください。

=== 会話テキスト ===
{asr_text}
'''
    return str(tpl).replace("{asr_text}", asr_text)

def collect_asr_text_from_jsonl(jsonl_path: Path, *, min_quality: str = "good", max_lines: Optional[int] = None) -> str:
    order = {"bad": 0, "maybe": 1, "good": 2}
    def ok(q: str) -> bool:
        return order.get(q, 1) >= order.get(min_quality, 1)

    lines: List[str] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("type") != "asr":
                continue

            meta = rec.get("meta") or {}
            q = str(meta.get("quality", "unknown"))
            if not ok(q):
                continue

            t = (rec.get("text") or "").strip()
            if not t:
                continue

            lines.append(t)
            if max_lines and len(lines) >= max_lines:
                break
    return "\n".join(lines)

def save_llm_summary(*, jsonl_path: Path, model: str, prompt_id: str, summary: str) -> str:
    fname = f"{jsonl_path.stem}__{_safe_name(model)}__{_safe_name(prompt_id)}__{now_stamp()}.txt"
    out_path = LLM_DIR / fname
    out_path.write_text(summary or "", encoding="utf-8")
    get_session_index().record_llm(out_path)
    return fname

# ==========================================
# Auto LLM (sequential queue)
# ==========================================

AUTO_LLM_ENABLED = bool(CFG.get("auto_llm", False))
AUTO_LLM_EVERY_STOP = bool(CFG.get("auto_llm_every_stop", False))
AUTO_LLM_PROMPTS = CFG.get("auto_llm_prompts") or []
if not isinstance(AUTO_LLM_PROMPTS, list):
    AUTO_LLM_PROMPTS = []

_auto_llm_q = None
# 同じ記録（毎回送信時は同じASR版）の多重enqueueを防ぐ。
_auto_llm_enqueued: set[str] = set()

def _normalize_auto_llm_item(it: dict) -> dict | None:
    if not isinstance(it, dict):
        return None
    model_id = it.get("model_id")
    prompt_id = it.get("prompt_id")
    asr_correct = bool(it.get("asr_correct", False))
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    if not isinstance(prompt_id, str) or not prompt_id.strip():
        return None
    return {"model_id": model_id.strip(), "prompt_id": prompt_id.strip(), "asr_correct": asr_correct}

def _auto_llm_asr_revision(jsonl_path: Path) -> str | None:
    """ASRレコードだけを識別する。完了・承認・再開マーカーでは再送しない。"""
    digest = hashlib.sha256()
    has_asr = False
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("type") != "asr":
                continue
            if not str(rec.get("text") or "").strip():
                continue
            digest.update(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8"))
            digest.update(b"\n")
            has_asr = True
    return digest.hexdigest() if has_asr else None


def _has_auto_llm_done(jsonl_path: Path, *, model_id: str, prompt_id: str, asr_correct: bool,
                       asr_revision: str | None = None) -> bool:
    """
    重複送信防止：毎回送信時は同じASR版の完了だけを対象にする。
    """
    try:
        if not jsonl_path.exists():
            return False
        with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("type") != "auto_llm_done":
                    continue
                meta = rec.get("meta") or {}
                if (meta.get("model_id") == model_id and
                    meta.get("prompt_id") == prompt_id and
                    bool(meta.get("asr_correct")) == bool(asr_correct) and
                    (asr_revision is None or meta.get("asr_revision") == asr_revision)):
                    return True
        return False
    except Exception:
        return False

def _has_llm_history_for_prompt(jsonl_path: Path, *, prompt_id: str) -> bool:
    """
    同一セッション（patient_id + stamp）で、同一 prompt_id のLLM出力ファイルが既に存在すれば True。
    ※model は問わない（*扱い）＝「同一プロンプトが過去に走っていればスキップ」
    """
    try:
        info = _session_from_jsonl_name(jsonl_path)
        pid = info.get("patient_id", "")
        stamp = info.get("stamp", "")
        if not pid or not stamp:
            return False

        # save_llm_summary の命名に合わせる（modelはワイルドカード）
        # {pid}_{stamp}__*__{prompt_id}__*.txt
        return any(len(parts := name.split("__")) >= 4 and parts[2] == _safe_name(prompt_id)
                   for name in get_session_index().llm_history(
                       session=jsonl_path.with_suffix(".txt").name, limit=None))
    except Exception:
        return False
    
def enqueue_auto_llm_for_jsonl(jsonl_path: Path, *, reason: str = "switch") -> int:
    """
    セッション終了（患者切替など）タイミングで、当該セッションのjsonlを自動でLLMに投げる。
    """
    global _auto_llm_q, _auto_llm_enqueued

    if not AUTO_LLM_ENABLED:
        return 0
    if _auto_llm_q is None:
        # startup前に呼ばれても落ちないように
        _auto_llm_q = asyncio.Queue()

    if not isinstance(jsonl_path, Path):
        jsonl_path = Path(str(jsonl_path))

    # ★追加：存在しないなら何もしない
    if not jsonl_path.exists():
        return 0
    asr_revision = _auto_llm_asr_revision(jsonl_path) if AUTO_LLM_EVERY_STOP else None
    if AUTO_LLM_EVERY_STOP and asr_revision is None:
        return 0
    # 停止API・患者切替・WS切断が重なっても、同じASR版は一度だけ送信する。
    key = str(jsonl_path.resolve())
    if asr_revision is not None:
        key += ":" + asr_revision
    if key in _auto_llm_enqueued:
        return 0
    _auto_llm_enqueued.add(key)

    # promptsを正規化して順番にqueueへ
    queued = 0
    for raw in AUTO_LLM_PROMPTS:
        it = _normalize_auto_llm_item(raw)
        if not it:
            continue

        # ★追加：同一promptの過去LLM履歴があればスキップ（患者移動/マイクOnOff連打対策）
        if not AUTO_LLM_EVERY_STOP and _has_llm_history_for_prompt(jsonl_path, prompt_id=it["prompt_id"]):
            continue
        # 既存：JSONLに auto_llm_done があるならスキップ（再起動後対策）
        if _has_auto_llm_done(jsonl_path, **it, asr_revision=asr_revision):
            continue

        _auto_llm_q.put_nowait({
            "jsonl_path": str(jsonl_path),
            "reason": reason,
            "asr_revision": asr_revision,
            **it,  # model_id, prompt_id, asr_correct
        })
        queued += 1

    return queued

async def _auto_llm_worker():
    """
    1ワーカーで逐次処理（LLM APIの同時実行を防止）
    """
    global _auto_llm_q
    if _auto_llm_q is None:
        _auto_llm_q = asyncio.Queue()

    log(f"[AUTO_LLM] worker started enabled={AUTO_LLM_ENABLED} items={len(AUTO_LLM_PROMPTS)}")

    while True:
        job = await _auto_llm_q.get()
        try:
            await _run_auto_llm_job(job)
        except Exception as e:
            log(f"[AUTO_LLM] job failed: {e}")
        finally:
            _auto_llm_q.task_done()

async def _run_auto_llm_job(job: dict):
    jsonl_path = Path(job["jsonl_path"])
    model_id = str(job["model_id"])
    prompt_id = str(job["prompt_id"])
    asr_correct = bool(job.get("asr_correct", False))
    txt_path = jsonl_path.with_suffix(".txt")

    if not jsonl_path.exists():
        return

    # JSONLからASRテキストを復元（qualityフィルタも効くやつ）
    # 既存関数：collect_asr_text_from_jsonl :contentReference[oaicite:2]{index=2}
    if asr_correct and txt_path.exists():
        asr_text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        if asr_text:
            log(f"[AUTO_LLM] using txt transcript for correction: {txt_path.name}")
    else:
        asr_text = collect_asr_text_from_jsonl(jsonl_path, min_quality="good")
        asr_text = (asr_text or "").strip()
        if not asr_text and txt_path.exists():
            asr_text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
            if asr_text:
                log(f"[AUTO_LLM] fallback to txt transcript: {txt_path.name}")
    if not asr_text:
        log(f"[AUTO_LLM] skip empty transcript jsonl={jsonl_path.name}")
        return

    # ASR補正（必要なら）
    # 既存：load_correction_rules / apply_corrections :contentReference[oaicite:3]{index=3} :contentReference[oaicite:4]{index=4}
    if asr_correct:
        try:
            rules = load_correction_rules()
            session_model = detect_asr_model_from_jsonl(jsonl_path)
            asr_text, _stats = apply_corrections(asr_text, rules, model_name=session_model)
        except Exception as e:
            log(f"[AUTO_LLM] asr_correct failed: {e}")
        else:
            # JSONLのASR原文を維持し、表示用TXTに送信する補正済み文章を保存する。
            # 録音再開時の追記が最終行につながらないよう、末尾に改行を付ける。
            txt_path.write_text(asr_text.rstrip("\n") + "\n", encoding="utf-8")

    # prompt生成（既存：build_prompt_from_cfg）:contentReference[oaicite:5]{index=5}
    prompt = build_prompt_from_cfg(prompt_id, asr_text)

    # 同期HTTP処理なので event loop を塞がないよう to_thread に逃がす
    def _call():
        return generate_llm_text(
            model=model_id,
            prompt=prompt,
            timeout_sec=LLM_TIMEOUT,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
        )

    t0 = time.time()
    log(f"[AUTO_LLM] start jsonl={jsonl_path.name} model={model_id} prompt={prompt_id} asr_correct={asr_correct}")

    response_text = await asyncio.to_thread(_call)
    summary = strip_thinking_from_response(response_text)
    summary = summary.strip()

    dt = time.time() - t0
    if not summary:
        log(f"[AUTO_LLM] empty response jsonl={jsonl_path.name} model={model_id} prompt={prompt_id} dt={dt:.2f}s")
        return

    # 出力保存（既存：save_llm_summary）:contentReference[oaicite:7]{index=7}
    out_name = save_llm_summary(jsonl_path=jsonl_path, model=model_id, prompt_id=prompt_id, summary=summary)

    # JSONLに「完了」マーカーを追記して、再起動後の重複送信を抑止
    append_jsonl({
        "type": "auto_llm_done",
        "ts": now_iso(),
        "patient_id": _session_from_jsonl_name(jsonl_path).get("patient_id", CURRENT.get("patient_id")),
        "meta": {
            "model_id": model_id,
            "prompt_id": prompt_id,
            "asr_correct": asr_correct,
            "dt_sec": round(dt, 2),
            "llm_output": out_name,
            "asr_revision": job.get("asr_revision"),
        }
    }, jsonl_path)

    log(f"[AUTO_LLM] done jsonl={jsonl_path.name} -> {out_name} dt={dt:.2f}s")

# -------------------------
# ASR config (defaults from config.json)
# -------------------------
ASR_CFG = CFG.get("asr", {}) or {}
ASR_ENABLED = bool(ASR_CFG.get("enabled", True))
ASR_PROVIDER_NAME = str(ASR_CFG.get("provider", "whisper")).strip().lower() or "whisper"
if ASR_PROVIDER_NAME == "qwen":
    ASR_PROVIDER_NAME = "qwen3-asr"
if ASR_PROVIDER_NAME == "vibevoice":
    ASR_PROVIDER_NAME = "vibevoice-asr"
if ASR_PROVIDER_NAME not in {"whisper", "qwen3-asr", "vibevoice-asr"}:
    raise ValueError(f"unsupported asr.provider: {ASR_PROVIDER_NAME}")

ASR_LANG = ASR_CFG.get("language", "ja")
ASR_DEVICE = ASR_CFG.get("device", "cpu")
ASR_COMPUTE = ASR_CFG.get("compute_type", "int8")
ASR_BEAM = int(ASR_CFG.get("beam_size", 10))
ASR_TEMP = float(ASR_CFG.get("temperature", 0.0))
ASR_COPT = bool(ASR_CFG.get("condition_on_previous_text", False))
ASR_PROMPT_DEFAULT = ASR_CFG.get(
    "initial_prompt",
    "日本の医療現場の会話。聞こえたとおりに書き起こす。推測で補完しない。"
)

# ★ model_id と models は config.json のみ
ASR_MODEL_ID = (ASR_CFG.get("model_id") or "").strip()

def load_models_registry() -> dict[str, str]:
    """
    ★ config.json の asr.models をそのまま読む（models.json廃止）
    """
    cfg = load_config(force_reload=False)
    asr = cfg.get("asr", {}) or {}
    d = asr.get("models", {})
    out: dict[str, str] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out

MODELS_REGISTRY = load_models_registry()

def resolve_model_path(model_id: str) -> str:
    """
    model_id から model_path を引く。なければ model_id 自体を返す（許容）。
    """
    if model_id and model_id in MODELS_REGISTRY:
        return MODELS_REGISTRY[model_id]
    return model_id or ""

# 起動時のデフォルトモデル
ASR_MODEL = resolve_model_path(ASR_MODEL_ID) or (ASR_CFG.get("model_path") or "small")

# ★ 起動時に CURRENT.asr を defaults で初期化
CURRENT["asr"]["model_name"] = ASR_MODEL_ID if ASR_MODEL_ID else None
CURRENT["asr"]["model_path"] = ASR_MODEL
CURRENT["asr"]["language"] = ASR_LANG
CURRENT["asr"]["temperature"] = ASR_TEMP
CURRENT["asr"]["prompt"] = ASR_PROMPT_DEFAULT
CURRENT["asr"]["provider"] = ASR_PROVIDER_NAME
if ASR_PROVIDER_NAME != "whisper":
    CURRENT["asr"]["model_name"] = None
    CURRENT["asr"]["model_path"] = None
    CURRENT["asr"]["model_id"] = None

def get_asr_runtime_config() -> dict:
    a = CURRENT.get("asr") or {}
    model_path = a.get("model_path") or ASR_MODEL
    model_name = a.get("model_name") or ASR_MODEL_ID
    lang = a.get("language") or ASR_LANG
    temp = float(a.get("temperature") if a.get("temperature") is not None else ASR_TEMP)
    prompt = a.get("prompt") if a.get("prompt") is not None else ASR_PROMPT_DEFAULT

    remote_cfg = ASR_CFG.get("qwen") or {}
    if ASR_PROVIDER_NAME == "vibevoice-asr":
        remote_cfg = ASR_CFG.get("vibevoice") or {}
    hotwords = remote_cfg.get("hotwords") or []
    if isinstance(hotwords, str):
        hotwords = [word.strip() for word in hotwords.splitlines() if word.strip()]
    elif not isinstance(hotwords, list):
        hotwords = []
    return {
        "provider": ASR_PROVIDER_NAME,
        "model_name": model_name,
        "model_path": model_path if ASR_PROVIDER_NAME == "whisper" else None,
        "language": (remote_cfg.get("language") or "Japanese") if ASR_PROVIDER_NAME != "whisper" else lang,
        "context": (remote_cfg.get("context") if remote_cfg.get("context") is not None else prompt),
        "hotwords": [str(word).strip() for word in hotwords if str(word).strip()],
        "include_segments": bool(remote_cfg.get("include_segments", ASR_PROVIDER_NAME == "vibevoice-asr")),
        "temperature": temp,
        "prompt": prompt,
        "beam_size": ASR_BEAM,
        "condition_on_previous_text": ASR_COPT,
        "device": ASR_DEVICE,
        "compute_type": ASR_COMPUTE,
    }

# -------------------------
# DSP / metrics
# -------------------------
SR = int(CFG.get("sr", 48000))
FRAME_MS = int(CFG.get("frame_ms", 50))
FRAME = int(SR * FRAME_MS / 1000)

VAD_CFG = CFG.get("vad", {}) or {}
VAD_MODE = str(VAD_CFG.get("mode", "manual")).strip().lower() or "manual"
if VAD_MODE not in {"manual", "auto"}:
    VAD_MODE = "manual"
MANUAL_THRESHOLD_DB = float(VAD_CFG.get("manual_threshold_db", CFG.get("threshold_db", -42.0)))
START_VOICE_FRAMES = int(VAD_CFG.get("start_voice_frames", CFG.get("start_voice_frames", 3)))
END_SILENCE_FRAMES = int(VAD_CFG.get("end_silence_frames", CFG.get("end_silence_frames", 12)))
PRE_ROLL_MS = int(VAD_CFG.get("pre_roll_ms", CFG.get("pre_roll_ms", 300)))
PRE_ROLL_FRAMES = max(1, int(PRE_ROLL_MS / FRAME_MS))
MIN_SEC = float(VAD_CFG.get("min_sec", CFG.get("min_sec", 0.4)))
MAX_SEC = float(VAD_CFG.get("max_sec", CFG.get("max_sec", 20.0)))
VAD_CALIBRATION_SEC = max(0.0, float(VAD_CFG.get("calibration_sec", 1.5)))
VAD_MARGIN_DB = float(VAD_CFG.get("margin_db", 10.0))
VAD_MIN_THRESHOLD_DB = float(VAD_CFG.get("min_threshold_db", -55.0))
VAD_MAX_THRESHOLD_DB = float(VAD_CFG.get("max_threshold_db", -20.0))
VAD_NOISE_WINDOW_SEC = max(VAD_CALIBRATION_SEC, float(VAD_CFG.get("noise_window_sec", 6.0)))
VAD_UPDATE_MARGIN_DB = max(0.0, float(VAD_CFG.get("update_margin_db", 3.0)))
VAD_QUIET_PERCENTILE = float(VAD_CFG.get("quiet_percentile", 20.0))
VAD_QUIET_PERCENTILE = min(50.0, max(1.0, VAD_QUIET_PERCENTILE))
VAD_CALIBRATION_FRAMES = max(1, int(VAD_CALIBRATION_SEC * 1000 / FRAME_MS)) if VAD_CALIBRATION_SEC > 0 else 0
VAD_NOISE_WINDOW_FRAMES = max(VAD_CALIBRATION_FRAMES, int(VAD_NOISE_WINDOW_SEC * 1000 / FRAME_MS))

def clamp_float(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def calc_auto_threshold_db(noise_floor_db: float | None) -> float:
    if noise_floor_db is None:
        return clamp_float(MANUAL_THRESHOLD_DB, VAD_MIN_THRESHOLD_DB, VAD_MAX_THRESHOLD_DB)
    return clamp_float(noise_floor_db + VAD_MARGIN_DB, VAD_MIN_THRESHOLD_DB, VAD_MAX_THRESHOLD_DB)

def rms_dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return 20.0 * np.log10(rms + 1e-12)

def peak_dbfs(x: np.ndarray) -> float:
    p = float(np.max(np.abs(x)) + 1e-12)
    return 20.0 * np.log10(p + 1e-12)

def clip_ratio(x: np.ndarray, thr: float = 0.98) -> float:
    return float(np.mean(np.abs(x) >= thr))

def silence_ratio(x: np.ndarray, thr: float = 0.005) -> float:
    return float(np.mean(np.abs(x) < thr))

def zcr(x: np.ndarray) -> float:
    s = np.sign(x)
    return float(np.mean(s[1:] != s[:-1]))

def safe_avg(vals) -> float | None:
    v = [x for x in vals if isinstance(x, (int, float)) and np.isfinite(x)]
    if not v:
        return None
    return float(sum(v) / len(v))

def round_or_none(x: float | None, nd: int = 3):
    return None if x is None else round(x, nd)

def judge_quality(audio_meta: dict, asr_meta: dict, text: str) -> tuple[str, list[str]]:
    reasons: list[str] = []

    if not text.strip():
        reasons.append("empty_text")

    rms = audio_meta.get("rms_dbfs")
    sil = audio_meta.get("silence_ratio")
    clip = audio_meta.get("clip_ratio")

    no_speech = asr_meta.get("no_speech_prob")
    avg_lp = asr_meta.get("avg_logprob")
    comp = asr_meta.get("compression_ratio")

    if rms is not None and rms < -45:
        reasons.append("low_rms")
    if sil is not None and sil > 0.60:
        reasons.append("high_silence_ratio")
    if clip is not None and clip > 0.005:
        reasons.append("clipping")

    if no_speech is not None and no_speech > 0.60:
        reasons.append("high_no_speech_prob")
    if avg_lp is not None and avg_lp < -1.0:
        reasons.append("low_avg_logprob")
    if comp is not None and comp > 2.4:
        reasons.append("high_compression_ratio")

    if text and len(text) >= 40:
        run = 1
        best = 1
        prev = text[0]
        for ch in text[1:]:
            if ch == prev:
                run += 1
                best = max(best, run)
            else:
                run = 1
                prev = ch
        if best >= 20:
            reasons.append("long_char_run")

    bad_triggers = {"empty_text", "high_no_speech_prob", "high_compression_ratio", "long_char_run"}
    maybe_triggers = {"low_rms", "high_silence_ratio", "low_avg_logprob", "clipping"}

    if any(r in bad_triggers for r in reasons):
        return "bad", reasons
    if any(r in maybe_triggers for r in reasons):
        return "maybe", reasons
    return "good", reasons

def save_wav_mono16(path: Path, audio_f32: np.ndarray, sr: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

# -------------------------
# Whisper model cache
# -------------------------
_MODEL_CACHE: dict[tuple[str, str, str], WhisperModel] = {}

def get_model_for(model_path: str) -> WhisperModel:
    key = (model_path, ASR_DEVICE, ASR_COMPUTE)
    m = _MODEL_CACHE.get(key)
    if m is None:
        log(f"[ASR] loading model: {model_path} device={ASR_DEVICE} compute={ASR_COMPUTE}")
        m = WhisperModel(model_path, device=ASR_DEVICE, compute_type=ASR_COMPUTE)
        _MODEL_CACHE[key] = m
        log("[ASR] model loaded")
    return m

def clear_model_cache_for(model_path: str | None):
    global _MODEL_CACHE
    if model_path is None:
        _MODEL_CACHE = {}
        return
    key = (model_path, ASR_DEVICE, ASR_COMPUTE)
    _MODEL_CACHE.pop(key, None)

_ASR_PROVIDER = None

def get_asr_provider():
    global _ASR_PROVIDER
    if _ASR_PROVIDER is None:
        _ASR_PROVIDER = create_asr_provider(ASR_CFG, get_model_for)
    return _ASR_PROVIDER

def set_current_remote_model(model_name: str, model_id: str | None = None) -> None:
    normalized_name = str(model_name or "").strip()
    normalized_id = str(model_id or "").strip()
    if normalized_name:
        CURRENT["asr"]["model_name"] = normalized_name
        correction_tool_app.state.asr_models = [normalized_name]
    if normalized_id:
        CURRENT["asr"]["model_id"] = normalized_id

async def refresh_remote_model_info() -> dict | None:
    if ASR_PROVIDER_NAME == "whisper":
        return None
    try:
        info = await get_asr_provider().ready()
    except Exception as exc:
        log(f"[ASR] {ASR_PROVIDER_NAME} /ready failed: {exc}")
        return None
    model_name = str(info.get("model") or "").strip()
    model_id = str(info.get("model_id") or "").strip()
    set_current_remote_model(model_name, model_id)
    backend = str(info.get("backend") or "").strip().lower()
    language = str((ASR_CFG.get("vibevoice") or {}).get("language") or "").strip().lower()
    if ASR_PROVIDER_NAME == "vibevoice-asr" and backend == "vibeasr-cpp" and language in {"ja", "japanese", "日本語"}:
        log("[ASR] WARNING: VibeVoice-ASR-BitNetの明示対応言語に日本語は含まれていません。Transformers版を使用してください。")
    return info

def set_asr_model_by_id(model_id: str) -> tuple[bool, str]:
    """
    ★ config.json の asr.models のキーを受け取り、モデルを切り替える
    """
    global MODELS_REGISTRY, ASR_MODEL_ID, ASR_MODEL

    if ASR_PROVIDER_NAME != "whisper":
        return (False, "model switching is available only for the whisper provider")

    MODELS_REGISTRY = load_models_registry()
    if model_id not in MODELS_REGISTRY:
        return (False, f"unknown model_id: {model_id}")

    old_path = ASR_MODEL

    ASR_MODEL_ID = model_id
    ASR_MODEL = MODELS_REGISTRY[model_id]

    CURRENT["asr"]["model_name"] = model_id
    CURRENT["asr"]["model_path"] = ASR_MODEL

    clear_model_cache_for(old_path)

    log(f"[ASR] model switched -> id={ASR_MODEL_ID} path={ASR_MODEL}")
    append_asr_config_event("model_switched")
    return (True, "ok")

# -------------------------
# dyna watcher
# -------------------------
DYNA_WATCH_DIR = resolve_relpath(CFG.get("dyna_watch_dir", "data/SpeechID"))
DYNA_GLOB = CFG.get("dyna_glob", "dyna*.txt")
DYNA_DELETE_AFTER_READ = bool(CFG.get("delete_after_read", True))
DYNA_ID_INCLUDES_BRANCH = bool(CFG.get("dyna_id_includes_branch", False))

def list_dyna_files() -> list[Path]:
    if not DYNA_WATCH_DIR.exists():
        return []
    return list(DYNA_WATCH_DIR.glob(DYNA_GLOB))


def dyna_file_signature(path):
    try:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size
    except OSError:
        return None

def pick_latest_dyna_file(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    paths = sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)
    return paths[0]

def delete_all_dyna_files(paths: list[Path]):
    if not DYNA_DELETE_AFTER_READ:
        return
    for p in paths:
        try:
            p.unlink()
        except Exception as e:
            log(f"[DYNA] delete failed {p}: {e}")

def read_patient_id_from_dyna(path: Path) -> dict | None:
    try:
        with open(path, "rb") as f:
            raw = f.readline()

        line = raw.decode("cp932", errors="replace").strip()
        if not line:
            return None

        # Format: 31355,漢字名,半角カナのフリガナ,性別1＝男2＝女,生年月日yyyy/mm/dd
        parts = line.split(",")
        if not parts:
            return None
            
        try:
            identity = decode_chart_id(parts[0], DYNA_ID_INCLUDES_BRANCH)
        except ValueError:
            return None
            
        name = parts[1].strip() if len(parts) > 1 else ""
        kana = parts[2].strip() if len(parts) > 2 else ""
        gender = parts[3].strip() if len(parts) > 3 else ""
        dob = parts[4].strip() if len(parts) > 4 else ""
        
        return {
            **identity,
            "name": name,
            "kana": kana,
            "gender": gender,
            "dob": dob,
            "last_seen_ts": now_iso()
        }

    except Exception as e:
        log(f"[DYNA] read error {path}: {e}")
        return None

# -------------------------
# Patient Data Cache
# -------------------------
_PATIENT_INFO_CACHE: dict[str, dict] = {}

def load_patient_data():
    global _PATIENT_INFO_CACHE
    if not PATIENT_DATA_PATH.exists():
        return
    try:
        with PATIENT_DATA_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    pid = str(obj.get("patient_id", ""))
                    if pid:
                        _PATIENT_INFO_CACHE[pid] = obj
                except Exception:
                    continue
        log(f"[PATIENT] loaded {len(_PATIENT_INFO_CACHE)} patients from {PATIENT_DATA_PATH.name}")
    except Exception as e:
        log(f"[PATIENT] load error: {e}")

def save_patient_info(info: dict):
    if not info or "patient_id" not in info:
        return
    pid = str(info["patient_id"])
    _PATIENT_INFO_CACHE[pid] = info
    append_jsonl_line(PATIENT_DATA_PATH, info)

def get_patient_info(pid: str) -> dict | None:
    return _PATIENT_INFO_CACHE.get(str(pid))

# WSごとのStateを持つ
CLIENTS: dict[WebSocket, "State"] = {}
DISCONNECTED_RECORDINGS: dict[str, tuple[RecordingSession, float]] = {}


def auto_recording_owner():
    return next(((ws, st) for ws, st in CLIENTS.items()
                 if st.recording.auto_enabled), (None, None))


async def recording_status(ws, st, **extra):
    rec = st.recording
    remaining = max(0, rec.deadline - time.monotonic()) if rec.deadline else None
    await ws.send_json({
        "type": "recording_control", "enabled": AUTO_RECORDING["enabled"],
        "auto_enabled": rec.auto_enabled, "active": rec.active,
        "within_schedule": within_schedule(AUTO_RECORDING),
        "remaining_seconds": remaining,
        "settings": AUTO_RECORDING, **extra,
    })


async def handle_recording_command(ws, st, command):
    """Only clinical sockets participate; the server grants starts before audio capture."""
    if st.active_target is not None:
        return
    action = command["command"]
    st.recording_registered = True
    rec = st.recording
    if action == "recording_register":
        client_id = str(command.get("client_id", ""))[:80]
        if client_id and not st.recording_client_id:
            st.recording_client_id = client_id
            saved = DISCONNECTED_RECORDINGS.pop(client_id, None)
            if saved and saved[1] > time.monotonic():
                st.recording = rec = saved[0]
                if rec.expired(time.monotonic()) or command.get("recording") is not True:
                    rec.stop()
        requested = command.get("auto_enabled") is True and AUTO_RECORDING["enabled"]
        owner_ws, _ = auto_recording_owner()
        conflict = requested and owner_ws is not None and owner_ws is not ws
        rec.auto_enabled = requested and not conflict
        if not rec.auto_enabled:
            rec.request_id = ""
        await recording_status(ws, st, error="別の画面で自動開始が有効です。" if conflict else "")
        return
    if action == "recording_begin":
        request_id = command.get("request_id", "")
        error = ""
        if any(other is not st and (other.recording.active or
               (other.active_target is None and other.last_audio_rx > time.time() - 2))
               for other in CLIENTS.values()):
            error = "別の画面で録音中です。"
        elif command.get("patient_id") != CURRENT["patient_id"]:
            error = "患者が切り替わったため、録音を開始しませんでした。"
        elif command.get("chart_branch", CURRENT.get("chart_branch")) != CURRENT.get("chart_branch"):
            error = "枝番が切り替わったため、録音を開始しませんでした。"
        elif request_id and (request_id != rec.request_id or not rec.auto_enabled or
                             time.monotonic() > rec.request_deadline or
                             command.get("patient_id") != CURRENT["patient_id"] or
                             not within_schedule(AUTO_RECORDING)):
            error = "自動開始の条件が変わったため開始しませんでした。"
        if not error and not rec.active:
            rec.begin(time.monotonic(), AUTO_RECORDING["stop_after_minutes"], CURRENT["patient_id"])
        await recording_status(ws, st, reply_to=command.get("id"), granted=not error, error=error)
    elif action == "recording_end":
        rec.stop()
        await recording_status(ws, st)
    elif action == "recording_sync":
        await recording_status(ws, st)


async def request_auto_recording(pid):
    if not within_schedule(AUTO_RECORDING):
        return
    ws, st = auto_recording_owner()
    if st is None or any(other.recording.active for other in CLIENTS.values()):
        return
    # Expire delayed start requests, e.g. after a suspended browser wakes up.
    rec = st.recording
    rec.request_id = uuid.uuid4().hex
    rec.request_deadline = time.monotonic() + 15
    await ws.send_json({"type": "auto_recording_start", "patient_id": pid,
                        "chart_branch": CURRENT.get("chart_branch"),
                        "request_id": rec.request_id})


async def finish_expired_recording(st, jsonl_path):
    await st.asr_q.join()
    enqueue_auto_llm_for_jsonl(Path(jsonl_path), reason="recording_stop")


async def expire_recording(ws, st):
    # Capture and finalize before yielding, so a patient change cannot redirect audio.
    st.recording.stop()
    target = st.capture_target()
    destination = resolve_asr_target(target)
    seg = st.finalize_segment(target, st.active_generation)
    st.reset_audio()
    if seg:
        await st.asr_q.put(seg)
    task = asyncio.create_task(finish_expired_recording(st, destination["jsonl_path"]))
    task.add_done_callback(lambda t: log(f"[AUTO_REC] stop failed: {t.exception()}")
                           if not t.cancelled() and t.exception() else None)
    await ws.send_json({"type": "auto_recording_stop", "reason": "time_limit"})


async def recording_deadline_tick():
    for client_id, (_, expires) in list(DISCONNECTED_RECORDINGS.items()):
        if expires <= time.monotonic():
            DISCONNECTED_RECORDINGS.pop(client_id, None)
    for ws, st in list(CLIENTS.items()):
        if st.active_target is not None:
            continue
        if not getattr(st, "recording_registered", False) and not st.recording.active:
            continue
        try:
            if AUTO_RECORDING["enabled"] and st.recording.expired(time.monotonic()):
                await expire_recording(ws, st)
            elif AUTO_RECORDING["enabled"]:
                await recording_status(ws, st)
        except Exception as e:
            log(f"[AUTO_REC] client update failed: {e}")


async def recording_deadline_task():
    while True:
        try:
            await recording_deadline_tick()
        except Exception as e:
            log(f"[AUTO_REC] deadline error: {e}")
        await asyncio.sleep(1)

async def broadcast(obj: dict, *, reset_states: bool = False):
    dead: list[WebSocket] = []
    for ws, st in list(CLIENTS.items()):
        # Patient changes affect the clinical session, never an open memo recording.
        if reset_states and st.active_target is None:
            st.reset_pending = True
        try:
            await ws.send_json(obj)
        except Exception:
            dead.append(ws)

    for ws in dead:
        CLIENTS.pop(ws, None)

def any_client_recording(*, within_sec: float = 2.0) -> bool:
    now = time.time()
    for st in CLIENTS.values():
        if st.active_target and st.active_target.get("type") == "memo":
            continue
        last_audio_rx = getattr(st, "last_audio_rx", 0.0) or 0.0
        if last_audio_rx > 0 and (now - last_audio_rx) <= within_sec:
            return True
    return False

async def dyna_watch_task():
    log(f"[DYNA] watcher started dir={DYNA_WATCH_DIR} glob={DYNA_GLOB}")
    last_batch_sig = None
    # Existing files may still select a patient, but must not start the microphone.
    initial_files = {dyna_file_signature(p) for p in list_dyna_files()}

    while True:
        try:
            paths = list_dyna_files()
            if not paths:
                await asyncio.sleep(0.5)
                continue

            latest = pick_latest_dyna_file(paths)
            if latest is None:
                await asyncio.sleep(0.5)
                continue

            st = latest.stat()
            fresh_event = (str(latest), st.st_mtime_ns, st.st_size) not in initial_files
            sig = (str(latest), st.st_mtime_ns, st.st_size, len(paths))
            if sig == last_batch_sig:
                await asyncio.sleep(0.5)
                continue

            await asyncio.sleep(0.25)

            pinfo = read_patient_id_from_dyna(latest)

            delete_all_dyna_files(paths)
            last_batch_sig = sig

            if pinfo:
                pid = pinfo["patient_id"]
                save_patient_info(pinfo)
                # 録音中の患者遷移では即座に新規セッションを確定し、
                # UIへ session_txt を載せて通知する。
                await _do_patient_switch(pid, create_new=any_client_recording(),
                                         chart_branch=pinfo["chart_branch"],
                                         source_chart_id=pinfo["source_chart_id"])
                if fresh_event:
                    await request_auto_recording(pid)

            await asyncio.sleep(0.5)

        except Exception as e:
            log(f"[DYNA] watcher error: {e}")
            await asyncio.sleep(1.0)

# -------------------------
# Web
# -------------------------
STATIC_DIR = resolve_relpath("static")

async def identify_audit_target(request: HTTPConnection):
    if not isinstance(request, Request):
        return
    if request.method != "POST" or not request.url.path.startswith("/api/"):
        return
    target = request.scope.get("audit_target")
    if target is None:
        return
    if request.headers.get("content-type", "").split(";")[0] == "application/json":
        try:
            payload = await request.json()
        except (ValueError, UnicodeError):
            return
        if isinstance(payload, dict):
            for key in ("patient_id", "session", "name", "memo_id", "llm_file"):
                value = payload.get(key)
                if isinstance(value, str) and value:
                    target[key] = value[:256]
    if not target and CURRENT.get("patient_id"):
        target["active_patient"] = str(CURRENT["patient_id"])


app = FastAPI(dependencies=[Depends(identify_audit_target)])
app.add_middleware(ClientAuth, cfg=CFG, directory=APP_DIR)


@app.middleware("http")
async def history_response_timing(request: Request, call_next):
    path = request.url.path
    measured = (path in {"/api/sessions", "/api/patient/switch"}
                or (path.startswith("/api/patient/") and path.endswith("/sessions"))
                or path.startswith("/api/llm/history/item/"))
    started = time.perf_counter()
    response = await call_next(request)
    if measured:
        elapsed = (time.perf_counter() - started) * 1000
        response.headers["Server-Timing"] = f"app;dur={elapsed:.1f}"
        route = getattr(request.scope.get("route"), "path", path)
        log(f"[PERF] {request.method} {route} server_ms={elapsed:.1f}")
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

so_labeler_app.state.default_data_dir = str(OUTPUTS_DIR.parent)
so_labeler_app.state.default_llm_mode = "openai"
_so_labeler_prompts = LLM_CFG.get("so_labeler_prompts") or {}
if not isinstance(_so_labeler_prompts, dict):
    _so_labeler_prompts = {}
_so_labeler_prompt_items = []
_so_labeler_prompt_templates = {}
for _pid, _cfg in _so_labeler_prompts.items():
    if not isinstance(_pid, str) or not _pid.strip():
        continue
    if not isinstance(_cfg, dict):
        continue
    _label = (_cfg.get("label") or _pid).strip()
    _template = (_cfg.get("template") or "").strip()
    if not _template:
        continue
    _so_labeler_prompt_items.append({"id": _pid, "label": _label})
    _so_labeler_prompt_templates[_pid] = _template
_so_labeler_prompt_items.sort(key=lambda x: x["id"])
so_labeler_app.state.llm_config = {
    "base_url": LLM_BASE_URL,
    "api_key": LLM_API_KEY,
    "model": LLM_MODEL_DEFAULT,
    "timeout_sec": int(LLM_TIMEOUT),
    "temperature": float(LLM_TEMPERATURE),
    "top_p": float(LLM_TOP_P),
    "reasoning_enabled": LLM_REASONING_ENABLED,
}
so_labeler_app.state.so_labeler_prompt_items = _so_labeler_prompt_items
so_labeler_app.state.so_labeler_prompt_templates = _so_labeler_prompt_templates
so_labeler_app.state.default_prompt_id = (
    LLM_CFG.get("so_labeler_default_prompt_id")
    or (_so_labeler_prompt_items[0]["id"] if _so_labeler_prompt_items else "boundary_v1")
)
correction_tool_app.state.default_data_dir = str(OUTPUTS_DIR.parent)
correction_tool_app.state.correction_rules_path = str(CORRECTION_RULES_PATH)
correction_tool_app.state.llm_config = {
    "base_url": LLM_BASE_URL,
    "api_key": LLM_API_KEY,
    "model": LLM_MODEL_DEFAULT,
    "timeout_sec": int(LLM_TIMEOUT),
    "temperature": float(LLM_TEMPERATURE),
    "top_p": float(LLM_TOP_P),
    "reasoning_enabled": LLM_REASONING_ENABLED,
}
_correction_prompt_items = [{"id": "correction_v1", "label": "誤変換補正候補 v1"}]
_correction_prompt_templates = {
    "correction_v1": (
        "以下は耳鼻科診察会話のASRテキストです。明らかな誤変換だけを高精度で抽出してください。"
        "返答はJSON配列のみで、各要素は"
        "{{\"wrong\":\"誤変換\",\"correct\":\"正しい語\",\"reason\":\"短い理由\"}}"
        "の形式。最大10件。自信が低いものは出さないでください。\n\n"
        "{transcript}\n"
    )
}
if isinstance(LLM_CFG.get("correction_tool_prompts"), dict):
    _correction_prompt_items = []
    _correction_prompt_templates = {}
    for _pid, _cfg in (LLM_CFG.get("correction_tool_prompts") or {}).items():
        if not isinstance(_cfg, dict):
            continue
        _template = str(_cfg.get("template") or "").strip()
        if not _template:
            continue
        _correction_prompt_items.append({"id": _pid, "label": str(_cfg.get("label") or _pid)})
        _correction_prompt_templates[_pid] = _template
correction_tool_app.state.prompt_items = _correction_prompt_items
correction_tool_app.state.prompt_templates = _correction_prompt_templates
correction_tool_app.state.default_prompt_id = (
    LLM_CFG.get("correction_tool_default_prompt_id")
    or (_correction_prompt_items[0]["id"] if _correction_prompt_items else "correction_v1")
)
correction_tool_app.state.asr_models = (
    [] if ASR_PROVIDER_NAME != "whisper" else list((MODELS_REGISTRY or {}).keys())
)
app.mount("/analysis-tools", analysis_tools_app)
app.mount("/so-labeler", so_labeler_app)

# -------------------------
# データ表示
# -------------------------
def _parse_session_name(name: str):
    info = parse_session_name(name) if name.endswith(".txt") else None
    if info is None:
        return None
    return info["patient_id"], info["stamp"]

def _list_session_txt_files() -> list[Path]:
    # Sort by the timestamp embedded in the filename so non-content updates
    # do not reshuffle the legacy/basic session list.
    return [OUTPUTS_DIR / row["name"] for row in get_session_index().sessions()]

# =========================================
# Phase 1: カルテビュー用ヘルパー
# =========================================

def get_approved_llm_file(jsonl_path: Path) -> str | None:
    """
    JSONLを読み、最後に記録された type=approved イベントのLLMファイル名を返す。
    承認が無ければ None。
    """
    if not jsonl_path.exists():
        return None
    approved = None
    try:
        with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("type") == "approved":
                    approved = rec.get("llm_file")
    except Exception:
        pass
    return approved

def list_patient_sessions(pid: str) -> list[dict]:
    """
    患者IDに紐づく全セッション一覧を返す。
    各セッションにLLMファイル一覧・承認済みファイル名を付加。
    """
    current_txt = CURRENT.get("text_path")
    current_name = Path(current_txt).name if current_txt else None
    result = []
    for row in get_session_index().sessions(pid):
        stamp = row["stamp"]
        result.append({
            "session_txt": row["name"],
            "session_id": Path(row["name"]).stem,
            "chart_branch": row["chart_branch"],
            "stamp": stamp,
            "date": f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]}",
            "time": f"{stamp[9:11]}:{stamp[11:13]}",
            "is_current": row["name"] == current_name,
            "llm_files": row["llm_files"],
            "approved_file": row["approved_file"],
        })
    return result

@app.get("/api/sessions")
async def api_sessions():
    """
    Returns list of distinct sessions, now injecting patient_info
    """
    started = time.perf_counter()
    items = []
    for row in get_session_index().recent_patients():
        pid, stamp = row["patient_id"], row["stamp"]
        items.append({
            "patient_id": pid,
            "session_txt": row["name"],
            "date": f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]}",
            "time": f"{stamp[9:11]}:{stamp[11:13]}",
            "patient_info": get_patient_info(pid),
        })
    elapsed_ms = (time.perf_counter() - started) * 1000
    log(f"[HISTORY] source=sqlite recent_patients={len(items)} elapsed_ms={elapsed_ms:.1f}")
    return {"ok": True, "items": items}

async def _do_patient_switch(pid: str, create_new: bool = True,
                             chart_branch: int | None = None,
                             source_chart_id: str | None = None) -> dict:
    """
    患者切替の共通ロジック。
    dyna_watch_task() と POST /api/patient/switch の両方から呼ぶ。
    既に同じ患者・枝番の場合は何もせず現在セッション情報を返す。
    """
    if AUTO_RECORDING["enabled"]:
        for ws, st in list(CLIENTS.items()):
            if st.active_target is None and st.recording.expired(time.monotonic()):
                await expire_recording(ws, st)

    # Keep current session only when both session files are already assigned.
    previous_pid, previous_branch = CURRENT.get("patient_id"), CURRENT.get("chart_branch")
    if (CURRENT["patient_id"] == pid and previous_branch == chart_branch
            and CURRENT.get("text_path") and CURRENT.get("jsonl_path")):
        return {
            "patient_id": pid,
            "chart_branch": chart_branch,
            "session_txt": (Path(CURRENT["text_path"]).name if CURRENT.get("text_path") else ""),
            "resumed": False,
            "switched": False,
        }

    # 切替前セッションを自動LLMに投げる
    try:
        prev_jsonl = CURRENT.get("jsonl_path")
        if prev_jsonl:
            enqueue_auto_llm_for_jsonl(Path(prev_jsonl))
    except Exception as e:
        log(f"[AUTO_LLM] enqueue failed: {e}")

    resumed = False
    today_txt = find_latest_session_txt_for_patient_today(pid, chart_branch)
    if today_txt:
        info = _parse_session_name(today_txt)
        if info:
            _pid, _stamp = info
            txt_path = (OUTPUTS_DIR / today_txt).resolve()
            jsonl_path = (OUTPUTS_DIR / today_txt.replace(".txt", ".jsonl")).resolve()
            if txt_path.exists() and jsonl_path.exists():
                CURRENT["patient_id"] = _pid
                CURRENT["chart_branch"] = chart_branch
                CURRENT["source_chart_id"] = source_chart_id
                CURRENT["session_stamp"] = _stamp
                CURRENT["text_path"] = str(txt_path)
                CURRENT["jsonl_path"] = str(jsonl_path)
                append_resume_marker(
                    txt_path=CURRENT["text_path"],
                    jsonl_path=CURRENT["jsonl_path"],
                    patient_id=_pid,
                    stamp=_stamp
                )
                resumed = True

    if not resumed:
        if create_new:
            new_session(pid, chart_branch, source_chart_id)
        else:
            CURRENT["patient_id"] = pid
            CURRENT["chart_branch"] = chart_branch
            CURRENT["source_chart_id"] = source_chart_id
            CURRENT["session_stamp"] = None
            CURRENT["text_path"] = None
            CURRENT["jsonl_path"] = None
            CURRENT["full_text"] = ""

    for ws, st in list(CLIENTS.items()):
        if st.active_target is None:
            # A branch change is a new consultation even for the same patient.
            if st.recording.active and st.recording.patient_id == pid and previous_branch != chart_branch:
                st.recording.deadline = time.monotonic() + AUTO_RECORDING["stop_after_minutes"] * 60
            if previous_pid != pid or previous_branch != chart_branch:
                st.recording.request_id = ""
            st.recording.switch_patient(time.monotonic(), AUTO_RECORDING["stop_after_minutes"], pid)
            if AUTO_RECORDING["enabled"] and st.recording.active:
                await recording_status(ws, st)

    log(f"[SESSION] {'resumed' if resumed else 'switched'} patient_id={pid} txt={CURRENT['text_path']} create_new={create_new}")

    await broadcast({
        "type": "patient_changed",
        "patient_id": pid,
        "chart_branch": chart_branch,
        "text_path": CURRENT["text_path"],
        "jsonl_path": CURRENT["jsonl_path"],
        "session_txt": (Path(CURRENT["text_path"]).name if CURRENT.get("text_path") else ""),
        "resumed": resumed,
        "patient_info": get_patient_info(pid)
    }, reset_states=True)

    return {
        "patient_id": CURRENT["patient_id"],
        "chart_branch": CURRENT.get("chart_branch"),
        "session_txt": (Path(CURRENT["text_path"]).name if CURRENT.get("text_path") else ""),
        "resumed": resumed,
        "switched": True,
    }

# -------------------------
# Web (Definition moved up)
# -------------------------
STATIC_DIR = APP_DIR / "static"

@app.get("/")
async def index(request: Request):
    page = "viewer" if request.scope.get("clinical_role") == "viewer" else "index"
    return FileResponse(STATIC_DIR / (page + ".html"))

@app.get("/memo")
async def memo_page(request: Request):
    page = "viewer" if request.scope.get("clinical_role") == "viewer" else "memo"
    return FileResponse(STATIC_DIR / (page + ".html"))

@app.get("/api/version")
async def api_version():
    return {"ok": True, "version": APP_VERSION}

@app.on_event("startup")
async def _startup():
    load_patient_data()
    log("[INDEX] checking session metadata (transcripts stay in files)")
    await asyncio.to_thread(get_session_index)
    await refresh_remote_model_info()
    asyncio.create_task(dyna_watch_task())
    asyncio.create_task(recording_deadline_task())

    # Auto LLM worker（逐次キュー処理）
    asyncio.create_task(_auto_llm_worker())

    cleanup_expired_wavs(CFG)
    log("[APP] startup complete")

@app.get("/api/memo-templates")
async def api_memo_templates():
    try:
        data = load_memo_templates(MEMO_TEMPLATES_PATH)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
    return {
        "ok": True,
        "templates": [item for item in data["templates"] if item["enabled"]],
    }


@app.get("/api/memo-ai-prompts")
async def api_memo_ai_prompts():
    return {
        "ok": True,
        "default_prompt_id": MEMO_LLM_DEFAULT_PROMPT_ID,
        "prompts": [
            {"id": prompt_id, "label": meta["label"]}
            for prompt_id, meta in MEMO_LLM_PROMPTS.items()
        ],
    }


@app.post("/api/memos")
async def api_memo_create(payload: Dict[str, Any] = Body(default={})):
    patient_id = str(payload.get("patient_id") or CURRENT.get("patient_id") or "").strip()
    document_type = str(payload.get("document_type") or "free_text").strip()[:80]
    title = str(payload.get("title") or "音声メモ").strip()[:200] or "音声メモ"
    memo_id = f"memo_{now_stamp()}_{uuid.uuid4().hex[:8]}"
    paths = _memo_paths(memo_id)
    created_at = now_iso()
    meta = {
        "id": memo_id,
        "patient_id": patient_id,
        "document_type": document_type,
        "title": title,
        "status": "draft",
        "recorded_by": current_recorder.get(),
        "created_at": created_at,
        "updated_at": created_at,
    }
    paths["draft_path"].touch(exist_ok=False)
    paths["meta_path"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "memo": meta, "current_user": current_recorder.get(), "draft": ""}


@app.get("/api/memos")
async def api_memo_list(patient_id: Optional[str] = None):
    requested_patient_id = (
        str(CURRENT.get("patient_id") or "").strip()
        if patient_id is None
        else str(patient_id).strip()
    )
    items = []
    for meta_path in MEMO_OUTPUTS_DIR.glob("memo_*.meta.json"):
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            if not isinstance(meta, dict):
                continue
            if str(meta.get("patient_id") or "") != requested_patient_id:
                continue
            memo_id = str(meta.get("id") or "")
            normalize_asr_target({"type": "memo", "id": memo_id})
            items.append({
                "id": memo_id,
                "patient_id": requested_patient_id,
                "title": str(meta.get("title") or "音声メモ"),
                "status": str(meta.get("status") or "draft"),
                "created_at": str(meta.get("created_at") or ""),
                "updated_at": str(meta.get("updated_at") or meta.get("created_at") or ""),
            })
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    items.sort(key=lambda item: (item["updated_at"], item["id"]), reverse=True)
    return {"ok": True, "patient_id": requested_patient_id, "items": items[:200]}


@app.get("/api/memos/{memo_id}")
async def api_memo_get(memo_id: str):
    try:
        meta = load_memo_meta(memo_id)
        paths = _memo_paths(memo_id)
    except (ValueError, FileNotFoundError) as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=404)
    return {
        "ok": True,
        "memo": meta,
        "current_user": current_recorder.get(),
        "draft": paths["draft_path"].read_text(encoding="utf-8", errors="replace") if paths["draft_path"].exists() else "",
    }


@app.post("/api/memos/{memo_id}/draft")
async def api_memo_save_draft(memo_id: str, payload: Dict[str, Any] = Body(...)):
    text = payload.get("text")
    if not isinstance(text, str):
        return JSONResponse({"ok": False, "error": "text must be a string"}, status_code=400)
    if len(text) > 100000:
        return JSONResponse({"ok": False, "error": "text too large"}, status_code=413)
    try:
        meta = load_memo_meta(memo_id)
        paths = _memo_paths(memo_id)
    except (ValueError, FileNotFoundError) as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=404)

    paths["draft_path"].write_text(text, encoding="utf-8")
    meta["updated_by"] = current_recorder.get()
    meta["updated_at"] = now_iso()
    paths["meta_path"].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "updated_at": meta["updated_at"]}


@app.post("/api/memos/{memo_id}/llm")
async def api_memo_llm(memo_id: str, payload: Dict[str, Any] = Body(...)):
    prompt_id = str(
        payload.get("prompt_id") or payload.get("action") or MEMO_LLM_DEFAULT_PROMPT_ID
    ).strip()
    source_text = payload.get("text")
    model = str(payload.get("model") or LLM_MODEL_DEFAULT).strip() or LLM_MODEL_DEFAULT
    if prompt_id not in MEMO_LLM_PROMPTS:
        return JSONResponse({"ok": False, "error": "unknown memo AI prompt"}, status_code=400)
    if not isinstance(source_text, str) or not source_text.strip():
        return JSONResponse({"ok": False, "error": "text required"}, status_code=400)
    if len(source_text) > 50000:
        return JSONResponse({"ok": False, "error": "text too large"}, status_code=413)
    try:
        load_memo_meta(memo_id)
    except (ValueError, FileNotFoundError) as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=404)

    prompt = MEMO_LLM_PROMPTS[prompt_id]["template"].replace("{text}", source_text.strip())
    t0 = time.time()
    try:
        result = generate_llm_text(
            model=model,
            prompt=prompt,
            timeout_sec=LLM_TIMEOUT,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
        )
        result = strip_thinking_from_response(result).strip()
        return {
            "ok": True, "text": result, "prompt_id": prompt_id, "action": prompt_id, "model": model,
            "elapsed_sec": round(time.time() - t0, 3),
        }
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/api/patient/{pid}/info")
async def api_patient_info(pid: str):
    info = get_patient_info(pid)
    if not info:
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    return {"ok": True, "patient_info": info}

@app.get("/api/llm/models")
async def api_llm_models():
    try:
        models = list_openai_models(LLM_BASE_URL, api_key=LLM_API_KEY, timeout_sec=LLM_TIMEOUT)
        if LLM_MODEL_DEFAULT and LLM_MODEL_DEFAULT not in models:
            models.insert(0, LLM_MODEL_DEFAULT)
        return {"ok": True, "models": models, "default_model": LLM_MODEL_DEFAULT}
    except Exception as e:
        fallback_models = [LLM_MODEL_DEFAULT] if LLM_MODEL_DEFAULT else []
        return JSONResponse(
            {"ok": False, "error": str(e), "models": fallback_models, "default_model": LLM_MODEL_DEFAULT},
            status_code=502,
        )

@app.get("/api/llm/prompts")
async def api_llm_prompts():
    items = list_prompt_items_from_cfg()
    return {"ok": True, "items": items.get("items", []), "default_prompt_id": items.get("default")}

@app.get("/api/llm/history")
async def api_llm_history(session: str = "", patient_id: str = ""):
    session = (session or "").strip()
    patient_id = (patient_id or "").strip()

    if session and _parse_session_name(session) is None:
        return JSONResponse({"ok": False, "error": "invalid session"}, status_code=400)
    files = get_session_index().llm_history(session=session or None, patient_id=patient_id)

    items = []
    for name in files:
        parts = name.split("__")
        model = parts[1] if len(parts) > 1 else ""
        prompt = parts[2] if len(parts) > 2 else ""
        items.append({"id": name, "label": f"{model} / {prompt} / {name[-19:-4]}"})

    return {"ok": True, "items": items}

@app.get("/api/llm/history/item/{item_id}")
def api_llm_history_item(item_id: str):
    # File I/O runs in FastAPI's thread pool, so a slow disk does not block
    # patient changes, WebSockets, or other summary reads on the event loop.
    started = time.perf_counter()
    item_id = unquote(item_id)
    if "/" in item_id or "\\" in item_id or ".." in item_id:
        return JSONResponse({"ok": False, "error": "invalid id"}, status_code=400)

    p = (LLM_DIR / item_id).resolve()
    # Python>=3.9
    if not p.is_file():
        return JSONResponse({"ok": False, "error": "not found"}, status_code=404)
    if LLM_DIR.resolve() not in p.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)

    txt = p.read_text(encoding="utf-8", errors="replace")
    log(f"[HISTORY] source=file summary_read_ms={(time.perf_counter() - started) * 1000:.1f}")
    return {"ok": True, "summary": txt}

# ★ Phase 1: LLM承認 API
@app.post("/api/llm/approve")
async def api_llm_approve(payload: Dict[str, Any] = Body(...)):
    """
    指定セッションのJSONLに type=approved を追記して原本を確定する。
    ファイル自体は変更しない（追記のみ）。
    payload: { "session": "pid_stamp.txt", "llm_file": "pid_stamp__model__prompt__ts.txt" }
    """
    session_txt = (payload.get("session") or "").strip()
    llm_file    = (payload.get("llm_file") or "").strip()

    if not session_txt or not llm_file:
        return JSONResponse({"ok": False, "error": "session and llm_file required"}, status_code=400)

    if not llm_file.startswith(Path(session_txt).stem + "__"):
        return JSONResponse({"ok": False, "error": "LLM file belongs to another session"}, status_code=400)

    info = _parse_session_name(session_txt)
    if not info:
        return JSONResponse({"ok": False, "error": "invalid session name"}, status_code=400)

    # パストラバーサル防止
    if "/" in llm_file or "\\" in llm_file or ".." in llm_file:
        return JSONResponse({"ok": False, "error": "invalid llm_file"}, status_code=400)

    jsonl_path = (OUTPUTS_DIR / session_txt.replace(".txt", ".jsonl")).resolve()
    if OUTPUTS_DIR.resolve() not in jsonl_path.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)
    if not jsonl_path.exists():
        return JSONResponse({"ok": False, "error": "jsonl not found"}, status_code=404)

    llm_path = (LLM_DIR / llm_file).resolve()
    if LLM_DIR.resolve() not in llm_path.parents:
        return JSONResponse({"ok": False, "error": "invalid llm path"}, status_code=400)
    if not llm_path.exists():
        return JSONResponse({"ok": False, "error": "llm file not found"}, status_code=404)

    ts = now_iso()
    append_jsonl({
        "type": "approved",
        "ts": ts,
        "patient_id": info[0],
        "stamp": info[1],
        "llm_file": llm_file,
    }, str(jsonl_path))

    log(f"[APPROVE] session={session_txt} llm_file={llm_file}")
    return {"ok": True, "approved_file": llm_file, "ts": ts}

@app.post("/api/auto-llm/enqueue-current")
async def api_auto_llm_enqueue_current():
    if not AUTO_LLM_ENABLED:
        return {"ok": True, "enqueued": False, "reason": "disabled"}

    cur_jsonl = CURRENT.get("jsonl_path")
    if not cur_jsonl:
        return {"ok": True, "enqueued": False, "reason": "no_current_session"}

    jsonl_path = Path(cur_jsonl).resolve()
    if OUTPUTS_DIR.resolve() not in jsonl_path.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)
    if not jsonl_path.exists():
        return {"ok": True, "enqueued": False, "reason": "jsonl_not_found"}

    queued = enqueue_auto_llm_for_jsonl(jsonl_path, reason="recording_stop")
    return {
        "ok": True,
        "enqueued": queued > 0,
        "queued": queued,
        "reason": None if queued > 0 else "no_jobs",
        "jsonl": jsonl_path.name,
    }

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>\s*", re.IGNORECASE)
_SOAP_HEADING_PATTERNS = [
    re.compile(r"^\s*\*\*S(?:\s*[\(（][^*\n]+[\)）])?\*\*", re.MULTILINE),
    re.compile(r"^\s*【S】", re.MULTILINE),
    re.compile(r"^\s*＜S＞", re.MULTILINE),
    re.compile(r"^\s*S(?:ubjective)?\s*[：:]", re.MULTILINE),
]

def strip_thinking_from_response(text: str) -> str:
    if not text:
        return ""
    # <think>…</think> の完全ブロックを除去し、孤立タグも落とす。
    text2 = _THINK_BLOCK_RE.sub("", text)
    text2 = _THINK_TAG_RE.sub("", text2).lstrip()

    # 推論メモが前置きされても、SOAP見出し以降だけを採用する。
    for cre in _SOAP_HEADING_PATTERNS:
        m = cre.search(text2)
        if m:
            return text2[m.start():].strip()

    return text2.strip()


@app.get("/api/hearing-translation/settings")
async def api_hearing_translation_settings():
    """公開してよい字幕翻訳設定だけをUIへ返す。"""
    return {
        "ok": True,
        "enabled": HEARING_TRANSLATION_ENABLED,
        "model": HEARING_TRANSLATION_MODEL,
        "languages": [
            {"id": item["id"], "label": item["label"]}
            for item in HEARING_TRANSLATION_LANGUAGES
        ],
        "default_language": HEARING_TRANSLATION_DEFAULT_LANGUAGE,
    }


@app.get("/api/hearing-translation/models")
async def api_hearing_translation_models():
    try:
        models = await asyncio.to_thread(
            list_openai_models, HEARING_TRANSLATION_BASE_URL,
            api_key=HEARING_TRANSLATION_API_KEY, timeout_sec=HEARING_TRANSLATION_TIMEOUT,
        )
        if HEARING_TRANSLATION_MODEL and HEARING_TRANSLATION_MODEL not in models:
            models.insert(0, HEARING_TRANSLATION_MODEL)
        return {"ok": True, "models": models}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=502)


@app.post("/api/hearing-translation/settings")
async def api_hearing_translation_update_settings(payload: Dict[str, Any] = Body(...)):
    global HEARING_TRANSLATION_MODEL
    model = payload.get("model")
    if not isinstance(model, str) or not model.strip() or len(model) > 256:
        return JSONResponse({"ok": False, "error": "model must be a non-empty string (max 256 characters)"}, status_code=400)
    model = model.strip()
    temporary_path = None
    try:
        # Preserve unrelated settings, including edits made since startup.
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        config.setdefault("hearing_translation", {})["model"] = model
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=CONFIG_PATH.parent,
            prefix=".config-", suffix=".tmp", delete=False,
        ) as f:
            temporary_path = Path(f.name)
            json.dump(config, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.chmod(temporary_path, CONFIG_PATH.stat().st_mode & 0o777)
        os.replace(temporary_path, CONFIG_PATH)
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"設定の保存に失敗しました: {e}"}, status_code=500)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    HEARING_TRANSLATION_MODEL = model
    HEARING_TRANSLATION_CFG["model"] = model
    CFG["hearing_translation"] = HEARING_TRANSLATION_CFG
    return {"ok": True, "model": model}


@app.post("/api/hearing-translation/translate")
async def api_hearing_translation_translate(payload: Dict[str, Any] = Body(...)):
    """1つの字幕セグメントを翻訳する。結果はファイルへ保存しない。"""
    if not HEARING_TRANSLATION_ENABLED:
        return JSONResponse(
            {"ok": False, "error": "hearing translation is disabled"},
            status_code=503,
        )
    if not HEARING_TRANSLATION_MODEL:
        return JSONResponse(
            {"ok": False, "error": "hearing translation model is not configured"},
            status_code=503,
        )

    model = HEARING_TRANSLATION_MODEL
    source_text = str(payload.get("text") or "").strip()
    if not source_text:
        return JSONResponse({"ok": False, "error": "text is required"}, status_code=400)
    if len(source_text) > 4000:
        return JSONResponse({"ok": False, "error": "text is too long"}, status_code=400)

    language_id = str(
        payload.get("language") or HEARING_TRANSLATION_DEFAULT_LANGUAGE
    ).strip()
    language = next(
        (item for item in HEARING_TRANSLATION_LANGUAGES if item["id"] == language_id),
        None,
    )
    if language is None:
        return JSONResponse({"ok": False, "error": "unsupported language"}, status_code=400)

    prompt = (
        f"Translate the following Japanese medical conversation subtitle into "
        f"{language['name']}. Preserve the meaning, questions, short replies, names, "
        "numbers, and uncertainty exactly. Do not add explanations or facts. "
        "Return only the translated subtitle, without quotes or Markdown.\n\n"
        f"Japanese subtitle:\n{source_text}"
    )
    t0 = time.time()
    try:
        # ASRとは別の専用workerで逐次処理する。LLMが遅くても音声受信と
        # ASR結果のWebSocket送信は先へ進められる。
        loop = asyncio.get_running_loop()
        translated, response_payload = await loop.run_in_executor(
            _HEARING_TRANSLATION_EXECUTOR,
            partial(
                openai_chat_text,
                base_url=HEARING_TRANSLATION_BASE_URL,
                api_key=HEARING_TRANSLATION_API_KEY,
                model=model,
                prompt=prompt,
                timeout_sec=HEARING_TRANSLATION_TIMEOUT,
                temperature=0.0,
                top_p=0.9,
                reasoning_enabled=HEARING_TRANSLATION_REASONING_ENABLED,
            ),
        )
        translated = strip_thinking_from_response(translated).strip()
        if not translated:
            raise RuntimeError("empty translation response")
        log(
            f"[HEARING_TRANSLATION] model={model} "
            f"language={language_id} response_len={len(translated)}"
        )
        return {
            "ok": True,
            "text": translated,
            "language": language_id,
            "model": response_payload.get("model", model),
            "elapsed_sec": round(time.time() - t0, 3),
        }
    except Exception as e:
        log(f"[HEARING_TRANSLATION] failed language={language_id}: {e}")
        return JSONResponse({"ok": False, "error": str(e)}, status_code=502)

@app.post("/api/llm/soap")
async def api_llm_soap(payload: Dict[str, Any] = Body(...)):
    MAX_ASR_TEXT_CHARS = 50000

    session_txt = (payload.get("session") or "").strip()
    min_quality = (payload.get("min_quality") or "good").strip()
    prompt_id = (payload.get("prompt_id") or LLM_DEFAULT_PROMPT_ID or "soap_v1").strip()

    model = (payload.get("model") or "").strip() or LLM_MODEL_DEFAULT
    temperature = float(payload.get("temperature") or LLM_TEMPERATURE)
    top_p = float(payload.get("top_p") or LLM_TOP_P)

    max_lines = payload.get("max_lines")
    try:
        max_lines = int(max_lines) if max_lines not in (None, "", 0, "0") else None
    except Exception:
        max_lines = None

    # decide jsonl path
    if session_txt:
        if not session_txt.endswith(".txt"):
            return JSONResponse({"ok": False, "error": "session must be .txt name"}, status_code=400)
        jsonl_path = (OUTPUTS_DIR / session_txt.replace(".txt", ".jsonl")).resolve()
    else:
        if not CURRENT.get("jsonl_path"):
            return JSONResponse({"ok": False, "error": "no current session"}, status_code=400)
        jsonl_path = Path(CURRENT["jsonl_path"]).resolve()

    if OUTPUTS_DIR.resolve() not in jsonl_path.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)
    if not jsonl_path.exists():
        return JSONResponse({"ok": False, "error": f"not found: {jsonl_path.name}"}, status_code=404)

    # payload優先：クライアントで手修正した transcript を使えるようにする
    asr_text_payload = payload.get("asr_text")
    if len(asr_text_payload) > MAX_ASR_TEXT_CHARS:
        return JSONResponse({"ok": False, "error": "ASR text too large"}, status_code=413)

    if isinstance(asr_text_payload, str) and asr_text_payload.strip():
        asr_text = asr_text_payload.strip()
    else:
        asr_text = collect_asr_text_from_jsonl(jsonl_path, min_quality=min_quality, max_lines=max_lines)

    if not asr_text.strip():
        return JSONResponse({"ok": False, "error": "ASR text empty"}, status_code=400)

    prompt = build_prompt_from_cfg(prompt_id, asr_text)

    t0 = time.time()
    try:
        response_text = generate_llm_text(
            model=model,
            prompt=prompt,
            timeout_sec=LLM_TIMEOUT,
            temperature=temperature,
            top_p=top_p,
        )
        summary = response_text
        summary = strip_thinking_from_response(summary)
        summary = summary.strip()
        elapsed = round(time.time() - t0, 3)

        saved_id = save_llm_summary(jsonl_path=jsonl_path, model=model, prompt_id=prompt_id, summary=summary)
        append_jsonl({"type": "llm_summary", "ts": now_iso(), "llm_file": saved_id}, jsonl_path)
        return {
            "ok": True,
            "summary": summary,
            "model": model,
            "prompt_id": prompt_id,
            "elapsed_sec": elapsed,
            "saved_id": saved_id,
            "session_jsonl": jsonl_path.name,
        }
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

# -------------------------
# ASR APIs
# -------------------------
@app.get("/api/asr/models")
async def api_asr_models():
    if ASR_PROVIDER_NAME != "whisper":
        ready_info = await refresh_remote_model_info()
        model_name = str(CURRENT.get("asr", {}).get("model_name") or ASR_PROVIDER_NAME)
        display_name = model_name if ready_info is not None else "未接続"
        return {
            "provider": ASR_PROVIDER_NAME,
            "current": model_name,
            "models": [{"id": model_name, "label": asr_model_label(ASR_PROVIDER_NAME, display_name)}],
            "switchable": False,
            "model_id": (ready_info or {}).get("model_id"),
            "ready": ready_info is not None,
        }
    reg = load_models_registry()
    cur = CURRENT.get("asr", {}).get("model_name") or ASR_MODEL_ID

    if not cur and reg:
        cur_path = CURRENT.get("asr", {}).get("model_path") or ASR_MODEL
        for k, v in reg.items():
            if v == cur_path:
                cur = k
                break

    return {
        "provider": ASR_PROVIDER_NAME,
        "current": cur,
        "models": [
            {"id": k, "label": asr_model_label(ASR_PROVIDER_NAME, k)}
            for k in sorted(reg.keys())
        ],
        "switchable": True,
    }

@app.post("/api/asr/model")
async def api_asr_set_model(payload: dict = Body(...)):
    model_id = (payload.get("id") or "").strip()
    ok, msg = set_asr_model_by_id(model_id)
    if not ok:
        return {"ok": False, "error": msg}
    return {"ok": True, "current": CURRENT["asr"]["model_name"]}

@app.post("/api/asr/config")
async def api_asr_set_config(payload: dict = Body(...)):
    a = CURRENT.setdefault("asr", {})
    changed = False

    if "language" in payload and isinstance(payload["language"], str):
        a["language"] = payload["language"].strip() or "ja"
        changed = True

    if "temperature" in payload:
        try:
            a["temperature"] = float(payload["temperature"])
            changed = True
        except Exception:
            pass

    if "prompt" in payload and isinstance(payload["prompt"], str):
        a["prompt"] = payload["prompt"]
        changed = True

    if changed:
        append_asr_config_event("config_updated")

    return {"ok": True, "asr": dict(a)}

# -------------------------
# Session APIs
# -------------------------
# Legacy/basic session list (kept for backward compatibility)
@app.get("/api/sessions/basic")
def api_sessions_basic():
    items = []
    for p in _list_session_txt_files():
        info = _parse_session_name(p.name)
        if not info:
            continue
        patient_id, stamp = info
        items.append({
            "name": p.name,
            "patient_id": patient_id,
            "chart_branch": parse_session_name(p.name)["chart_branch"],
            "stamp": stamp,
            "label": f"{patient_id} / {stamp[:8]} {stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}",
        })

    items.sort(key=lambda x: x["stamp"], reverse=True)
    return {"items": items}

@app.get("/api/session/{name}")
def api_session_get(name: str):
    name = unquote(name)

    info = _parse_session_name(name)
    if not info:
        return JSONResponse({"error": "invalid session name"}, status_code=400)

    p = (OUTPUTS_DIR / name).resolve()
    if OUTPUTS_DIR.resolve() not in p.parents:
        return JSONResponse({"error": "invalid path"}, status_code=400)

    if not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)

    text = p.read_text(encoding="utf-8", errors="replace")
    patient_id, stamp = info

    meta = None
    j = (OUTPUTS_DIR / name.replace(".txt", ".jsonl")).resolve()
    if OUTPUTS_DIR.resolve() in j.parents and j.exists():
        try:
            with open(j, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("type") == "session_start":
                        meta = obj.get("meta")
                        break
        except Exception as e:
            log(f"[SESSION] jsonl read failed: {j}: {e}")

    return {"name": name, "patient_id": patient_id, "stamp": stamp,
            "chart_branch": parse_session_name(name)["chart_branch"], "text": text, "meta": meta}

@app.post("/api/session/transcript")
async def api_session_transcript(payload: Dict[str, Any] = Body(...)):
    session_txt = (payload.get("session") or "").strip()
    text = payload.get("text")

    if not isinstance(text, str):
        return JSONResponse({"ok": False, "error": "text must be string"}, status_code=400)
    if len(text) > 50000:
        return JSONResponse({"ok": False, "error": "text too large"}, status_code=413)

    if session_txt:
        info = _parse_session_name(session_txt)
        if not info:
            return JSONResponse({"ok": False, "error": "invalid session name"}, status_code=400)
        txt_path = (OUTPUTS_DIR / session_txt).resolve()
        jsonl_path = (OUTPUTS_DIR / session_txt.replace(".txt", ".jsonl")).resolve()
    else:
        if not CURRENT.get("text_path") or not CURRENT.get("jsonl_path"):
            return JSONResponse({"ok": False, "error": "no current session"}, status_code=400)
        txt_path = Path(CURRENT["text_path"]).resolve()
        jsonl_path = Path(CURRENT["jsonl_path"]).resolve()
        session_txt = txt_path.name

    if OUTPUTS_DIR.resolve() not in txt_path.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)
    if OUTPUTS_DIR.resolve() not in jsonl_path.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)
    if not jsonl_path.exists():
        return JSONResponse({"ok": False, "error": "jsonl not found"}, status_code=404)

    before_text = ""
    if txt_path.exists():
        before_text = txt_path.read_text(encoding="utf-8", errors="replace")

    normalized = text.strip()
    stored_text = normalized + ("\n" if normalized else "")
    if before_text == stored_text:
        return {"ok": True, "changed": False, "text": normalized}

    try:
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        txt_path.write_text(stored_text, encoding="utf-8")
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"write txt failed: {e}"}, status_code=500)

    try:
        append_jsonl_line(jsonl_path, {
            "type": "transcript_update",
            "ts": datetime.datetime.now().isoformat(),
            "session_txt": session_txt,
            "source": "hearing_edit",
            "before_sha1": _sha1_text(before_text),
            "after_sha1": _sha1_text(stored_text),
            "chars": len(normalized),
        })
    except Exception:
        pass

    try:
        await broadcast({"type": "transcript_updated", "session_txt": session_txt, "text": normalized})
    except Exception:
        pass

    return {"ok": True, "changed": True, "text": normalized}

RESUME_MARK_RE = re.compile(r"^====\s*\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}\s+再開\s*====\s*$")

def strip_resume_markers(text: str) -> str:
    out = []
    for line in (text or "").splitlines():
        if RESUME_MARK_RE.match(line.strip()):
            continue
        out.append(line)
    return "\n".join(out).strip() + ("\n" if out else "")

@app.post("/api/correct/apply")
async def api_correct_apply(payload: Dict[str, Any] = Body(...)):
    """
    方針C:
      - JSONL(ASR原本)は変更しない
      - 表示用 .txt を補正後で置換
      - 補正履歴(type=correction)だけ同じJSONLに追記
    payload:
      {"session":"<pid>_<stamp>.txt"}  # 省略時は現在セッション
    """
    session_txt = (payload.get("session") or "").strip()

    # 対象txt / jsonl を決定
    if session_txt:
        info = _parse_session_name(session_txt)
        if not info:
            return JSONResponse({"ok": False, "error": "invalid session name"}, status_code=400)
        txt_path = (OUTPUTS_DIR / session_txt).resolve()
        jsonl_path = (OUTPUTS_DIR / session_txt.replace(".txt", ".jsonl")).resolve()
    else:
        if not CURRENT.get("text_path") or not CURRENT.get("jsonl_path"):
            return JSONResponse({"ok": False, "error": "no current session"}, status_code=400)
        txt_path = Path(CURRENT["text_path"]).resolve()
        jsonl_path = Path(CURRENT["jsonl_path"]).resolve()
        session_txt = txt_path.name

    # path traversal 防止
    if OUTPUTS_DIR.resolve() not in txt_path.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)
    if OUTPUTS_DIR.resolve() not in jsonl_path.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)

    if not txt_path.exists():
        return JSONResponse({"ok": False, "error": "txt not found"}, status_code=404)
    if not jsonl_path.exists():
        return JSONResponse({"ok": False, "error": "jsonl not found"}, status_code=404)

    rules = load_correction_rules()
    session_model = detect_asr_model_from_jsonl(jsonl_path)
    before_text = txt_path.read_text(encoding="utf-8", errors="replace")
    before_text = strip_resume_markers(before_text) 

    after_text, stats = apply_corrections(before_text, rules, model_name=session_model)

    # 変更が無ければそのまま返す
    if not stats.get("changed"):
        return {"ok": True, "changed": False, "text": before_text, "stats": stats}

    # 念のためバックアップ
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    bak_name = f"{session_txt}.{ts}.bak"
    bak_path = (CORRECTIONS_DIR / bak_name).resolve()
    bak_path.write_text(before_text, encoding="utf-8")

    # .txt を置換（表示はこちらが参照される）
    txt_path.write_text(after_text, encoding="utf-8")

    # JSONLへ補正履歴だけ追記（ASR原本レコードは維持）
    ev = {
        "type": "correction",
        "ts": datetime.datetime.now().isoformat(),
        "session_txt": session_txt,
        "rules_version": rules.get("version"),
        "model_name": session_model,
        "before_sha1": _sha1_text(before_text),
        "after_sha1": _sha1_text(after_text),
        "stats": stats,
        "backup_txt": bak_name,
    }
    append_jsonl_line(jsonl_path, ev)

    # 複数クライアントが見ている時に同期したいならブロードキャスト
    try:
        await broadcast({"type": "corrected", "session_txt": session_txt, "text": after_text, "stats": stats})
    except Exception:
        pass

    return {"ok": True, "changed": True, "text": after_text, "stats": stats, "backup": bak_name}

@app.post("/api/session/rebuild")
async def api_session_rebuild(payload: Dict[str, Any] = Body(...)):
    """
    JSONL原本(type=asr)から .txt を作り直して上書きする（原本に戻す）
    payload:
      {"session":"<pid>_<stamp>.txt"}  # 省略時は現在セッション
    """
    session_txt = (payload.get("session") or "").strip()

    # 対象txt / jsonl を決定（applyと同じ流儀）
    if session_txt:
        info = _parse_session_name(session_txt)
        if not info:
            return JSONResponse({"ok": False, "error": "invalid session name"}, status_code=400)
        txt_path = (OUTPUTS_DIR / session_txt).resolve()
        jsonl_path = (OUTPUTS_DIR / session_txt.replace(".txt", ".jsonl")).resolve()
    else:
        if not CURRENT.get("text_path") or not CURRENT.get("jsonl_path"):
            return JSONResponse({"ok": False, "error": "no current session"}, status_code=400)
        txt_path = Path(CURRENT["text_path"]).resolve()
        jsonl_path = Path(CURRENT["jsonl_path"]).resolve()
        session_txt = txt_path.name

    # path traversal 防止（applyと同じ）
    if OUTPUTS_DIR.resolve() not in txt_path.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)
    if OUTPUTS_DIR.resolve() not in jsonl_path.parents:
        return JSONResponse({"ok": False, "error": "invalid path"}, status_code=400)

    if not jsonl_path.exists():
        return JSONResponse({"ok": False, "error": "jsonl not found"}, status_code=404)

    # JSONLから type=asr の text を復元
    parts = []
    try:
        with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("type") == "asr":
                    t = rec.get("text")
                    if isinstance(t, str):
                        t = t.strip()
                        if t:
                            parts.append(t)

                elif rec.get("type") == "resume":
                    t = rec.get("text")
                    if isinstance(t, str):
                        t = t.strip()
                        if t:
                            parts.append(t)
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"read jsonl failed: {e}"}, status_code=500)

    rebuilt = "\n".join(parts).strip()
    if rebuilt:
        rebuilt += "\n"

    # 念のため現txtをバックアップ（applyと同じ流儀）
    backup_name = None
    try:
        if txt_path.exists():
            before_text = txt_path.read_text(encoding="utf-8", errors="replace")
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_name = f"{session_txt}.{ts}.rebuild.bak"
            bak_path = (CORRECTIONS_DIR / backup_name).resolve()
            bak_path.write_text(before_text, encoding="utf-8")
    except Exception:
        # バックアップ失敗は致命ではないので続行（必要ならreturnに変えてもOK）
        backup_name = None

    # .txt を上書き
    try:
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        txt_path.write_text(rebuilt, encoding="utf-8")
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"write txt failed: {e}"}, status_code=500)

    # JSONLへ履歴追記（原本は不変）
    try:
        ev = {
            "type": "rebuild",
            "ts": datetime.datetime.now().isoformat(),
            "session_txt": session_txt,
            "source": "jsonl_asr",
            "backup_txt": backup_name,
            "rebuilt_chars": len(rebuilt),
            "rebuilt_segments": len(parts),
        }
        append_jsonl_line(jsonl_path, ev)
    except Exception:
        pass

    # クライアント同期（任意）
    try:
        await broadcast({"type": "rebuilt", "session_txt": session_txt, "text": rebuilt})
    except Exception:
        pass

    return {
        "ok": True,
        "text": rebuilt,
        "stats": {"segments": len(parts), "chars": len(rebuilt)},
        "backup": backup_name,
    }

# ★ Phase 1: 患者セッション一覧 API
@app.get("/api/patient/{pid}/sessions")
def api_patient_sessions(pid: str):
    """
    患者IDに紐づく全セッション一覧を返す。
    各セッションにLLMファイル一覧・承認済みファイル名を付加。
    """
    pid = (pid or "").strip()
    if not pid:
        return JSONResponse({"ok": False, "error": "patient_id required"}, status_code=400)
    started = time.perf_counter()
    sessions = list_patient_sessions(pid)
    elapsed_ms = (time.perf_counter() - started) * 1000
    log(f"[HISTORY] source=sqlite patient_id={pid} sessions={len(sessions)} elapsed_ms={elapsed_ms:.1f}")
    return {"ok": True, "patient_id": pid, "sessions": sessions,
            "patient_info": get_patient_info(pid), "query_ms": round(elapsed_ms, 2)}

# ★ Phase 1: 手動カルテNo入力による患者切替 API
@app.post("/api/patient/switch")
async def api_patient_switch(payload: Dict[str, Any] = Body(...)):
    """
    手動入力のカルテNo（patient_id）で患者を切替える。
    dyna_watch_task と同じ _do_patient_switch() を呼ぶ。
    payload: { "patient_id": "123456", "create_new": true/false }
    """
    pid = (payload.get("patient_id") or "").strip()
    create_new = payload.get("create_new", True)
    if not pid:
        return JSONResponse({"ok": False, "error": "patient_id required"}, status_code=400)
    # Manual patient selection always uses the base patient ID. Only the EMR
    # import interprets its number according to dyna_id_includes_branch.
    branch = payload.get("chart_branch")
    if branch is not None and (type(branch) is not int or not 0 <= branch <= 9):
        return JSONResponse({"ok": False, "error": "chart_branch must be 0-9 or null"}, status_code=400)
    if not re.fullmatch(r"[0-9A-Za-z-]+", pid):
        return JSONResponse({"ok": False, "error": "invalid patient_id"}, status_code=400)
    result = await _do_patient_switch(pid, create_new=create_new, chart_branch=branch)
    return {"ok": True, **result}

# -------------------------
# Per-connection state
# -------------------------
class State:
    def __init__(self, active_target: dict | None = None):
        self.recorded_by = current_recorder.get()
        self.buf = np.zeros((0,), dtype=np.float32)
        self.ring: list[np.ndarray] = []
        self.in_speech = False
        self.voice_run = 0
        self.silence_run = 0
        self.utter_frames: list[np.ndarray] = []
        self.seg_index = 0
        self.last_level_sent = 0.0
        self.last_audio_rx = 0.0
        self.last_audio_health_log = 0.0
        self.noise_floor_db: float | None = None
        self.noise_levels_db = deque(maxlen=max(1, VAD_NOISE_WINDOW_FRAMES))
        self.calibration_frames = 0
        self.last_threshold_db = calc_auto_threshold_db(None)

        self.asr_q: asyncio.Queue[dict] = asyncio.Queue(maxsize=int(CFG.get("asr_queue", 20)))
        self.asr_task: asyncio.Task | None = None
        self.reset_pending = False
        self.active_target = normalize_asr_target(active_target) if active_target else None
        self.active_generation = 0
        self.recording = RecordingSession()
        self.recording_client_id = ""
        self.recording_registered = False

    def capture_target(self) -> dict:
        if self.active_target is not None:
            return dict(self.active_target)
        return current_session_target()

    def reset_audio(self):
        self.buf = np.zeros((0,), dtype=np.float32)
        self.ring = []
        self.in_speech = False
        self.voice_run = 0
        self.silence_run = 0
        self.utter_frames = []
        self.noise_floor_db = None
        self.noise_levels_db.clear()
        self.calibration_frames = 0
        self.last_threshold_db = calc_auto_threshold_db(None)
        # Queued jobs already carry an immutable target. Keep them so results from
        # just before a patient change are saved to the original session.

    def discard_pending_jobs(self):
        """Release temporary memo audio when a WebSocket is going away."""
        try:
            while True:
                job = self.asr_q.get_nowait()
                try:
                    if (job.get("target") or {}).get("type") == "memo" and job.get("wav"):
                        Path(str(job["wav"])).unlink(missing_ok=True)
                finally:
                    self.asr_q.task_done()
        except asyncio.QueueEmpty:
            pass

    def push_ring(self, f: np.ndarray):
        self.ring.append(f)
        if len(self.ring) > PRE_ROLL_FRAMES:
            self.ring.pop(0)

    def update_noise_floor(self, level_db: float):
        if VAD_MODE != "auto":
            self.last_threshold_db = clamp_float(MANUAL_THRESHOLD_DB, VAD_MIN_THRESHOLD_DB, VAD_MAX_THRESHOLD_DB)
            return

        current_threshold = calc_auto_threshold_db(self.noise_floor_db)
        allow_update = (
            self.calibration_frames < VAD_CALIBRATION_FRAMES
            or level_db <= current_threshold - VAD_UPDATE_MARGIN_DB
        )
        if not allow_update:
            self.last_threshold_db = current_threshold
            return

        self.noise_levels_db.append(level_db)
        self.calibration_frames += 1

        if self.noise_levels_db:
            arr = np.array(self.noise_levels_db, dtype=np.float32)
            self.noise_floor_db = float(np.percentile(arr, VAD_QUIET_PERCENTILE))

        self.last_threshold_db = calc_auto_threshold_db(self.noise_floor_db)

    def current_threshold_db(self) -> float:
        if VAD_MODE == "auto":
            self.last_threshold_db = calc_auto_threshold_db(self.noise_floor_db)
        else:
            self.last_threshold_db = clamp_float(MANUAL_THRESHOLD_DB, VAD_MIN_THRESHOLD_DB, VAD_MAX_THRESHOLD_DB)
        return self.last_threshold_db

    def finalize_segment(self, target: dict, generation: int = 0):
        if not self.utter_frames:
            self.in_speech = False
            self.voice_run = 0
            self.silence_run = 0
            self.ring = []
            return None

        audio = np.concatenate(self.utter_frames).astype(np.float32, copy=False)

        self.utter_frames = []
        self.in_speech = False
        self.voice_run = 0
        self.silence_run = 0
        self.ring = []

        dur = audio.shape[0] / SR
        if dur < MIN_SEC:
            return None

        destination = resolve_asr_target(target)
        self.seg_index += 1
        if destination["type"] == "memo":
            temp_wav = tempfile.NamedTemporaryFile(prefix="speechsummarizer_memo_", suffix=".wav", delete=False)
            temp_wav.close()
            wavpath = Path(temp_wav.name)
        else:
            wav_dir = destination["wav_dir"]
            ensure_dir(wav_dir)
            wavpath = wav_dir / f"seg_{now_stamp()}_{self.seg_index:03d}.wav"
        save_wav_mono16(wavpath, audio, SR)

        audio_meta = {
            "rms_dbfs": round(rms_dbfs(audio), 2),
            "peak_dbfs": round(peak_dbfs(audio), 2),
            "clip_ratio": round(clip_ratio(audio), 4),
            "silence_ratio": round(silence_ratio(audio), 4),
            "zcr": round(zcr(audio), 4),
            "noise_floor_db": round(self.noise_floor_db, 2) if self.noise_floor_db is not None else None,
            "threshold_db": round(self.current_threshold_db(), 2),
            "vad_mode": VAD_MODE,
        }

        seg = {
            "recorded_by": self.recorded_by,
            "seg_id": self.seg_index,
            "dur": round(dur, 2),
            "wav": str(wavpath),
            "audio_meta": audio_meta,
            "target": normalize_asr_target(target),
            "generation": generation,
        }

        if destination["type"] == "session":
            append_jsonl(
                {"type": "saved", "ts": now_iso(), "patient_id": destination["patient_id"], **seg},
                str(destination["jsonl_path"])
            )

        cleanup_expired_wavs(CFG)
        return seg

# ==========================================
# WAV Auto Cleanup
# ==========================================

_last_wav_cleanup = None

def cleanup_expired_wavs(cfg: dict):
    """
    cfg["wav_expire_days"]:
        0 -> 削除しない
        N -> N日より古いwavを削除
    """
    global _last_wav_cleanup

    expire_days = cfg.get("wav_expire_days",0)  

    if not expire_days or int(expire_days) <= 0:
        return

    now = datetime.datetime.now()

    # 1時間に1回だけ実行（負荷軽減）
    if _last_wav_cleanup and (now - _last_wav_cleanup).seconds < 3600:
        return

    wav_dir = cfg.get("wav_dir", "data/wav")
    cutoff = now - datetime.timedelta(days=int(expire_days))

    if not os.path.isdir(wav_dir):
        return

    deleted = 0
    for fname in os.listdir(wav_dir):
        if not fname.lower().endswith(".wav"):
            continue

        fpath = os.path.join(wav_dir, fname)

        try:
            mtime = datetime.datetime.fromtimestamp(os.path.getmtime(fpath))
            if mtime < cutoff:
                os.remove(fpath)
                deleted += 1
        except Exception:
            pass

    if deleted > 0:
        print(f"[WAV CLEANUP] deleted {deleted} expired files")

    _last_wav_cleanup = now

# -------------------------
# ASR worker
# -------------------------
async def asr_worker(ws: WebSocket, st: State):
    if not ASR_ENABLED:
        log("[ASR] disabled -> worker exit")
        return

    log("[ASR] worker started")

    while True:
        job = await st.asr_q.get()
        try:
            seg_id = job.get("seg_id")
            wav = job.get("wav")
            dur = job.get("dur")
            audio_meta = job.get("audio_meta", {})

            cfg_rt = get_asr_runtime_config()
            log(
                f"[ASR] dequeued seg#{seg_id} provider={cfg_rt.get('provider')} "
                f"model={cfg_rt.get('model_name')}"
            )

            try:
                provider = get_asr_provider()
            except Exception as e:
                log(f"[ASR] provider initialization FAILED: {e}")
                await ws.send_json({"type": "error", "where": "asr_provider_init", "error": str(e)})
                continue

            t0 = time.time()
            log(f"[ASR] transcribe start seg#{seg_id:03d} dur={dur}s")

            result = await provider.transcribe(wav, cfg_rt)

            if not result.text.strip():
                log(
                    f"[ASR] empty result seg#{seg_id:03d} provider={result.provider} "
                    f"backend={result.backend} model={result.model}"
                )

            if result.provider != "whisper" and result.model:
                set_current_remote_model(result.model, result.model_id)

            # UI / .txt 用：Whisperはセグメントごとの改行を維持する。
            text_ui = result.text

            # 品質判定は「改行無し」のほうが安定するなら、ここで潰した版を使う
            text_for_judge = text_ui.replace("\r", " ").replace("\n", " ").strip()

            dt = time.time() - t0

            asr_meta = {
                "asr_sec": round(dt, 2),
                "provider": result.provider,
                "engine": result.engine,
                "model": result.model,
                "language": result.language,
                "provider_metrics": result.provider_metrics,
            }
            if result.timing:
                asr_meta["timing"] = result.timing
            if result.request_id:
                asr_meta["request_id"] = result.request_id
            if result.backend:
                asr_meta["backend"] = result.backend
            if result.model_id:
                asr_meta["model_id"] = result.model_id
            if result.segments:
                asr_meta["segments"] = result.segments
            # 後方互換: Whisperが実際に返した指標だけを従来キーにも保存する。
            if result.provider == "whisper":
                for metric_name in ("avg_logprob", "no_speech_prob", "compression_ratio"):
                    if metric_name in result.provider_metrics:
                        asr_meta[metric_name] = result.provider_metrics[metric_name]

            quality, reasons = judge_quality(audio_meta, asr_meta, text_for_judge)

            target = normalize_asr_target(job.get("target") or current_session_target())
            destination = resolve_asr_target(target)
            pid = destination["patient_id"]
            generation = int(job.get("generation") or 0)

            # Memo ASR is intentionally ephemeral. Clinical sessions retain the
            # existing readable transcript and JSONL audit trail.
            if destination["type"] == "session":
                if text_ui:
                    append_text_line(str(destination["text_path"]), text_ui)
                append_jsonl({
                    "type": "asr",
                    "recorded_by": job.get("recorded_by", st.recorded_by),
                    "ts": now_iso(),
                    "patient_id": pid,
                    "seg_id": seg_id,
                    "dur": dur,
                    "wav": wav,
                    "text": text_ui,
                    "target": target,
                    "generation": generation,
                    "asr_cfg": {
                        "provider": result.provider,
                        "model_name": result.model or cfg_rt.get("model_name"),
                        "model_path": cfg_rt.get("model_path") if result.provider == "whisper" else None,
                        "language": cfg_rt.get("language"),
                        "temperature": cfg_rt.get("temperature"),
                        "prompt": cfg_rt.get("prompt"),
                        "context": cfg_rt.get("context") if result.provider != "whisper" else None,
                        "hotwords": cfg_rt.get("hotwords") if result.provider == "vibevoice-asr" else None,
                        "include_segments": cfg_rt.get("include_segments") if result.provider == "vibevoice-asr" else None,
                        "beam_size": cfg_rt.get("beam_size"),
                        "condition_on_previous_text": cfg_rt.get("condition_on_previous_text"),
                    },
                    "meta": {"audio": audio_meta, "asr": asr_meta, "quality": quality, "reasons": reasons}
                }, str(destination["jsonl_path"]))

            log(
                f"[ASR] done seg#{seg_id:03d} sec={dt:.2f} "
                f"provider={result.provider} "
                f"q={quality} reasons={reasons} "
                f"rms={audio_meta.get('rms_dbfs')} no_speech={asr_meta.get('no_speech_prob')} "
                f"comp={asr_meta.get('compression_ratio')}"
            )

            # WebSocket へは改行入り表示を送る
            await ws.send_json({
                "type": "asr",
                "patient_id": pid,
                "seg_id": seg_id,
                "dur": dur,
                "wav": wav,
                "text": text_ui,
                "target": target,
                "generation": generation,
                "asr_cfg": {
                    "provider": result.provider,
                    "model_name": result.model or cfg_rt.get("model_name"),
                    "model_path": cfg_rt.get("model_path") if result.provider == "whisper" else None,
                    "language": cfg_rt.get("language"),
                    "temperature": cfg_rt.get("temperature"),
                    "prompt": cfg_rt.get("prompt"),
                },
                "meta": {"audio": audio_meta, "asr": asr_meta, "quality": quality, "reasons": reasons}
            })

        except Exception as e:
            log(f"[ASR] ERROR: {e}")
            await ws.send_json({"type": "error", "where": "asr", "error": str(e), "job": job})
        finally:
            try:
                if (job.get("target") or {}).get("type") == "memo" and job.get("wav"):
                    Path(str(job["wav"])).unlink(missing_ok=True)
            except Exception as cleanup_error:
                log(f"[MEMO] temporary wav cleanup failed: {cleanup_error}")
            st.asr_q.task_done()

# -------------------------
# WebSocket endpoint
# -------------------------
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket, target_type: str = "", target_id: str = ""):
    active_target = None
    if target_type or target_id:
        try:
            active_target = normalize_asr_target({"type": target_type, "id": target_id})
            resolve_asr_target(active_target)
        except (ValueError, FileNotFoundError):
            await ws.close(code=1008, reason="invalid ASR target")
            return
    await ws.accept()

    st = State(active_target=active_target)
    CLIENTS[ws] = st

    log(f"[WS] open enabled_asr={ASR_ENABLED}")
    st.asr_task = asyncio.create_task(asr_worker(ws, st))

    try:
        await ws.send_json({
            "type": "status",
            "msg": "connected",
            "recorded_by": st.recorded_by,
            "patient_id": CURRENT["patient_id"],
            "chart_branch": CURRENT.get("chart_branch"),
            "session_txt": (Path(CURRENT["text_path"]).name if CURRENT.get("text_path") else ""),
            "target": active_target,
        })

        while True:
            if st.reset_pending:
                st.reset_pending = False
                st.reset_audio()
                log("[WS] state reset (patient_changed)")

            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect

            text_message = message.get("text")
            if text_message is not None:
                try:
                    command = json.loads(text_message)
                except json.JSONDecodeError:
                    await ws.send_json({"type": "error", "where": "ws_command", "error": "invalid JSON"})
                    continue
                if not isinstance(command, dict):
                    continue
                if command.get("command") in {"recording_register", "recording_begin", "recording_end", "recording_sync"}:
                    await handle_recording_command(ws, st, command)
                    continue
                if command.get("command") == "set_generation":
                    try:
                        generation = int(command.get("generation"))
                        if generation < 0:
                            raise ValueError
                    except (TypeError, ValueError):
                        await ws.send_json({"type": "error", "where": "ws_command", "error": "invalid generation"})
                        continue
                    st.active_generation = generation
                    st.reset_audio()
                    await ws.send_json({"type": "generation_set", "generation": generation})
                    continue
                if command.get("command") == "flush":
                    target = st.capture_target()
                    seg = st.finalize_segment(target, st.active_generation)
                    if seg:
                        destination = resolve_asr_target(target)
                        await st.asr_q.put(seg)
                        await ws.send_json({"type": "saved", "patient_id": destination["patient_id"], **seg})
                    await st.asr_q.join()
                    await ws.send_json({"type": "flush_complete", "target": target, "generation": st.active_generation})
                continue

            data = message.get("bytes") or b""
            if active_target is None and AUTO_RECORDING["enabled"]:
                if st.recording.expired(time.monotonic()):
                    await expire_recording(ws, st)
                if st.recording.blocked:
                    continue
            if st.reset_pending:
                st.reset_pending = False
                st.reset_audio()
                log("[WS] state reset (patient_changed after receive)")
                # 患者切替と同時に届いた最初の音声チャンクも、新患者側で処理する。
                # ここで捨てると、切替直後に音声受信が止まったように見えることがある。
            st.last_audio_rx = time.time()
            x = np.frombuffer(data, dtype=np.float32)
            if x.size == 0:
                continue

            st.buf = np.concatenate([st.buf, x])

            while st.buf.shape[0] >= FRAME:
                f = st.buf[:FRAME]
                st.buf = st.buf[FRAME:]

                level = rms_dbfs(f)
                now = time.time()
                if now - st.last_audio_health_log >= 60.0:
                    st.last_audio_health_log = now
                    log(
                        f"[AUDIO_RX] alive dbfs={level:.2f} "
                        f"threshold={st.current_threshold_db():.2f} in_speech={st.in_speech}"
                    )
                if now - st.last_level_sent >= 0.5:
                    st.last_level_sent = now
                    await ws.send_json({
                        "type": "level",
                        "dbfs": round(level, 2),
                        "threshold_db": round(st.current_threshold_db(), 2),
                        "noise_floor_db": round(st.noise_floor_db, 2) if st.noise_floor_db is not None else None,
                        "vad_mode": VAD_MODE,
                    })

                st.push_ring(f)
                if not st.in_speech:
                    st.update_noise_floor(level)
                threshold_db = st.current_threshold_db()
                is_voice = level > threshold_db

                if not st.in_speech:
                    if is_voice:
                        st.voice_run += 1
                        if st.voice_run >= START_VOICE_FRAMES:
                            st.in_speech = True
                            st.utter_frames = list(st.ring)
                            st.silence_run = 0
                    else:
                        st.voice_run = 0
                else:
                    st.utter_frames.append(f)
                    if is_voice:
                        st.silence_run = 0
                    else:
                        st.silence_run += 1
                        if st.silence_run >= END_SILENCE_FRAMES:
                            target = st.capture_target()
                            seg = st.finalize_segment(target, st.active_generation)
                            if seg:
                                destination = resolve_asr_target(target)
                                try:
                                    st.asr_q.put_nowait(seg)
                                    await ws.send_json({"type": "saved", "patient_id": destination["patient_id"], **seg})
                                    log(f"[ASR_Q] enqueued seg#{seg['seg_id']:03d} dur={seg['dur']}s wav={seg['wav']}")
                                except asyncio.QueueFull:
                                    if target["type"] == "memo":
                                        Path(seg["wav"]).unlink(missing_ok=True)
                                    log(f"[ASR_Q] DROP seg#{seg['seg_id']:03d} (queue full)")
                                    await ws.send_json({"type": "asr_drop", "seg_id": seg["seg_id"], "reason": "asr_q full"})
                            continue

                    dur = sum(a.shape[0] for a in st.utter_frames) / SR
                    if dur >= MAX_SEC:
                        target = st.capture_target()
                        seg = st.finalize_segment(target, st.active_generation)
                        if seg:
                            destination = resolve_asr_target(target)
                            try:
                                st.asr_q.put_nowait(seg)
                                await ws.send_json({"type": "saved", "patient_id": destination["patient_id"], **seg})
                            except asyncio.QueueFull:
                                if target["type"] == "memo":
                                    Path(seg["wav"]).unlink(missing_ok=True)
                                await ws.send_json({"type": "asr_drop", "seg_id": seg["seg_id"], "reason": "asr_q full"})

    except WebSocketDisconnect:
        log("[WS] close")
    finally:
        # ★追加：最後の患者は patient_changed が起きないので、録音停止で auto_llm
        if active_target is None and st.recording_client_id:
            DISCONNECTED_RECORDINGS[st.recording_client_id] = (st.recording, time.monotonic() + 60)
        try:
            cur_jsonl = CURRENT.get("jsonl_path")
            if active_target is None and cur_jsonl:
                enqueue_auto_llm_for_jsonl(Path(cur_jsonl))
        except Exception as e:
            log(f"[AUTO_LLM] enqueue on stop failed: {e}")

        CLIENTS.pop(ws, None)
        if st.asr_task:
            st.asr_task.cancel()
            try:
                await st.asr_task
            except asyncio.CancelledError:
                pass
        st.discard_pending_jobs()

# -------------------------
# main
# -------------------------
def run_server():
    startup_threshold = clamp_float(MANUAL_THRESHOLD_DB, VAD_MIN_THRESHOLD_DB, VAD_MAX_THRESHOLD_DB)
    log(
        f"[APP] start SR={SR} frame={FRAME_MS}ms vad_mode={VAD_MODE} "
        f"manual_threshold={startup_threshold} margin={VAD_MARGIN_DB} dyna_dir={DYNA_WATCH_DIR}"
    )
    SSL_CFG = CFG.get("ssl", {}) or {}

    if not (APP_DIR / USERS_FILE).is_file():
        raise RuntimeError("ランチャーまたは python client_auth.py でユーザー名とパスワードを登録してください")
    host = server_host(CFG)
    if SSL_CFG.get("enabled"):
        uvicorn.run(
            app,
            host=host,
            port=int(CFG.get("port", 8000)),
            ssl_certfile=SSL_CFG.get("certfile"),
            ssl_keyfile=SSL_CFG.get("keyfile")
        )
    else:
        uvicorn.run(
            app,
            host=host,
            port=int(CFG.get("port", 8000))
        )

if __name__ == "__main__":
    run_server()
