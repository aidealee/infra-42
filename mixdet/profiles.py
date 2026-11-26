"""Pinned source, model and hardware settings used by every entry point."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = json.loads((ROOT / "upstream.lock").read_text(encoding="utf-8"))
UPSTREAM_SHA = LOCK["commit"]
PROFILE = "h100-tp4"
QWEN_MODEL = "qwen3-235b-thinking-2507"
QWEN_PROFILE = "h100-tp8"
MODEL_PROFILES = {"llama31-8b": PROFILE, "k2-think-v2": PROFILE, QWEN_MODEL: QWEN_PROFILE}
MODELS = tuple(MODEL_PROFILES)
PROFILES = (QWEN_PROFILE, PROFILE)
MODES = ("fast", "global", "upstream-dvr", "upstream-fill", "ready-only")
PATCH = ROOT / "patches" / "engine.patch"


def engine_root():
    return Path(os.getenv("MIXDET_ENGINE_ROOT", ROOT / ".cache" / "engines")).resolve()


def load_profile(model, profile=None):
    if model not in MODEL_PROFILES:
        raise ValueError(f"Unknown model: {model}")
    if profile is None:
        profile = MODEL_PROFILES[model]
    if profile != MODEL_PROFILES[model]:
        raise ValueError(f"Unknown model/profile: {model}/{profile}")
    base = ROOT / "configs" / profile
    settings = json.loads((base / "common.json").read_text(encoding="utf-8"))
    spec = json.loads((base / (model + ".json")).read_text(encoding="utf-8"))
    return {**spec, "alias": model, "profile": profile, "settings": settings}


def model_path(model):
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    return (Path(os.getenv("MODEL_ROOT", "/models")) / model).resolve()


def patch_digest():
    return hashlib.sha256(PATCH.read_bytes()).hexdigest()


def write_json(path, value):
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix="." + path.name, delete=False) as fp:
        temporary = Path(fp.name)
        try:
            json.dump(value, fp, ensure_ascii=False, indent=2, allow_nan=False)
            fp.write("\n")
        except BaseException:
            fp.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
