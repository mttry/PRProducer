"""Central configuration for PRProducer.

Every machine-specific location, service endpoint and credential file is read
from the environment here, so the rest of the code never hardcodes them.
See `configs/env.example` for a documented template.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'toolkit'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


# ---- data and caches -------------------------------------------------------
DATA_ROOT = _path('PRPRODUCER_DATA_ROOT', REPO_ROOT / 'data')
# Processed CreativePR cases (`<case_id>_training_dataset/` folders).
CREATIVEPR_ROOT = _path('PRPRODUCER_CREATIVEPR_ROOT', DATA_ROOT / 'creativepr')
# Original template projects (`<case_id>/.../*.prproj`) the cases were built from.
CREATIVEPR_SOURCE_ROOT = _path('PRPRODUCER_CREATIVEPR_SOURCE_ROOT', DATA_ROOT / 'creativepr_sources')
CACHE_ROOT = _path('PRPRODUCER_CACHE_ROOT', REPO_ROOT / '.cache')
# SQLite asset catalog used by AssetCollector (build with asset_library/build_catalog_v2.py).
CATALOG_DB = str(_path('PRPRODUCER_CATALOG_DB', DATA_ROOT / 'asset_catalog.sqlite'))
# Open-licence fonts for the FFmpeg renderer (scripts/download_fonts.py).
RENDERER_FONT_ROOT = _path('PRPRODUCER_FONT_ROOT', REPO_ROOT / 'assets/fonts')
# Optional: fonts shipped with your own template projects (indexed faces.json).
PROJECT_FONT_ROOT = _path('PRPRODUCER_PROJECT_FONT_ROOT', DATA_ROOT / 'project_fonts')

# ---- model services --------------------------------------------------------
# OpenAI-compatible endpoint for the planning LLM (AssetCollector / EditPlanner).
LLM_BASE_URL = os.environ.get('PRPRODUCER_LLM_BASE_URL', 'https://api.openai.com/v1')
# OpenAI-compatible VLM endpoint used for asset/state captioning.
CAPTION_BASE_URL = os.environ.get('PRPRODUCER_CAPTION_BASE_URL', LLM_BASE_URL)
# Model served at CAPTION_BASE_URL; must accept image inputs and return JSON.
CAPTION_MODEL = os.environ.get('PRPRODUCER_CAPTION_MODEL', 'qwen38-27b-xp')
# Bearer key for the caption endpoint (empty for keyless local servers).
CAPTION_API_KEY = (os.environ.get('PRPRODUCER_CAPTION_API_KEY') or os.environ.get('PRPRODUCER_API_KEY')
                   or os.environ.get('API_KEY') or '')
# Gemini REST base (audio captioning, optional image generation).
GEMINI_BASE_URL = os.environ.get('PRPRODUCER_GEMINI_BASE_URL',
                                 'https://generativelanguage.googleapis.com/v1beta')
# OpenAI-compatible image/video generation endpoint.
GENERATION_BASE_URL = os.environ.get('PRPRODUCER_GENERATION_BASE_URL', LLM_BASE_URL)
# Text-embedding endpoint for the local asset catalog (bge-m3 in the paper).
EMBEDDING_BASE_URL = os.environ.get('PRPRODUCER_EMBEDDING_BASE_URL', LLM_BASE_URL)
EMBEDDING_MODEL = os.environ.get('PRPRODUCER_EMBEDDING_MODEL', 'BAAI/bge-m3')
# vLLM server hosting the fine-tuned PREditor (scripts/serve_editor_vllm.sh).
EDITOR_BASE_URL = os.environ.get('PRPRODUCER_EDITOR_BASE_URL', 'http://127.0.0.1:8035')

# Shell-style file containing `export API_KEY=...` (see configs/env.example).
API_KEY_FILE = _path('PRPRODUCER_API_KEY_FILE', Path.home() / '.config/prproducer/api_key.sh')

# ---- shared-storage path aliases -------------------------------------------
# Plans written on one host may reference media under another mount prefix.
# PRPRODUCER_PATH_ALIASES="old_prefix=new_prefix;old2=new2" rewrites them.
_ALIASES = [tuple(item.split('=', 1)) for item in
            os.environ.get('PRPRODUCER_PATH_ALIASES', '').split(';') if '=' in item]
SHARED_PREFIXES = tuple(dict.fromkeys(
    [p for pair in _ALIASES for p in pair] +
    [p for p in os.environ.get('PRPRODUCER_SHARED_PREFIXES', '').split(';') if p]))


def alias_path(value) -> Path:
    """Map a path written under an aliased mount prefix to the local one."""
    text = str(value)
    for old, new in _ALIASES:
        if text == old or text.startswith(old.rstrip('/') + '/'):
            return Path(new.rstrip('/') + text[len(old.rstrip('/')):])
    return Path(text)


def is_shared_path(value) -> bool:
    """True for media on slow shared storage that should be copied to the local cache."""
    text = str(alias_path(value))
    return any(text.startswith(prefix.rstrip('/') + '/') for prefix in SHARED_PREFIXES)


def api_key() -> str:
    """Text-model credential: PRPRODUCER_API_KEY, else the first API_KEY= in API_KEY_FILE."""
    value = os.environ.get('PRPRODUCER_API_KEY') or os.environ.get('API_KEY')
    if value:
        return value.strip()
    for line in API_KEY_FILE.read_text().splitlines() if API_KEY_FILE.exists() else []:
        line = line.strip()
        if line.startswith(('export ', 'API_KEY')):
            for name in ('API_KEY', 'PRPRODUCER_API_KEY'):
                if line.split('=', 1)[0].endswith(name) and '=' in line:
                    return line.split('=', 1)[1].strip().strip('"\'')
    raise RuntimeError('No API key: set PRPRODUCER_API_KEY or write ' + str(API_KEY_FILE))
