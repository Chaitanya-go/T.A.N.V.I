"""
src/tanvi/utils/config.py — Validated Pydantic Configuration Loader for T.A.N.V.I.
Anchors paths to PROJECT_ROOT (tanvi.paths) and supports
environment variable overrides for API keys (GEMINI_API_KEY, GROQ_API_KEY, TAVILY_API_KEY).
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from pydantic import BaseModel, Field, ValidationError

from tanvi.paths import PROJECT_ROOT  # noqa: E402  (single anchor)
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.example.yaml"


class ActivationConfig(BaseModel):
    mode: str = "push_to_talk"
    hotkey: str = "ctrl+alt"
    feedback_chimes: bool = True


class AudioConfig(BaseModel):
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    always_open_mic: bool = True
    pre_roll_ms: int = Field(default=220, ge=0, le=1000)


class WakeWordConfig(BaseModel):
    models: List[str] = Field(default_factory=list)
    threshold: float = Field(default=0.85, ge=0.0, le=1.0)


class STTConfig(BaseModel):
    provider: str = "groq"
    api_key: str = ""
    model: str = "whisper-large-v3"
    language: str = "en"
    silence_threshold: float = Field(default=0.015, ge=0.0)
    max_recording_seconds: int = Field(default=30, ge=1, le=300)
    offline_model_size: str = "base.en"
    prompt_context: str = (
        "T.A.N.V.I., desktop, screen, timer, WhatsApp, email, message, file."
    )


class LLMConfig(BaseModel):
    provider: str = "gemini"
    api_key: str = ""
    model: str = "gemini-3.5-flash-lite"
    fallback_model: str = "qwen2.5:3b"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    num_ctx: int = Field(default=8192, ge=512)
    num_predict: int = Field(default=1024, ge=64)
    native_tools: bool = True
    system_prompt: str = (
        "You are T.A.N.V.I. (Technological Autonomous Neural Virtual Intelligence), "
        "a concise, reliable voice and desktop assistant on Windows. "
        "Speak naturally in plain text without markdown formatting."
    )


class TTSConfig(BaseModel):
    provider: str = "edge_tts"
    voice: str = "en-US-AvaNeural"
    speed: float = Field(default=1.05, ge=0.6, le=2.0)
    credentials_file: str = "config/gcp_credentials.json"


class InternetConfig(BaseModel):
    tavily_api_key: str = ""
    max_results: int = Field(default=4, ge=1, le=20)


class LocalVisionConfig(BaseModel):
    model: str = "moondream"
    host: str = "http://localhost:11434"


class PrivacyConfig(BaseModel):
    persist_chat_history: bool = True
    chat_history_retention_days: int = Field(default=30, ge=0)
    permission_ttl_seconds: int = Field(default=45, ge=10, le=300)


class TasksConfig(BaseModel):
    """Background task engine (multi-step goals)."""
    enabled: bool = True
    # Planner model for tasks; empty = same as llm.model. A stronger model plans better.
    model: str = ""
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    # Document intelligence mode:
    #   local  = Local Only: nothing leaves the computer
    #   hybrid = local first; only uncertain, non-sensitive documents go to Gemini, after the user consents (default)
    #   gemini = Gemini judges every candidate (still with consent, minimal redacted excerpts)
    document_judge: str = "hybrid"
    judge_model: str = ""  # local Ollama model (default llm.fallback_model)
    cloud_judge_model: str = ""  # Gemini model (default tasks.model, then llm.model)
    cloud_allow_sensitive: bool = False  # documents that look sensitive (IDs, bank, medical...) stay local
    use_embeddings: bool = True
    # Remember, on this computer only, what was learned between tasks: the user's corrections, filings they
    # approved, and which files were already seen (so repeated tasks focus on new or changed files).
    memory: bool = True


class TanviConfig(BaseModel):
    user_name: str = ""
    multitasking_shield: bool = True
    hud_enabled: bool = True
    dry_run: bool = False
    activation: ActivationConfig = Field(default_factory=ActivationConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    wake_word: WakeWordConfig = Field(default_factory=WakeWordConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    internet: InternetConfig = Field(default_factory=InternetConfig)
    local_vision: LocalVisionConfig = Field(default_factory=LocalVisionConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    tasks: TasksConfig = Field(default_factory=TasksConfig)


def load_config(config_path: Optional[str] = None) -> TanviConfig:
    """
    Loads and validates T.A.N.V.I. YAML config anchored to PROJECT_ROOT,
    falling back to TANVI_CONFIG_PATH or settings.example.yaml if needed,
    and applying environment variable overrides for secrets.
    """
    env_path = os.environ.get("TANVI_CONFIG_PATH")
    target = Path(config_path) if config_path else (Path(env_path) if env_path else DEFAULT_CONFIG_PATH)
    if not target.is_absolute():
        target = PROJECT_ROOT / target

    raw: Dict[str, Any] = {}
    if target.exists():
        with open(target, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    elif DEFAULT_EXAMPLE_CONFIG_PATH.exists():
        with open(DEFAULT_EXAMPLE_CONFIG_PATH, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    else:
        raise FileNotFoundError(f"Configuration file not found: {target}")

    try:
        cfg = TanviConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid configuration in '{target}': {exc}") from exc

    # Environment variable overrides take precedence for secrets
    if os.environ.get("GEMINI_API_KEY"):
        cfg.llm.api_key = os.environ["GEMINI_API_KEY"].strip()
    if os.environ.get("GROQ_API_KEY"):
        cfg.stt.api_key = os.environ["GROQ_API_KEY"].strip()
    if os.environ.get("TAVILY_API_KEY"):
        cfg.internet.tavily_api_key = os.environ["TAVILY_API_KEY"].strip()

    # Resolve relative credentials_file path against PROJECT_ROOT
    if cfg.tts.credentials_file and not os.path.isabs(cfg.tts.credentials_file):
        cfg.tts.credentials_file = str(PROJECT_ROOT / cfg.tts.credentials_file)

    return cfg
