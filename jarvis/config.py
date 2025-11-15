from __future__ import annotations
import argparse, os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Config:
    backend: str = "ollama"
    endpoint: str = ""
    model: str = "llama3.1:8b"
    temperature: float = 0.4
    top_k_mem: int = 6
    max_history: int = 12
    voice_enabled: bool = False
    stt_model_size: str = "small.en"
    tts_engine: str = "pyttsx3"
    piper_cmd: str = ""
    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    collection: str = "jarvis_mem"
    episode_collection: str = "jarvis_episodes"
    docs_collection: str = "jarvis_files"
    always_listen: bool = False
    mic_device: str | None = None
    loopback_device: str | None = None
    wake_phrase: str = "jarvis"
    require_verified_voice: bool = True
    voice_threshold: float = 0.75
    voiceprint_label: str = "primary"
    enroll_voice_label: Optional[str] = None
    force_cpu_audio: bool = False
    user_name: str = "User"
    assistant_name: str = "Jarvis"
    allow_internet: bool = True
    python_timeout_s: int = 10

    @staticmethod
    def from_args() -> "Config":
        p = argparse.ArgumentParser()
        p.add_argument("--backend", default=os.getenv("JARVIS_BACKEND", "ollama"))
        p.add_argument("--endpoint", default=os.getenv("JARVIS_ENDPOINT", ""))
        p.add_argument("--model", default=os.getenv("JARVIS_MODEL", "llama3.1:8b"))
        p.add_argument("--temp", type=float, default=float(os.getenv("JARVIS_TEMP", "0.4")))
        p.add_argument("--voice", dest="voice_enabled", action="store_true")
        p.add_argument("--no-voice", dest="voice_enabled", action="store_false")
        p.set_defaults(voice_enabled=False)
        p.add_argument("--stt_model", default=os.getenv("JARVIS_STT", "medium.en"))
        p.add_argument("--tts", default=os.getenv("JARVIS_TTS", "piper"))
        p.add_argument("--piper_cmd", default=os.getenv("JARVIS_PIPER_CMD", ""))
        p.add_argument("--offline", action="store_true")
        p.add_argument("--always_listen", action="store_true", help="Enable continuous listening mode.")
        p.add_argument("--mic_device", default=os.getenv("JARVIS_MIC_DEVICE"))
        p.add_argument("--loopback_device", default=os.getenv("JARVIS_LOOPBACK_DEVICE"))
        p.add_argument("--wake_phrase", default=os.getenv("JARVIS_WAKE_PHRASE", "jarvis"))
        p.add_argument("--no-voice-verify", action="store_true", help="Allow responses without matching the primary voice.")
        p.add_argument("--voice_threshold", type=float, default=float(os.getenv("JARVIS_VOICE_THRESHOLD", "0.75")))
        p.add_argument("--voice_label", default=os.getenv("JARVIS_VOICE_LABEL", "primary"))
        p.add_argument("--enroll_voice", default=os.getenv("JARVIS_ENROLL_VOICE"))
        p.add_argument("--force_cpu_audio", action="store_true")
        args = p.parse_args()
        base_collection = os.getenv("JARVIS_COLLECTION", "jarvis_mem")
        episode_collection = os.getenv("JARVIS_EPISODES_COLLECTION", f"{base_collection}_episodes")
        docs_collection = os.getenv("JARVIS_DOCS_COLLECTION", f"{base_collection}_files")
        return Config(
            backend=args.backend, endpoint=args.endpoint, model=args.model,
            temperature=args.temp, voice_enabled=args.voice_enabled,
            stt_model_size=args.stt_model, tts_engine=args.tts,
            piper_cmd=args.piper_cmd, allow_internet=not args.offline,
            collection=base_collection,
            episode_collection=episode_collection,
            docs_collection=docs_collection,
            always_listen=args.always_listen or os.getenv("JARVIS_ALWAYS_LISTEN", "false").lower() == "true",
            mic_device=args.mic_device,
            loopback_device=args.loopback_device,
            wake_phrase=args.wake_phrase,
            require_verified_voice=not args.no_voice_verify and os.getenv("JARVIS_REQUIRE_VOICE", "true").lower() == "true",
            voice_threshold=args.voice_threshold,
            voiceprint_label=args.voice_label,
            enroll_voice_label=args.enroll_voice,
            force_cpu_audio=args.force_cpu_audio or os.getenv("JARVIS_FORCE_CPU_AUDIO", "false").lower() == "true",
        )
