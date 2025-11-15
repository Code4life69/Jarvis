from __future__ import annotations

import subprocess, wave, time, shlex
from pathlib import Path
import os
import threading
from typing import Any, Callable, Iterable, Optional, Tuple
import numpy as np

try:
    import sounddevice as sd
    from faster_whisper import WhisperModel
except ImportError:
    sd = WhisperModel = None

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

try:
    from speechbrain.inference.speaker import EncoderClassifier
except ImportError:
    EncoderClassifier = None

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AUDIO_DIR = DATA_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
VOICEPRINT_DIR = DATA_DIR / "voiceprints"
VOICEPRINT_DIR.mkdir(parents=True, exist_ok=True)

class Speech:
    def __init__(
        self,
        stt_model: str,
        tts_engine: str,
        piper_cmd: str,
        mic_device: Optional[str] = None,
        loopback_device: Optional[str] = None,
        wake_phrase: str = "jarvis",
        require_user_voice: bool = True,
        always_listen: bool = False,
        voice_threshold: float = 0.75,
        primary_label: str = "primary",
        force_cpu_audio: bool = False,
    ):
        self.tts_engine = tts_engine
        self.piper_cmd = (piper_cmd or "").strip()
        if self.tts_engine == "piper" and not self.piper_cmd:
            if pyttsx3:
                print("[Speech] Piper command missing; falling back to pyttsx3 for TTS.")
                self.tts_engine = "pyttsx3"
            else:
                print("[Speech] Piper command missing and pyttsx3 unavailable; speech output disabled.")
        self.volume_scale = 0.10  # playback volume (1.0 = original)
        self._whisper_device = "cpu" if force_cpu_audio else "auto"
        self.whisper = self._init_whisper(stt_model, self._whisper_device)
        self.pytt = pyttsx3.init() if pyttsx3 and self.tts_engine == "pyttsx3" else None
        if self.pytt:
            self._configure_pytt_voice()
        self.mic_device = self._coerce_device(mic_device)
        self.loopback_device = self._coerce_device(loopback_device)
        self.wake_phrase = (wake_phrase or "").strip().lower()
        self.require_user_voice = require_user_voice
        self.always_listen = always_listen
        self._listeners: dict[str, dict[str, Any]] = {}
        self.force_cpu_audio = force_cpu_audio
        self.voice_threshold = voice_threshold
        self.primary_label = primary_label
        self.voiceprints: dict[str, np.ndarray] = self._load_voiceprints()
        self._classifier: Optional[EncoderClassifier] = None
        self._warned_voiceprint = False

    def _coerce_device(self, device: Optional[str]) -> Optional[int | str]:
        if device in (None, "", "None"):
            return None
        try:
            return int(device)
        except (TypeError, ValueError):
            return device

    def _configure_pytt_voice(self):
        try:
            voices = self.pytt.getProperty("voices")
        except Exception:
            return
        preferred_keywords = ["female", "zira", "aria", "jenny", "eva", "guy"]
        selected_id = None
        if voices:
            for voice in voices:
                desc = f"{voice.id} {voice.name}".lower()
                if any(keyword in desc for keyword in preferred_keywords):
                    selected_id = voice.id
                    break
            if selected_id is None:
                selected_id = voices[0].id
        if selected_id:
            try:
                self.pytt.setProperty("voice", selected_id)
            except Exception:
                pass
        try:
            self.pytt.setProperty("rate", 180)
        except Exception:
            pass

    def speak(self, text: str):
        if self.tts_engine == "piper" and self.piper_cmd:
            cmd, wav_path = self._build_piper_cmd()
            if not cmd or not wav_path:
                return
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            _, stderr = proc.communicate(input=text.encode())
            if proc.returncode == 0:
                self._play_wav(wav_path)
            else:
                console_msg = stderr.decode(errors="ignore").strip()
                if console_msg:
                    print(f"[Piper error] {console_msg}")
        elif self.pytt:
            self.pytt.say(text); self.pytt.runAndWait()

    def transcribe(self, seconds: float = 5.0, samplerate: int = 16000, source: str = "mic") -> str:
        text, wav_path = self._capture_and_transcribe(seconds, samplerate, source)
        if not text:
            return ""
        if source == "mic" and self.require_user_voice and wav_path:
            verified, _ = self._verify_audio(wav_path)
            if not verified:
                print("[Speech] Voice not recognized; ignoring transcription.")
                return ""
        return text

    def _capture_and_transcribe(self, seconds: float, samplerate: int, source: str) -> Tuple[str, Optional[Path]]:
        if not (self.whisper and sd):
            return "", None
        wav_path = self._record_audio(seconds, samplerate, source)
        if not wav_path:
            return "", None
        segments, _ = self.whisper.transcribe(str(wav_path), vad_filter=True)
        text = "".join([s.text for s in segments]).strip()
        return text, wav_path

    def _record_audio(self, seconds: float, samplerate: int, source: str) -> Optional[Path]:
        if not sd:
            return None
        device = None
        if source == "loopback":
            device = self.loopback_device
        elif source == "mic":
            device = self.mic_device
        audio = sd.rec(
            int(seconds * samplerate),
            samplerate=samplerate,
            channels=1,
            dtype="float32",
            device=device,
        )
        sd.wait()
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        audio = np.clip(audio, -1.0, 1.0)
        tmp = AUDIO_DIR / f"rec-{source}-{int(time.time())}.wav"
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(samplerate)
            wf.writeframes((audio.flatten() * 32767).astype(np.int16).tobytes())
        return tmp

    def start_continuous_listener(
        self,
        callback: Callable[[str, str, bool], None],
        window_s: float = 2.0,
        sources: Iterable[str] = ("mic",),
    ) -> bool:
        if not (self.whisper and sd):
            return False
        started = False
        for source in sources:
            if source == "loopback" and self.loopback_device is None:
                continue
            if source in self._listeners:
                continue
            stop = threading.Event()
            thread = threading.Thread(
                target=self._continuous_loop,
                args=(callback, stop, source, window_s),
                daemon=True,
            )
            self._listeners[source] = {"thread": thread, "stop": stop}
            thread.start()
            started = True
        return started

    def stop_continuous_listener(self, source: Optional[str] = None):
        targets = [source] if source else list(self._listeners.keys())
        for src in targets:
            info = self._listeners.pop(src, None)
            if not info:
                continue
            info["stop"].set()
            thread = info.get("thread")
            if thread and thread.is_alive():
                thread.join(timeout=0.5)

    def _continuous_loop(self, callback: Callable[[str, str, bool], None], stop: threading.Event, source: str, window_s: float):
        while not stop.is_set():
            text, wav_path = self._capture_and_transcribe(window_s, 16000, source)
            if text:
                verified = True
                if source == "mic" and self.require_user_voice and wav_path:
                    verified, score = self._verify_audio(wav_path)
                    if not verified:
                        print(f"[Speech] Ignoring voice (score={score:.2f}).")
                callback(text, source, verified)
            if stop.wait(0.1):
                break

    def should_respond(self, text: str, verified: bool = True) -> bool:
        if not text:
            return False
        if self.require_user_voice and not verified:
            return False
        if not self.wake_phrase:
            return True
        return self.wake_phrase in text.lower()

    def _load_voiceprints(self) -> dict[str, np.ndarray]:
        prints: dict[str, np.ndarray] = {}
        for npy in VOICEPRINT_DIR.glob("*.npy"):
            try:
                prints[npy.stem] = np.load(npy)
            except Exception:
                continue
        return prints

    def enroll_voiceprint(self, label: Optional[str] = None, seconds: float = 6.0) -> bool:
        label = (label or self.primary_label).strip()
        if not label:
            return False
        wav = self._record_audio(seconds, 16000, "mic")
        if not wav:
            print("[Speech] Unable to record for enrollment.")
            return False
        emb = self._compute_embedding(wav)
        if emb is None:
            print("[Speech] Speaker model unavailable; install speechbrain to enable verification.")
            return False
        out = VOICEPRINT_DIR / f"{label}.npy"
        np.save(out, emb)
        self.voiceprints[label] = emb
        print(f"[Speech] Saved voiceprint '{label}' -> {out}.")
        return True

    def _verify_audio(self, wav_path: Path) -> Tuple[bool, float]:
        if not self.require_user_voice:
            return True, 1.0
        if not self.voiceprints:
            if not self._warned_voiceprint:
                print("[Speech] Voice verification enabled but no voiceprints found. Use 'Enroll Voice' or disable verification; accepting all speech for now.")
                self._warned_voiceprint = True
            return True, 0.0
        emb = self._compute_embedding(wav_path)
        if emb is None:
            return True, 0.0
        best = max(self._cosine(emb, ref) for ref in self.voiceprints.values())
        return best >= self.voice_threshold, best

    def _compute_embedding(self, wav_path: Path) -> Optional[np.ndarray]:
        if not EncoderClassifier:
            return None
        if self._classifier is None:
            try:
                self._classifier = EncoderClassifier.from_hparams(
                    source="speechbrain/spkrec-ecapa-voxceleb",
                    savedir=str(MODELS_DIR / "spkrec"),
                )
            except Exception:
                self._classifier = None
                return None
        try:
            embedding = self._classifier.encode_batch(str(wav_path)).squeeze().detach().cpu().numpy()
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            return embedding
        except Exception:
            return None

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    def _build_piper_cmd(self):
        try:
            tokens = shlex.split(self.piper_cmd, posix=False)
        except ValueError:
            return [], None
        output_path = None
        for idx, tok in enumerate(tokens):
            if tok in {"-f", "--output_file"} and idx + 1 < len(tokens):
                output_path = Path(tokens[idx + 1].strip('"'))
                break
        if output_path is None:
            output_path = AUDIO_DIR / f"tts-{int(time.time()*1000)}.wav"
            tokens += ["-f", str(output_path)]
        return tokens, output_path

    def _play_wav(self, wav_path: Path):
        if not wav_path or not wav_path.exists() or not sd:
            return
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0
            audio *= self.volume_scale
            audio = np.clip(audio, -1.0, 1.0)
            sd.play(audio, wf.getframerate())
            sd.wait()
    def _init_whisper(self, model_name: str, prefer_device: str = "auto"):
        if not WhisperModel:
            return None
        def _load(device: str):
            if device == "cpu":
                os.environ["CT2_FORCE_CPU"] = "1"
            return WhisperModel(model_name, device=device, compute_type="int8")
        order = [prefer_device] if prefer_device == "cpu" else [prefer_device, "cpu"]
        last_error: Optional[Exception] = None
        for device in order:
            try:
                return _load(device)
            except Exception as exc:
                last_error = exc
                print(f"[Speech] Failed to load Whisper on {device}: {exc}")
        if last_error:
            print("[Speech] Unable to initialize Whisper; voice features disabled.")
        return None
