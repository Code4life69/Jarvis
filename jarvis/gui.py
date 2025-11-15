from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QTextEdit,
    QLineEdit, QPushButton, QLabel
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer
import sys, threading
from queue import Queue, Empty

from .config import Config
from .core import Orchestrator
from .speech import Speech

class WorkerThread(QThread):
    reply_ready = Signal(str)
    def __init__(self, orch, text):
        super().__init__()
        self.orch = orch
        self.text = text
    def run(self):
        reply = self.orch.turn(self.text)
        self.reply_ready.emit(reply)

class JarvisGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.cfg = Config.from_args()
        self.orch = Orchestrator(self.cfg)
        self.speech = (
            Speech(
                self.cfg.stt_model_size,
                self.cfg.tts_engine,
                self.cfg.piper_cmd,
                mic_device=self.cfg.mic_device,
                loopback_device=self.cfg.loopback_device,
                wake_phrase=self.cfg.wake_phrase,
                require_user_voice=self.cfg.require_verified_voice,
                always_listen=self.cfg.always_listen,
                voice_threshold=self.cfg.voice_threshold,
                primary_label=self.cfg.voiceprint_label,
                force_cpu_audio=self.cfg.force_cpu_audio,
            )
            if self.cfg.voice_enabled
            else None
        )
        self._workers = set()
        self._listener_queue: Queue = Queue()
        self._listener_timer = QTimer(self)
        self._listener_timer.setInterval(200)
        self._listener_timer.timeout.connect(self._drain_listener_queue)
        self._listening = False
        self.setWindowTitle(f"{self.cfg.assistant_name} AI Assistant")
        self.resize(800, 600)
        self._setup_ui()
        if self.cfg.voice_enabled and self.speech and self.cfg.always_listen:
            self._on_start_listening()

    def _setup_ui(self):
        layout = QVBoxLayout()

        self.chat = QTextEdit()
        self.chat.setReadOnly(True)
        layout.addWidget(QLabel("Conversation"))
        layout.addWidget(self.chat)

        self.thoughts = QTextEdit()
        self.thoughts.setReadOnly(True)
        self.thoughts.setPlaceholderText("Thought trace will appear here after each reply.")
        layout.addWidget(QLabel("Thinking Trace"))
        layout.addWidget(self.thoughts)

        self.input = QLineEdit()
        self.input.setPlaceholderText("Type a message or press '🎤' to talk...")
        send_btn = QPushButton("Send")
        send_btn.clicked.connect(self._on_send)

        voice_btn = QPushButton("🎤")
        voice_btn.clicked.connect(self._on_voice)

        bottom = QHBoxLayout()
        bottom.addWidget(self.input)
        bottom.addWidget(send_btn)
        bottom.addWidget(voice_btn)
        layout.addLayout(bottom)

        control_row = QHBoxLayout()
        self.start_listen_btn = QPushButton("Start Listening")
        self.start_listen_btn.clicked.connect(self._on_start_listening)
        self.stop_listen_btn = QPushButton("Stop Listening")
        self.stop_listen_btn.clicked.connect(self._on_stop_listening)
        self.enroll_btn = QPushButton("Enroll Voice")
        self.enroll_btn.clicked.connect(self._on_enroll_voice)
        control_row.addWidget(self.start_listen_btn)
        control_row.addWidget(self.stop_listen_btn)
        control_row.addWidget(self.enroll_btn)
        layout.addLayout(control_row)

        self.status = QLabel("Ready.")
        layout.addWidget(self.status)
        self.reward_label = QLabel("Rewards: none")
        self.ambient_label = QLabel("Ambient: none")
        layout.addWidget(self.reward_label)
        layout.addWidget(self.ambient_label)

        self.setLayout(layout)

    def _on_send(self):
        text = self.input.text().strip()
        if not text:
            return
        self.chat.append(f"<b>You:</b> {text}")
        self.input.clear()
        self.status.setText("Thinking...")
        worker = WorkerThread(self.orch, text)
        worker.reply_ready.connect(self._on_reply)
        worker.finished.connect(lambda w=worker: self._workers.discard(w))
        self._workers.add(worker)
        worker.start()

    def _on_voice(self):
        if not self.speech:
            self.status.setText("Voice not configured.")
            return
        self.status.setText("Listening...")
        threading.Thread(target=self._record_voice).start()

    def _record_voice(self):
        said = self.speech.transcribe(3.0)
        if said:
            self.chat.append(f"<b>You (voice):</b> {said}")
            self.status.setText("Thinking...")
            reply = self.orch.turn(said)
            self._on_reply(reply)
        else:
            self.status.setText("No voice detected.")

    def _on_reply(self, text):
        self.chat.append(f"<b>{self.cfg.assistant_name}:</b> {text}")
        self.chat.append("")
        self.status.setText("Ready.")
        if self.cfg.voice_enabled and self.speech:
            threading.Thread(target=self.speech.speak, args=(text,)).start()
        self._refresh_thoughts()
        self._refresh_rewards()

    def _refresh_thoughts(self):
        trace = self.orch.get_trace()
        if not trace:
            self.thoughts.setPlainText("No recent trace.")
            return
        lines = []
        for entry in trace:
            ts = entry.get("time", "--")
            stage = entry.get("stage", "stage")
            detail = entry.get("detail", "")
            lines.append(f"[{ts}] {stage}: {detail}")
        self.thoughts.setPlainText("\n".join(lines))

    def _refresh_rewards(self):
        info = self.orch.mem.reward_snapshot()
        if info and info.get("count"):
            total = info.get("total", 0.0)
            count = int(info.get("count", 0))
            self.reward_label.setText(f"Rewards: {total:+.1f} ({count} notes)")
        else:
            self.reward_label.setText("Rewards: none")

    def _on_start_listening(self):
        if not (self.cfg.voice_enabled and self.speech):
            self.status.setText("Voice not configured.")
            return
        if self._listening:
            self.status.setText("Already listening.")
            return
        sources = ["mic"]
        if self.speech.loopback_device is not None:
            sources.append("loopback")

        def callback(text: str, source: str, verified: bool):
            self._listener_queue.put((text, source, verified))

        started = self.speech.start_continuous_listener(callback, sources=sources)
        if not started:
            self.status.setText("Unable to start listener.")
            return
        self._listening = True
        self._listener_timer.start()
        self.status.setText("Listening (auto).")

    def _on_stop_listening(self):
        if self._listening and self.speech:
            self.speech.stop_continuous_listener()
        self._listening = False
        self._listener_timer.stop()
        self.status.setText("Listening stopped.")

    def _on_enroll_voice(self):
        if not (self.cfg.voice_enabled and self.speech):
            self.status.setText("Voice not configured.")
            return
        self.status.setText("Speak naturally to enroll...")
        threading.Thread(target=self._enroll_voice_thread, daemon=True).start()

    def _enroll_voice_thread(self):
        ok = self.speech.enroll_voiceprint(self.cfg.voiceprint_label or "primary")
        self.status.setText("Voice enrolled." if ok else "Voice enrollment failed.")

    def _drain_listener_queue(self):
        updated = False
        while True:
            try:
                text, source, verified = self._listener_queue.get_nowait()
            except Empty:
                break
            updated = True
            label = self.cfg.user_name if source == "mic" else source
            self.chat.append(f"<b>{label}:</b> {text}")
            if source != "mic":
                summary = self.orch.log_ambient_audio(text)
                if summary:
                    self.ambient_label.setText(f"Ambient: {summary}")
                continue
            if self.cfg.require_verified_voice and not verified:
                self.chat.append("<i>Voice not recognized; ignored.</i>")
                continue
            if not self.speech.should_respond(text, verified=verified):
                continue
            self.status.setText("Thinking (voice)...")
            reply = self.orch.turn(text)
            self._on_reply(reply)
        if updated:
            self._refresh_thoughts()

def main():
    app = QApplication(sys.argv)
    gui = JarvisGUI()
    gui.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
