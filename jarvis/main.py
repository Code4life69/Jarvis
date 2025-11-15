from queue import Queue
from typing import Tuple
from rich.console import Console
from rich.prompt import Prompt
from rich.panel import Panel
from rich.markdown import Markdown
from .config import Config
from .core import Orchestrator
from .speech import Speech

console = Console()

def main():
    cfg = Config.from_args()
    orch = Orchestrator(cfg)
    speech = (
        Speech(
            cfg.stt_model_size,
            cfg.tts_engine,
            cfg.piper_cmd,
            mic_device=cfg.mic_device,
            loopback_device=cfg.loopback_device,
            wake_phrase=cfg.wake_phrase,
            require_user_voice=cfg.require_verified_voice,
            always_listen=cfg.always_listen,
            voice_threshold=cfg.voice_threshold,
            primary_label=cfg.voiceprint_label,
            force_cpu_audio=cfg.force_cpu_audio,
        )
        if cfg.voice_enabled
        else None
    )
    console.rule(f"[bold]{cfg.assistant_name} Local AI[/bold]")

    if cfg.voice_enabled and speech:
        if cfg.enroll_voice_label:
            console.print(f"[cyan]Enrolling voiceprint '{cfg.enroll_voice_label}'. Please speak naturally...[/cyan]")
            if speech.enroll_voiceprint(cfg.enroll_voice_label):
                console.print("[green]Voiceprint saved. Relaunch without --enroll_voice to chat.[/green]")
            else:
                console.print("[red]Voice enrollment failed.[/red]")
            return
        if cfg.always_listen:
            console.print("[green]Always-listen mode active. Say the wake phrase to get Jarvis' attention.[/green]")
            incoming: Queue[Tuple[str, str, bool]] = Queue()

            def on_transcript(text: str, source: str, verified: bool):
                incoming.put((text, source, verified))

            listen_sources = ["mic"]
            if speech.loopback_device is not None:
                listen_sources.append("loopback")
            started = speech.start_continuous_listener(on_transcript, sources=listen_sources)
            if not started:
                console.print("[red]Continuous listener failed to start; falling back to push-to-talk.[/red]")
            else:
                try:
                    while True:
                        heard, source, verified = incoming.get()
                        label = cfg.user_name if source == "mic" else f"{source}"
                        console.print(Panel(f"[bold]{label}[/bold]: {heard}"))
                        if source != "mic":
                            summary = orch.log_ambient_audio(heard)
                            if summary:
                                console.print(f"[dim]Ambient noted:[/] {summary}")
                            continue  # ambient context only for now
                        if cfg.require_verified_voice and not verified:
                            console.print("[yellow]Voice not recognized; ignoring command.[/yellow]")
                            continue
                        if not speech.should_respond(heard, verified=verified):
                            continue
                        reply = orch.turn(heard)
                        console.print(Markdown(reply))
                        speech.speak(reply)
                except KeyboardInterrupt:
                    speech.stop_continuous_listener()
                    console.print("\n[red]Stopped continuous listening.[/red]")
                    return

        console.print("[green]Voice mode: Press Ctrl+C to exit.[/green]")
        while True:
            said = speech.transcribe(3)
            if not said:
                continue
            console.print(Panel(f"[bold]{cfg.user_name}[/bold]: {said}"))
            reply = orch.turn(said)
            console.print(Markdown(reply))
            speech.speak(reply)
    else:
        while True:
            text = Prompt.ask(f"[bold]{cfg.user_name}[/bold]")
            if text.lower() in {"exit", "quit"}: break
            reply = orch.turn(text)
            console.print(Markdown(reply))
            if cfg.voice_enabled and speech: speech.speak(reply)

if __name__ == "__main__":
    main()
