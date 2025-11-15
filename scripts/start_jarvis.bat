@echo off
cd %~dp0\..
call .venv\Scripts\activate
python -m jarvis.gui --backend ollama --model llama3.1:8b --voice --force_cpu_audio --stt_model small.en --tts pyttsx3
