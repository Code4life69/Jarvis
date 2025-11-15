# Windows one-shot installer
$ErrorActionPreference = "Stop"
Write-Host "==> Creating venv" -ForegroundColor Green
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
Write-Host "==> Installing Python deps" -ForegroundColor Green
.\.venv\Scripts\pip.exe install -r requirements.txt
Write-Host "==> Done."
Write-Host "`nNext steps:"
Write-Host " - Install Ollama (https://ollama.com/download)."
Write-Host " - (Optional) Install Piper TTS (https://github.com/rhasspy/piper)."
Write-Host " - Configure .env or pass CLI args."
Write-Host "`nRun: .\\.venv\\Scripts\\python.exe -m jarvis.main --voice --backend ollama --model llama3.1:8b"
