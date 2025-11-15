import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict

import requests
import trafilatura
from duckduckgo_search import DDGS

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

def _safe_path(rel_path: str) -> Path:
    rel_path = (rel_path or "").strip()
    if not rel_path:
        raise ValueError("path is required")
    candidate = (WORKSPACE_ROOT / rel_path).resolve()
    if not str(candidate).startswith(str(WORKSPACE_ROOT)):
        raise ValueError("path escapes workspace")
    return candidate

def ddg_search(query: str, max_results: int = 5):
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append(r)
    return results

def web_fetch(url: str, max_chars: int = 8000):
    res = requests.get(url, timeout=10)
    content = trafilatura.extract(res.text) or ""
    return {"url": url, "content": content[:max_chars]}

def run_python(code: str, timeout_s: int = 10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        f.flush()
        try:
            proc = subprocess.run([sys.executable, f.name], capture_output=True, text=True, timeout=timeout_s)
            return {"stdout": proc.stdout, "stderr": proc.stderr}
        except subprocess.TimeoutExpired:
            return {"error": "Timeout"}

def read_workspace_file(path: str, max_chars: int = 8000) -> Dict[str, str | bool]:
    target = _safe_path(path)
    text = target.read_text(encoding="utf-8", errors="ignore")
    truncated = len(text) > max_chars
    snippet = text[:max_chars]
    return {"path": str(target.relative_to(WORKSPACE_ROOT)), "content": snippet, "truncated": truncated}

def write_workspace_file(path: str, content: str) -> Dict[str, str | int]:
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"path": str(target.relative_to(WORKSPACE_ROOT)), "written": len(content)}

def append_workspace_file(path: str, content: str) -> Dict[str, str | int]:
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(content)
    return {"path": str(target.relative_to(WORKSPACE_ROOT)), "appended": len(content)}
