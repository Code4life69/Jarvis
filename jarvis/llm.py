import os, json, requests
from typing import List, Dict

class LLMClient:
    def __init__(self, backend: str, endpoint: str, model: str):
        if not endpoint:
            endpoint = "http://localhost:11434/v1" if backend == "ollama" else "http://localhost:1234/v1"
        self.base = endpoint.rstrip("/")
        self.model = model
        self.session = requests.Session()
        self.api_key = os.getenv("OPENAI_API_KEY", "none")

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.4) -> str:
        payload = {"model": self.model, "messages": messages, "temperature": temperature}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        res = self.session.post(f"{self.base}/chat/completions", headers=headers, data=json.dumps(payload), timeout=120)
        res.raise_for_status()
        return res.json()["choices"][0]["message"]["content"]
