# path: jarvis/core.py
"""
Core orchestrator wired to MemoryManager (3-tier memory).
- Preserves gap-fill and history behavior.
- Decides save_fact vs save_episode.
- Compact prompt shaping using top_k_mem.
"""

from __future__ import annotations
import json
import re
from typing import List, Dict, Any, Optional
from rich.console import Console

from .config import Config
from .llm import LLMClient
from .memory import MemoryManager

console = Console()

TOOL_SCHEMA = """Reply with ONE JSON object ONLY when invoking tools:
{"tool":"duckduckgo_search|web_fetch|python_run|save_note|recall|file_search","args":{...}}"""

def system_prompt(cfg: Config) -> str:
    return f"""
You are {cfg.assistant_name}, a local Windows-first AI with memory and tools.
- If user speech/text is messy, FIRST rewrite (gap-fill) to a clear instruction before reasoning.
- Use memory: facts first, recent episodes second.
- Use tools when helpful; be concise and accurate.

Tools:
- duckduckgo_search(query, max_results=8)
- web_fetch(url)
- python_run(code)
- save_note(text, tags)
- recall(query, top_k={cfg.top_k_mem})
- file_search(query, top_k={cfg.top_k_mem})

Rules:
- When calling a tool, output ONLY a JSON object.
- Otherwise, reply normally.
{TOOL_SCHEMA}
""".strip()

def parse_tool_call(text: str) -> Optional[tuple[str, Dict[str, Any]]]:
    t = text.strip()
    if t.startswith("{") and t.endswith("}"):
        try:
            obj = json.loads(t)
            tool = obj.get("tool")
            args = obj.get("args", {})
            if tool:
                return tool, args
        except Exception:
            return None
    return None

class Orchestrator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.llm = LLMClient(cfg.backend, cfg.endpoint, cfg.model)
        self.mem = MemoryManager.create(
            embed_model_name=getattr(self.cfg, "embed_model_name", "sentence-transformers/all-MiniLM-L6-v2"),
            episode_collection="jarvis_episodes",
            docs_collection="jarvis_files",
        )
        self.history: List[Dict[str, str]] = []

    def _add_hist(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > getattr(self.cfg, "max_history", 12):
            self.history = self.history[-self.cfg.max_history:]

    # ---------------- gap-fill ----------------
    def _gap_fill(self, raw_text: str, recent: str) -> str:
        sys = {"role": "system", "content": "You fix incomplete or unclear sentences into a concise, well-formed instruction without changing intent."}
        ctx = {"role": "system", "content": f"Recent snippets:\n{recent}\n---"}
        usr = {"role": "user", "content": f"Rewrite clearly: \"{raw_text}\""}
        out = self.llm.chat([sys, ctx, usr], temperature=0.2)
        return out.strip()

    # -------------- salience / fact extraction --------------
    def _maybe_extract_facts(self, user_text: str) -> List[tuple[str, str]]:
        facts: List[tuple[str, str]] = []
        t = user_text.strip()

        m = re.search(r"remember that (.+?)$", t, re.I)
        if m:
            fact = m.group(1).strip().rstrip(".")
            kv = re.search(r"^(?:my )?(.+?) is (.+)$", fact, re.I)
            if kv:
                facts.append((kv.group(1).strip(), kv.group(2).strip()))
            else:
                facts.append(("note", fact))
            return facts

        m2 = re.search(r"my name is (.+)$", t, re.I)
        if m2:
            facts.append(("name", m2.group(1).strip()))
        m3 = re.search(r"(?:my )?favorite (.+?) is (.+)$", t, re.I)
        if m3:
            facts.append((f"favorite {m3.group(1).strip()}", m3.group(2).strip()))
        return facts

    # ---------------- main turn ----------------
    def turn(self, user_text: str) -> str:
        # 1) Gap-fill
        recent = "\n".join([m["content"] for m in self.history[-3:]])
        cleaned = self._gap_fill(user_text, recent)

        # 2) Memory recall
        k = max(1, getattr(self.cfg, "top_k_mem", 6))
        mem_lines = self.mem.hybrid_recall(cleaned, want_docs=False, k_facts=min(3, k), k_eps=min(3, k))
        mem_block = "\n".join(mem_lines[:k])

        # 3) Compose messages
        msgs = [
            {"role": "system", "content": system_prompt(self.cfg)},
            {"role": "system", "content": f"Relevant memory:\n{mem_block}\n---"},
        ] + self.history + [{"role": "user", "content": cleaned}]

        # 4) Response (tool or direct)
        first = self.llm.chat(msgs, getattr(self.cfg, "temperature", 0.4))
        call = parse_tool_call(first)
        if call:
            tool, args = call
            tool_result = self._dispatch_tool(tool, args)
            self._add_hist("assistant", first)
            self._add_hist("tool", tool_result)
            msgs2 = msgs + [{"role": "assistant", "content": first}, {"role": "tool", "content": tool_result}]
            reply = self.llm.chat(msgs2, getattr(self.cfg, "temperature", 0.4))
        else:
            reply = first

        # 5) Persist memories
        for kf, vf in self._maybe_extract_facts(user_text):
            self.mem.save_fact(kf, vf)
        if self.mem.should_store_episode(user_text, reply):
            summary = self._summarize_turn_for_episode(cleaned, reply)
            self.mem.save_episode(summary, tags=["auto"])

        # 6) Update history
        self._add_hist("user", user_text)
        self._add_hist("assistant", reply)
        return reply

    # ---------------- summarize turn ----------------
    def _summarize_turn_for_episode(self, cleaned_user: str, assistant_reply: str) -> str:
        prompt = [
            {"role": "system", "content": "Summarize the interaction in <= 30 words capturing decisions, preferences, or tasks. No fluff."},
            {"role": "user", "content": f"User: {cleaned_user}\nAssistant: {assistant_reply}"}
        ]
        try:
            out = self.llm.chat(prompt, temperature=0.2).strip()
        except Exception:
            out = (cleaned_user[:60] + " ... " + assistant_reply[:60])[:160]
        return out

    # ---------------- tool dispatch ----------------
    def _dispatch_tool(self, tool: str, args: Dict[str, Any]) -> str:
        from .tools import ddg_search, web_fetch, run_python

        if tool == "duckduckgo_search":
            if not self.cfg.allow_internet:
                return json.dumps({"error": "offline"})
            q = args.get("query", "")
            k = int(args.get("max_results", 8))
            return json.dumps({"results": ddg_search(q, k)})

        if tool == "web_fetch":
            if not self.cfg.allow_internet:
                return json.dumps({"error": "offline"})
            url = args.get("url", "")
            try:
                data = web_fetch(url)
            except Exception as e:
                data = {"error": str(e), "url": url, "content": ""}
            return json.dumps(data)

        if tool == "python_run":
            code = args.get("code", "")
            return json.dumps(run_python(code, timeout_s=getattr(self.cfg, "python_timeout_s", 10)))

        if tool == "save_note":
            text = args.get("text", "")
            tags = args.get("tags", [])
            self.mem.save_episode(f"(note) {text}", tags or ["manual"])
            return json.dumps({"saved": True})

        if tool == "recall":
            q = args.get("query", "")
            top_k = int(args.get("top_k", getattr(self.cfg, "top_k_mem", 6)))
            lines = self.mem.hybrid_recall(q, want_docs=False, k_facts=min(3, top_k), k_eps=min(3, top_k))
            return json.dumps({"context": lines})

        if tool == "file_search":
            q = args.get("query", "")
            top_k = int(args.get("top_k", getattr(self.cfg, "top_k_mem", 6)))
            pairs = self.mem.recall_docs(q, top_k)
            return json.dumps([{"text": t, "meta": m} for t, m in pairs])

        return json.dumps({"error": f"unknown_tool:{tool}"})
