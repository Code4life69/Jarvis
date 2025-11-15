# path: jarvis/core.py
"""
Core orchestrator wired to MemoryManager (3-tier memory).
- Preserves gap-fill and history behavior.
- Decides save_fact vs save_episode.
- Compact prompt shaping using top_k_mem.
"""

from __future__ import annotations
import json
import threading
import re
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from urllib.parse import quote_plus

import requests

from .config import Config
from .llm import LLMClient
from .memory import MemoryManager, migrate_legacy_collection_to_new_layout

TOOL_SCHEMA = """Reply with ONE JSON object ONLY when invoking tools:
{"tool":"duckduckgo_search|web_fetch|python_run|save_note|recall|file_search|read_file|write_file|append_file","args":{...}}"""

def system_prompt(cfg: Config, reward_hint: str = "", reward_tone: str = "") -> str:
    reward_line = f"\nReward context: {reward_hint}" if reward_hint else ""
    tone_line = f"\nTone guidance: {reward_tone}" if reward_tone else ""
    return f"""
You are {cfg.assistant_name}, a local Windows-first AI with memory and tools.
- If user speech/text is messy, FIRST rewrite (gap-fill) to a clear instruction before reasoning.
- Use memory: facts first, recent episodes second.
- Use tools when helpful; be concise and accurate.
- Keep replies to two short sentences unless the user explicitly asks for detail.
- Do not add suggestions or extra options unless the user requests them.

Tools:
- duckduckgo_search(query, max_results=8)
- web_fetch(url)
- python_run(code)
- save_note(text, tags)
- recall(query, top_k={cfg.top_k_mem})
- file_search(query, top_k={cfg.top_k_mem})
- read_file(path)
- write_file(path, content)
- append_file(path, content)

Rules:
- When calling a tool, output ONLY a JSON object.
- Otherwise, reply normally.
{TOOL_SCHEMA}{reward_line}{tone_line}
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
            collection_base=getattr(self.cfg, "collection", None),
            episode_collection=getattr(self.cfg, "episode_collection", None),
            docs_collection=getattr(self.cfg, "docs_collection", None),
        )
        self.history: List[Dict[str, str]] = []
        self.log_path = self._init_log()
        self.awaiting_location = False
        self._trace: List[Dict[str, str]] = []
        self._trace_lock = threading.Lock()
        self._ambient_buffer = deque(maxlen=5)
        self._maybe_run_migration()

    def _add_hist(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        self._log(role, content)
        if len(self.history) > getattr(self.cfg, "max_history", 12):
            self.history = self.history[-self.cfg.max_history:]

    def _init_log(self) -> Path:
        logs_dir = Path(__file__).resolve().parent.parent / "data" / "conversations"
        logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_file = logs_dir / f"session-{stamp}.log"
        log_file.write_text(f"# Jarvis conversation log started {datetime.now().isoformat()}\n", encoding="utf-8")
        return log_file

    def _log(self, role: str, content: str) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{datetime.now().isoformat()}] {role.upper()}: {content}\n")

    # ---------------- trace helpers ----------------
    def _reset_trace(self):
        with self._trace_lock:
            self._trace = []

    def _trace_add(self, stage: str, detail: str):
        entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "stage": stage,
            "detail": detail,
        }
        with self._trace_lock:
            self._trace.append(entry)

    def get_trace(self) -> List[Dict[str, str]]:
        with self._trace_lock:
            return list(self._trace)

    def _maybe_run_migration(self):
        legacy = getattr(self.cfg, "collection", None)
        if not legacy:
            return
        stats = migrate_legacy_collection_to_new_layout(
            legacy_collection_name=legacy,
            episode_collection=getattr(self.cfg, "episode_collection", "jarvis_episodes"),
            docs_collection=getattr(self.cfg, "docs_collection", "jarvis_files"),
            embed_model_name=getattr(self.cfg, "embed_model_name", "sentence-transformers/all-MiniLM-L6-v2"),
        )
        if stats.get("legacy_found"):
            self._trace_add("migration", f"Migrated {stats['legacy_found']} items from {legacy}.")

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
        self._reset_trace()
        self._trace_add("input", f"Raw user text: {user_text}")
        lowered = user_text.lower().strip()
        reward_delta = self._detect_reward_signal(lowered, user_text)
        if reward_delta:
            self.mem.log_reward(reward_delta, user_text)
            self._trace_add("reward", f"Logged reward delta {reward_delta:+}")
            self._add_hist("user", user_text)
            ack = "Thanks for the encouragement!" if reward_delta > 0 else "I appreciate the candid feedback and will adjust."
            self._add_hist("assistant", ack)
            return ack

        location_reply = self._handle_pending_location(user_text)
        if location_reply:
            self._trace_add("location", f"Resolved pending location: {location_reply}")
            self._add_hist("user", user_text)
            self._add_hist("assistant", location_reply)
            return location_reply

        if self._is_simple_greeting(lowered):
            reply = f"Hey {self.cfg.user_name}, I'm listening."
            self._trace_add("direct", "Handled greeting without LLM.")
            self._add_hist("user", user_text)
            self._add_hist("assistant", reply)
            return reply

        direct = self._maybe_direct_response(user_text, lowered)
        if direct:
            self._trace_add("direct", f"Handled direct intent -> {direct}")
            self._add_hist("user", user_text)
            self._add_hist("assistant", direct)
            return direct

        if any(phrase in lowered for phrase in ("what is my name", "do you know my name", "what do you call me")):
            name = self.mem.get_fact("name")
            reply = f"You told me your name is {name}." if name else "You haven't told me your name yet."
            self._trace_add("direct", "Answered stored-name question.")
            self._add_hist("user", user_text)
            self._add_hist("assistant", reply)
            return reply

        if "your name" in lowered or lowered.startswith("who are you"):
            reply = f"My name is {self.cfg.assistant_name}."
            self._trace_add("direct", "Answered own-name question.")
            self._add_hist("user", user_text)
            self._add_hist("assistant", reply)
            return reply

        # 1) Gap-fill
        recent = "\n".join([m["content"] for m in self.history[-3:]])
        cleaned = self._gap_fill(user_text, recent)
        self._trace_add("gap_fill", f"Cleaned instruction: {cleaned}")

        # 2) Memory recall
        k = max(1, getattr(self.cfg, "top_k_mem", 6))
        mem_lines = self.mem.hybrid_recall(cleaned, want_docs=False, k_facts=min(3, k), k_eps=min(3, k))
        mem_block = "\n".join(mem_lines[:k])
        self._trace_add("memory", f"Retrieved {len(mem_lines)} memory lines.")
        reward_info = self.mem.reward_snapshot()
        reward_hint = self._reward_hint_text(reward_info)
        reward_guidance = self._reward_personality_guidance(reward_info)
        if reward_hint:
            self._trace_add("reward_state", reward_hint)

        # 3) Compose messages
        msgs = [
            {"role": "system", "content": system_prompt(self.cfg, reward_hint, reward_guidance)},
            {"role": "system", "content": f"Relevant memory:\n{mem_block}\n---"},
        ] + self.history + [{"role": "user", "content": cleaned}]
        if self._ambient_buffer:
            ambient_notes = "\n".join(self._ambient_buffer)
            msgs.insert(1, {"role": "system", "content": f"Ambient context:\n{ambient_notes}\n---"})
        self._trace_add("prompt", f"History length {len(self.history)}. Asking LLM.")

        # 4) Response (tool or direct)
        first = self.llm.chat(msgs, getattr(self.cfg, "temperature", 0.4))
        call = parse_tool_call(first)
        if call:
            tool, args = call
            self._trace_add("tool_call", f"Model requested {tool} with args {args}.")
            tool_result = self._dispatch_tool(tool, args)
            self._add_hist("assistant", self._strip_tool_payload(first))
            self._add_hist("tool", tool_result)
            self._trace_add("tool_result", f"{tool} returned {tool_result[:120]}...")
            msgs2 = msgs + [{"role": "assistant", "content": first}, {"role": "tool", "content": tool_result}]
            reply = self.llm.chat(msgs2, getattr(self.cfg, "temperature", 0.4))
        else:
            reply = first
        self._trace_add("response", f"Assistant reply: {reply}")
        display_reply = self._strip_tool_payload(reply)
        if not display_reply:
            display_reply = reply

        # 5) Persist memories
        for kf, vf in self._maybe_extract_facts(user_text):
            self.mem.save_fact(kf, vf)
            self._trace_add("memory_save", f"Saved fact {kf} -> {vf}")
        if self.mem.should_store_episode(user_text, reply):
            summary = self._summarize_turn_for_episode(cleaned, reply)
            self.mem.save_episode(summary, tags=["auto"])
            self._trace_add("memory_save", f"Stored episode: {summary}")

        # 6) Update history
        self._add_hist("user", user_text)
        self._add_hist("assistant", display_reply)
        return display_reply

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

    # ---------------- direct handlers ----------------
    @staticmethod
    def _declines_weather(text: str) -> bool:
        phrases = [
            "don't need",
            "dont need",
            "don't want",
            "dont want",
            "not right now",
            "no weather",
            "maybe later",
            "not now",
            "no thanks",
        ]
        lower = text.lower()
        return any(p in lower for p in phrases)

    def _maybe_direct_response(self, original_text: str, lowered: str) -> Optional[str]:
        wants_weather = ("weather" in lowered or "forecast" in lowered)
        if wants_weather and getattr(self.cfg, "allow_internet", True):
            if self._declines_weather(lowered):
                self.awaiting_location = False
                return "Understood—I'll skip the weather for now."
            location = self.mem.get_fact("location")
            if location:
                try:
                    return self._fetch_weather(location)
                except Exception:
                    return "I'm not able to reach the weather service right now."
            if not self.awaiting_location:
                self.awaiting_location = True
                return "Tell me your city or zip code so I can grab the local weather."
            return "I'm still waiting for your city or zip to pull the local weather."
        return None

    def _fetch_weather(self, location: str) -> str:
        encoded = quote_plus(location)
        resp = requests.get(f"https://wttr.in/{encoded}?format=j1", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        current = data["current_condition"][0]
        area = data["nearest_area"][0]
        area_name = area["areaName"][0]["value"]
        region = area["region"][0]["value"]
        desc = current["weatherDesc"][0]["value"].lower()
        temp_c = current["temp_C"]
        temp_f = current["temp_F"]
        feels_c = current["FeelsLikeC"]
        feels_f = current["FeelsLikeF"]
        humidity = current["humidity"]
        return (
            f"In {area_name}, {region} it is {temp_c}°C/{temp_f}°F (feels {feels_c}°C/{feels_f}°F) "
            f"with {desc}. Humidity {humidity}%. Data from wttr.in."
        )

    def _handle_pending_location(self, user_text: str) -> Optional[str]:
        if not self.awaiting_location:
            return None
        cleaned = user_text.strip()
        if not cleaned:
            return "I still need your city or zip to fetch the weather."
        if self._declines_weather(cleaned.lower()):
            self.awaiting_location = False
            return "No problem—we can check the weather later."
        self.awaiting_location = False
        self.mem.save_fact("location", cleaned)
        try:
            report = self._fetch_weather(cleaned)
            return f"Thanks! {report}"
        except Exception:
            return f"Thanks! I'll remember {cleaned}, but I couldn't reach the weather service right now."
    # ---------------- rewards ----------------
    def _reward_hint_text(self, info: Optional[Dict[str, float]] = None) -> str:
        if info is None:
            info = self.mem.reward_snapshot()
        if not info or not info.get("count"):
            return ""
        total = info.get("total", 0.0)
        count = int(info.get("count", 0))
        tone = "encouraging" if total >= 0 else "needs improvement"
        return f"Reward score {total:+.1f} across {count} notes ({tone})."

    def _reward_personality_guidance(self, info: Optional[Dict[str, float]] = None) -> str:
        if info is None or not info.get("count"):
            return ""
        total = info.get("total", 0.0)
        if total >= 2:
            return "User is happy with your help. Be proactive, upbeat, and offer initiative while staying concise."
        if total <= -1:
            return "Recent feedback was negative. Slow down, double-check facts, apologize when unsure, and ask clarifying questions before acting."
        return "Maintain a calm, friendly tone and verify key steps."

    def _detect_reward_signal(self, lowered: str, raw: str) -> int:
        if len(raw) > 120:
            return 0
        positives = (
            "good job",
            "thank you",
            "thanks a lot",
            "great work",
            "nice work",
            "well done",
        )
        negatives = (
            "bad job",
            "not helpful",
            "that sucked",
            "that was terrible",
            "you failed",
            "do better",
        )
        for phrase in positives:
            if phrase in lowered:
                return 1
        for phrase in negatives:
            if phrase in lowered:
                return -1
        return 0

    # ---------------- ambient capture ----------------
    def log_ambient_audio(self, transcript: str) -> Optional[str]:
        cleaned = (transcript or "").strip()
        if not cleaned:
            return None
        prompt = [
            {
                "role": "system",
                "content": "Summarize overheard audio in <=25 words focusing on actionable info or speaker intent.",
            },
            {"role": "user", "content": cleaned},
        ]
        try:
            summary = self.llm.chat(prompt, temperature=0.2).strip()
        except Exception:
            summary = cleaned[:160]
        note = f"(ambient) {summary}"
        self.mem.save_episode(note, tags=["ambient"])
        self._trace_add("ambient", f"Captured ambient note: {summary}")
        self._ambient_buffer.append(summary)
        return summary

    @staticmethod
    def _strip_tool_payload(text: str) -> str:
        stripped = text.rstrip()
        if not stripped.endswith("}"):
            return text
        marker = stripped.rfind('{"tool"')
        if marker == -1:
            return text
        payload = stripped[marker:]
        try:
            json.loads(payload)
        except Exception:
            return text
        return stripped[:marker].rstrip()

    @staticmethod
    def _is_simple_greeting(lowered: str) -> bool:
        greetings = {"hi", "hey", "hello", "yo", "sup"}
        tokens = lowered.replace("!", "").split()
        if not tokens:
            return False
        if tokens[0] in greetings:
            if len(tokens) == 1:
                return True
            if len(tokens) == 2 and tokens[1] in {"jarvis", "there"}:
                return True
        return False

    # ---------------- tool dispatch ----------------
    def _dispatch_tool(self, tool: str, args: Dict[str, Any]) -> str:
        from .tools import (
            ddg_search,
            web_fetch,
            run_python,
            read_workspace_file,
            write_workspace_file,
            append_workspace_file,
        )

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

        if tool == "read_file":
            path = args.get("path", "")
            max_chars = int(args.get("max_chars", 8000))
            try:
                return json.dumps(read_workspace_file(path, max_chars))
            except Exception as exc:
                return json.dumps({"error": str(exc)})

        if tool == "write_file":
            path = args.get("path", "")
            content = args.get("content", "")
            try:
                return json.dumps(write_workspace_file(path, content))
            except Exception as exc:
                return json.dumps({"error": str(exc)})

        if tool == "append_file":
            path = args.get("path", "")
            content = args.get("content", "")
            try:
                return json.dumps(append_workspace_file(path, content))
            except Exception as exc:
                return json.dumps({"error": str(exc)})

        return json.dumps({"error": f"unknown_tool:{tool}"})
