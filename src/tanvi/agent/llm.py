import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional
from tanvi.utils.logger import get_logger

try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

logger = get_logger("LLM")
from tanvi.paths import PROJECT_ROOT  # noqa: E402  (single anchor)


def build_builtin_orchestrator_tools() -> List[Dict[str, Any]]:
    """Meta/cognitive tools handled directly by Orchestrator alongside ActionRegistry tools."""
    return [
        {
            "name": "web_search",
            "description": "Searches live web and news results to answer factual or current questions.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query string"}},
                "required": ["query"],
            },
        },
        {
            "name": "capture_screen",
            "description": "Captures a fresh screenshot of the user's desktop to inspect visual UI elements or text.",
            "parameters": {
                "type": "object",
                "properties": {"focus": {"type": "string", "description": "What to look for on screen"}},
                "required": ["focus"],
            },
        },
        {
            "name": "save_memory",
            "description": "Saves a personal preference, fact, or instruction permanently into long-term vector memory.",
            "parameters": {
                "type": "object",
                "properties": {"fact": {"type": "string", "description": "Concise fact to remember"}},
                "required": ["fact"],
            },
        },
        {
            "name": "forget_memory",
            "description": "Removes an outdated or unwanted personal fact from long-term memory.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Topic or fact to forget"}},
                "required": ["query"],
            },
        },
        {
            "name": "start_task",
            "description": (
                "Hands a multi-step goal to T.A.N.V.I.'s background task engine, which plans it, uses every tool "
                "needed, asks the user for approvals, verifies the result and reports back. Use it for requests "
                "that cover many files or several steps: finding/sorting/summarizing documents by their content, "
                "totals from receipts, deadlines from forms, organizing folders, multi-app workflows."
            ),
            "parameters": {
                "type": "object",
                "properties": {"goal": {"type": "string", "description": "The user's goal in their own words, with every detail they gave"}},
                "required": ["goal"],
            },
        },
        {
            "name": "task_control",
            "description": "Controls the running background task: update (the user changed or added to it), status, findings, pause, resume or cancel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "update | status | findings | pause | resume | cancel"},
                    "detail": {"type": "string", "description": "For update: the user's words"},
                },
                "required": ["command"],
            },
        },
        {
            "name": "set_speech_speed",
            "description": "Adjusts T.A.N.V.I.'s voice speaking speed ('faster', 'slower', 'normal', or multiplier like '1.25').",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string", "description": "Speed adjustment or multiplier"}},
                "required": ["value"],
            },
        },
    ]


class LLMClient:
    def __init__(
        self,
        model_name: str,
        system_prompt: str,
        options: dict = None,
        provider: str = "gemini",
        api_key: str = "",
        fallback_model: str = "qwen2.5:3b",
        persist_chat_history: bool = True,
        chat_history_retention_days: int = 30,
    ):
        self.provider = provider.lower()
        self.model = model_name
        self.system_prompt = system_prompt
        self.options = options or {}
        self.api_key = api_key
        self.fallback_model = fallback_model
        self.persist_chat_history = persist_chat_history
        self.chat_history_retention_days = max(0, int(chat_history_retention_days))

        self.history = []
        self.last_tool_calls: List[Dict[str, Any]] = []
        self.reset_conversation()
        self._prune_persistent_log()

        self.gemini_client = None
        if self.provider == "gemini":
            if not self.api_key:
                logger.warning("No Gemini API key provided. Falling back to Ollama.")
                self.provider = "ollama"
            elif not HAS_GENAI:
                logger.warning("google-genai package not installed. Falling back to Ollama.")
                self.provider = "ollama"
            else:
                try:
                    self.gemini_client = genai.Client(api_key=self.api_key)
                    logger.info(f"Gemini Cloud AI initialized (Model: {self.model}).")
                except Exception as e:
                    logger.error(f"Failed to initialize Gemini client: {e}. Falling back to Ollama.")
                    self.provider = "ollama"
            if self.provider == "ollama" and self.fallback_model:
                self.model = self.fallback_model

        if self.provider == "ollama":
            logger.info(f"Ollama Local LLM initialized (Model: {self.model}).")

    def reset_conversation(self):
        self.history = [{"role": "system", "content": self.system_prompt}]
        logger.info("Conversation history reset.")

    def _persistent_log_path(self) -> Path:
        return PROJECT_ROOT / "data" / "chat_history.jsonl"

    def _prune_persistent_log(self):
        """Enforces chat_history_retention_days on data/chat_history.jsonl."""
        log_path = self._persistent_log_path()
        if not log_path.exists():
            return
        if not self.persist_chat_history or self.chat_history_retention_days == 0:
            return
        try:
            cutoff = datetime.datetime.now() - datetime.timedelta(days=self.chat_history_retention_days)
            kept_lines = []
            changed = False
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        ts = datetime.datetime.fromisoformat(obj.get("timestamp", ""))
                        if ts >= cutoff:
                            kept_lines.append(line)
                        else:
                            changed = True
                    except Exception:
                        kept_lines.append(line)
            if changed:
                with open(log_path, "w", encoding="utf-8") as f:
                    f.writelines(kept_lines)
        except Exception as e:
            logger.debug(f"Chat history retention prune skipped: {e}")

    def _save_to_persistent_log(self, role: str, content: str):
        if not self.persist_chat_history:
            return
        try:
            log_path = self._persistent_log_path()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "timestamp": datetime.datetime.now().isoformat(),
                "role": role,
                "content": content,
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.debug(f"Failed to write persistent chat history: {e}")

    def chat_stream(
        self,
        user_text: Optional[str],
        image_bytes: bytes = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Generator[str, None, None]:
        """
        Streams response tokens from the active LLM provider.
        When `user_text` is None (after structured tool responses were recorded), continues directly.
        """
        self.last_tool_calls = []
        self.last_gemini_parts = []
        if user_text is not None:
            self._save_to_persistent_log("user", user_text)
            msg_entry: Dict[str, Any] = {"role": "user", "content": user_text}
            from tanvi.utils.logger import redact_sensitive_text
            if image_bytes:
                msg_entry["image_bytes"] = image_bytes
                logger.info(
                    f"User turn: {redact_sensitive_text(user_text, 'prompt')} "
                    f"[Attached Screen Image: {len(image_bytes)/1024:.1f} KB]"
                )
            else:
                logger.info(f"User turn: {redact_sensitive_text(user_text, 'prompt')}")
            self.history.append(msg_entry)

        if self.provider == "gemini":
            yield from self._chat_stream_gemini(tools=tools)
        else:
            yield from self._chat_stream_ollama(model_override=self.model, tools=tools)

    def record_tool_results(self, tool_results: List[Dict[str, Any]]):
        """Appends structured function/tool response messages to history (never fake System Note text)."""
        if not tool_results:
            return
        formatted = []
        for tr in tool_results:
            item: Dict[str, Any] = {"name": str(tr["name"]), "output": str(tr.get("output", ""))}
            if tr.get("id") is not None:
                item["id"] = str(tr["id"])
            if tr.get("image_bytes"):
                item["image_bytes"] = tr["image_bytes"]
            formatted.append(item)
        self.history.append({
            "role": "tool",
            "content": "",
            "tool_responses": formatted,
        })

    @staticmethod
    def _to_gemini_tools(tools: Optional[List[Dict[str, Any]]]):
        if not tools or not HAS_GENAI:
            return None
        declarations = []
        for t in tools:
            declarations.append(
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t.get("description", ""),
                    parameters=t.get("parameters"),
                )
            )
        return [types.Tool(function_declarations=declarations)]

    @staticmethod
    def _to_ollama_tools(tools: Optional[List[Dict[str, Any]]]):
        if not tools:
            return None
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
        ]

    def _build_gemini_contents(self):
        contents = []
        for msg in self.history[1:]:
            if msg["role"] == "tool" and msg.get("tool_responses"):
                fn_parts = []
                for tr in msg["tool_responses"]:
                    fr_parts = (
                        [types.FunctionResponsePart.from_bytes(data=tr["image_bytes"], mime_type="image/jpeg")]
                        if tr.get("image_bytes")
                        else None
                    )
                    fn_parts.append(
                        types.Part.from_function_response(
                            name=tr["name"],
                            response={"result": tr.get("output", "")},
                            parts=fr_parts,
                        )
                    )
                contents.append(types.Content(role="user", parts=fn_parts))
                continue

            role = "model" if msg["role"] == "assistant" else "user"
            if msg.get("gemini_parts"):
                contents.append(types.Content(role=role, parts=list(msg["gemini_parts"])))
                continue

            parts = []
            if msg.get("image_bytes"):
                parts.append(types.Part.from_bytes(data=msg["image_bytes"], mime_type="image/jpeg"))
            content_text = msg.get("content") or ""
            if content_text:
                parts.append(types.Part.from_text(text=content_text))
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    parts.append(types.Part.from_function_call(name=tc["name"], args=tc.get("args") or {}))
            if parts:
                contents.append(types.Content(role=role, parts=parts))
        return contents

    def _build_ollama_messages(self):
        msgs = []
        for m in self.history:
            if m["role"] == "tool" and m.get("tool_responses"):
                for tr in m["tool_responses"]:
                    msgs.append({
                        "role": "tool",
                        "content": json.dumps({"name": tr["name"], "result": tr.get("output", "")}, ensure_ascii=False),
                    })
                continue
            entry: Dict[str, Any] = {"role": m["role"], "content": m.get("content", "")}
            if m.get("tool_calls"):
                entry["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc.get("args") or {}},
                    }
                    for tc in m["tool_calls"]
                ]
            msgs.append(entry)
        return msgs

    def _chat_stream_gemini(self, tools: Optional[List[Dict[str, Any]]] = None) -> Generator[str, None, None]:
        # Defined before `try` so the error handler can always tell "nothing streamed yet"
        # (safe to fall back to Ollama) from "Gemini dropped mid-answer" (must not splice).
        full_response = ""
        captured_parts = []
        try:
            system_instruction = self.history[0]["content"] if self.history else self.system_prompt
            contents = self._build_gemini_contents()

            config_kwargs: Dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": self.options.get("temperature", 0.7),
                "max_output_tokens": self.options.get("num_predict", 1024),
            }
            gemini_tools = self._to_gemini_tools(tools)
            if gemini_tools:
                config_kwargs["tools"] = gemini_tools

            config = types.GenerateContentConfig(**config_kwargs)
            stream = self.gemini_client.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=config,
            )

            try:
                for chunk in stream:
                    cands = getattr(chunk, "candidates", None) or []
                    for cand in cands:
                        c_content = getattr(cand, "content", None)
                        c_parts = getattr(c_content, "parts", None) or []
                        for p in c_parts:
                            captured_parts.append(p)
                            fc = getattr(p, "function_call", None)
                            if fc:
                                self.last_tool_calls.append({
                                    "name": getattr(fc, "name", ""),
                                    "args": dict(getattr(fc, "args", {}) or {}),
                                    "id": getattr(fc, "id", None),
                                })
                    # Fallback if chunk exposes top-level function_calls without candidate parts
                    if not cands:
                        fcalls = getattr(chunk, "function_calls", None) or []
                        for fc in fcalls:
                            self.last_tool_calls.append({
                                "name": getattr(fc, "name", ""),
                                "args": dict(getattr(fc, "args", {}) or {}),
                                "id": getattr(fc, "id", None),
                            })
                    content = chunk.text or ""
                    if content:
                        full_response += content
                        yield content
            finally:
                self.last_gemini_parts = captured_parts
                if full_response.strip() or self.last_tool_calls or captured_parts:
                    self.history.append({
                        "role": "assistant",
                        "content": full_response,
                        "tool_calls": list(self.last_tool_calls) if self.last_tool_calls else None,
                        "gemini_parts": captured_parts if captured_parts else None,
                    })
                    log_summary = full_response.strip() or f"<function_calls: {[tc['name'] for tc in self.last_tool_calls]}>"
                    from tanvi.utils.logger import redact_sensitive_text
                    if full_response.strip():
                        logger.info(
                            f"TANVI (Gemini): {redact_sensitive_text(full_response.strip(), 'reply')} "
                            f"(tool_calls={len(self.last_tool_calls)})"
                        )
                    else:
                        logger.info(f"TANVI (Gemini): {[tc.get('name') for tc in self.last_tool_calls]}")
                    self._save_to_persistent_log("assistant", log_summary)

                for m in self.history:
                    if "image_bytes" in m:
                        m["image_bytes"] = None
                    for tr in m.get("tool_responses") or ():
                        if "image_bytes" in tr:
                            tr["image_bytes"] = None
                self._prune_history()

        except Exception as e:
            logger.error(f"Gemini API Error: {e}")
            # Never splice a fresh Ollama response onto half-streamed Gemini output
            if full_response.strip() or self.last_tool_calls:
                logger.warning("Gemini stream dropped mid-response; skipping Ollama fallback to avoid garbled reply.")
                drop_notice = "The connection dropped."
                sep = " " if full_response.rstrip().endswith((".", "!", "?")) else ". "
                msg = f"{sep}{drop_notice}"
                yield msg
                return
            logger.warning("Attempting automatic fallback to local Ollama...")
            try:
                yield from self._chat_stream_ollama(model_override=self.fallback_model, tools=tools)
            except Exception as e2:
                logger.error(f"Ollama fallback error: {e2}")
                error_msg = "I encountered an issue connecting to my cloud core."
                self.history.append({"role": "assistant", "content": error_msg})
                yield error_msg

    def _chat_stream_ollama(
        self,
        model_override: str,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Generator[str, None, None]:
        try:
            clean_msgs = self._build_ollama_messages()
            chat_kwargs: Dict[str, Any] = {
                "model": model_override,
                "messages": clean_msgs,
                "stream": True,
                "options": self.options,
                "keep_alive": "5m",
            }
            ollama_tools = self._to_ollama_tools(tools)
            if ollama_tools:
                chat_kwargs["tools"] = ollama_tools

            stream = ollama.chat(**chat_kwargs)

            full_response = ""
            try:
                for chunk in stream:
                    msg = chunk.get("message", {})
                    tcalls = msg.get("tool_calls") or []
                    for tc in tcalls:
                        fn = tc.get("function", {})
                        args = fn.get("arguments", {})
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {"param": args}
                        self.last_tool_calls.append({
                            "name": fn.get("name", ""),
                            "args": dict(args or {}),
                            "id": tc.get("id") if tc.get("id") is not None else fn.get("id"),
                        })
                    content = msg.get("content", "")
                    if content:
                        full_response += content
                        yield content
            finally:
                if full_response.strip() or self.last_tool_calls:
                    self.history.append({
                        "role": "assistant",
                        "content": full_response,
                        "tool_calls": list(self.last_tool_calls) if self.last_tool_calls else None,
                    })
                    log_summary = full_response.strip() or f"<function_calls: {[tc['name'] for tc in self.last_tool_calls]}>"
                    from tanvi.utils.logger import redact_sensitive_text
                    if full_response.strip():
                        logger.info(
                            f"TANVI (Ollama): {redact_sensitive_text(full_response.strip(), 'reply')} "
                            f"(tool_calls={len(self.last_tool_calls)})"
                        )
                    else:
                        logger.info(f"TANVI (Ollama): {[tc.get('name') for tc in self.last_tool_calls]}")
                    self._save_to_persistent_log("assistant", log_summary)
                self._prune_history()

        except Exception as e:
            logger.error(f"Error connecting to Ollama: {e}")
            error_msg = "I'm having trouble connecting to my cognitive core."
            self.history.append({"role": "assistant", "content": error_msg})
            yield error_msg

    def _prune_history(self):
        if len(self.history) > 21:
            self.history = [self.history[0]] + self.history[-20:]
