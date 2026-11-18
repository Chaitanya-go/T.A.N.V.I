import os
import json
import datetime
from typing import Generator
from utils.logger import get_logger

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

class LLMClient:
    def __init__(self, model_name: str, system_prompt: str, options: dict = None, provider: str = "gemini", api_key: str = "", fallback_model: str = "qwen2.5:3b"):
        self.provider = provider.lower()
        self.model = model_name
        self.system_prompt = system_prompt
        self.options = options or {}
        self.api_key = api_key
        self.fallback_model = fallback_model
        
        self.history = []
        self.reset_conversation()
        
        # Initialize Google GenAI client if provider is gemini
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

        if self.provider == "ollama":
            logger.info(f"Ollama Local LLM initialized (Model: {self.model}).")

    def reset_conversation(self):
        """Resets the conversation history back to just the system prompt."""
        self.history = [{'role': 'system', 'content': self.system_prompt}]
        logger.info("Conversation history reset.")

    def _save_to_persistent_log(self, role: str, content: str):
        """Appends a turn to data/chat_history.jsonl so chats are permanently preserved across restarts."""
        try:
            log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "chat_history.jsonl")
            entry = {
                "timestamp": datetime.datetime.now().isoformat(),
                "role": role,
                "content": content
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.debug(f"Failed to write persistent chat history: {e}")

    def chat_stream(self, user_text: str, image_bytes: bytes = None) -> Generator[str, None, None]:
        """Sends user text (and optional visual image bytes) to the active LLM provider and yields response tokens as they stream."""
        self._save_to_persistent_log("user", user_text)
        msg_entry = {'role': 'user', 'content': user_text}
        if image_bytes:
            msg_entry['image_bytes'] = image_bytes
            logger.info(f"User: {user_text} [Attached Screen Image: {len(image_bytes)/1024:.1f} KB]")
        else:
            logger.info(f"User: {user_text}")

        self.history.append(msg_entry)

        if self.provider == "gemini":
            yield from self._chat_stream_gemini()
        else:
            yield from self._chat_stream_ollama(model_override=self.model)

    def _chat_stream_gemini(self) -> Generator[str, None, None]:
        """Streams response tokens using Google Gemini API with multimodal vision support."""
        try:
            # Extract system instruction from history[0]
            system_instruction = self.history[0]['content'] if self.history else self.system_prompt
            
            # Map conversation history to Gemini Content objects
            contents = []
            for msg in self.history[1:]:
                role = 'model' if msg['role'] == 'assistant' else 'user'
                content_text = msg['content'] or ""
                parts = []
                
                # Attach multimodal screenshot if provided on this turn
                if msg.get('image_bytes'):
                    parts.append(types.Part.from_bytes(data=msg['image_bytes'], mime_type='image/jpeg'))
                    
                parts.append(types.Part.from_text(text=content_text))
                contents.append(types.Content(role=role, parts=parts))

            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self.options.get('temperature', 0.7),
                max_output_tokens=self.options.get('num_predict', 1024)
            )

            stream = self.gemini_client.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=config
            )

            full_response = ""
            try:
                for chunk in stream:
                    content = chunk.text or ""
                    if content:
                        full_response += content
                        yield content
            finally:
                # Append assistant's response to history if any tokens were produced
                if full_response.strip():
                    self.history.append({'role': 'assistant', 'content': full_response})
                    logger.info(f"TANVI (Gemini): {full_response.strip()}")
                    self._save_to_persistent_log("assistant", full_response.strip())
                
                # Free up heavy image bytes from RAM once processed
                for m in self.history:
                    if 'image_bytes' in m:
                        m['image_bytes'] = None
                        
                self._prune_history()

        except Exception as e:
            logger.error(f"Gemini API Error: {e}")
            logger.warning("Attempting automatic fallback to local Ollama...")
            # Fallback to local Ollama if network or rate limit fails
            try:
                yield from self._chat_stream_ollama(model_override=self.fallback_model)
            except Exception as e2:
                logger.error(f"Ollama fallback error: {e2}")
                error_msg = "I encountered an issue connecting to my cloud core."
                self.history.append({'role': 'assistant', 'content': error_msg})
                yield error_msg

    def _chat_stream_ollama(self, model_override: str) -> Generator[str, None, None]:
        """Streams response tokens using local Ollama model."""
        try:
            stream = ollama.chat(
                model=model_override,
                messages=self.history,
                stream=True,
                options=self.options,
                keep_alive=-1
            )

            full_response = ""
            try:
                for chunk in stream:
                    content = chunk['message']['content']
                    full_response += content
                    yield content
            finally:
                if full_response.strip():
                    self.history.append({'role': 'assistant', 'content': full_response})
                    logger.info(f"TANVI (Ollama): {full_response.strip()}")
                    self._save_to_persistent_log("assistant", full_response.strip())
                self._prune_history()

        except Exception as e:
            logger.error(f"Error connecting to Ollama: {e}")
            error_msg = "I'm having trouble connecting to my cognitive core."
            self.history.append({'role': 'assistant', 'content': error_msg})
            yield error_msg

    def _prune_history(self):
        """Keep system prompt + last 10 turns (20 messages) to prevent memory bloating."""
        if len(self.history) > 21:
            self.history = [self.history[0]] + self.history[-20:]
