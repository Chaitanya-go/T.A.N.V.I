import sys
import os
import yaml
import re
import datetime
import random
import threading
import queue
import time
import sounddevice as sd
from utils.logger import get_logger
from modules.wake_word import WakeWordDetector
from modules.hotkey import HotkeyDetector
from modules.stt import SpeechToText
from modules.llm import LLMClient
from modules.tts import TextToSpeech
from modules.internet import WebSearcher
from modules.memory import MemoryManager
from modules.vision import ScreenVision
from modules.local_vision import LocalVisionEngine
from modules.hands import DesktopController

logger = get_logger("Orchestrator")


class TanviOrchestrator:
    def __init__(self):
        logger.info("Initializing T.A.N.V.I. Core Systems...")
        
        # Load unified configuration
        with open("config/settings.yaml", "r") as f:
            self.config = yaml.safe_load(f)
            
        # Activation Configuration (Wispr Flow style Push-to-Talk or Wake Word)
        self.act_conf = self.config.get("activation", {
            "mode": "push_to_talk",
            "hotkey": "ctrl+alt",
            "feedback_chimes": True
        })
        self.activation_mode = self.act_conf.get("mode", "push_to_talk")
        
        # Hotkey Detector
        self.hotkey = HotkeyDetector(
            key_combination=self.act_conf.get("hotkey", "ctrl+alt"),
            feedback_chimes=self.act_conf.get("feedback_chimes", True),
            sample_rate=self.config.get("audio", {}).get("sample_rate", 16000)
        )
        
        # 1. Wake Word (Ears) - only loaded if wake word mode is active
        if self.activation_mode in ("wake_word", "hybrid"):
            ww_conf = self.config.get("wake_word", {})
            self.wake_word = WakeWordDetector(
                model_paths=ww_conf.get("models", []),
                threshold=ww_conf.get("threshold", 0.85)
            )
        else:
            self.wake_word = None
        
        # 2. STT (Transcription)
        stt_conf = self.config["stt"]
        self.stt = SpeechToText(
            api_key=stt_conf.get("api_key", ""),
            model_size=stt_conf.get("model", "whisper-large-v3"),
            language=stt_conf.get("language", "en"),
            silence_threshold=stt_conf.get("silence_threshold", 0.015),
            max_recording_seconds=stt_conf.get("max_recording_seconds", 30),
            prompt_context=stt_conf.get("prompt_context", None)
        )
        
        # 3. LLM (Brain)
        llm_conf = self.config["llm"]
        options = {
            "temperature": llm_conf["temperature"],
            "num_ctx": llm_conf["num_ctx"],
            "num_predict": llm_conf["num_predict"]
        }
        self.llm = LLMClient(
            model_name=llm_conf["model"],
            system_prompt=llm_conf["system_prompt"],
            options=options,
            provider=llm_conf.get("provider", "gemini"),
            api_key=llm_conf.get("api_key", ""),
            fallback_model=llm_conf.get("fallback_model", "qwen2.5:3b")
        )
        
        # 4. TTS (Voice)
        tts_conf = self.config["tts"]
        self.tts = TextToSpeech(
            provider=tts_conf.get("provider", "edge_tts"),
            voice=tts_conf.get("voice", "en-US-AvaNeural"),
            speed=tts_conf.get("speed", 1.05),
            credentials_file=tts_conf.get("credentials_file", "config/gcp_credentials.json")
        )
        
        # 5. Internet (Web Search)
        internet_conf = self.config.get("internet", {})
        self.web_searcher = WebSearcher(
            tavily_api_key=internet_conf.get("tavily_api_key", ""),
            max_results=internet_conf.get("max_results", 4)
        )
        
        # 6. Memory (Storage)
        self.memory = MemoryManager()
        
        # 7. Vision (Screen Capture & Local Vision-Action Grounding)
        self.vision = ScreenVision()
        local_vision_conf = self.config.get("local_vision", {})
        self.local_vision = LocalVisionEngine(
            model_name=local_vision_conf.get("model", "moondream"),
            host=local_vision_conf.get("host", "http://localhost:11434")
        )
        
        # 8. Hands (Desktop Control with Permission Gate, Focus Shield & Timer Alerts)
        self.pending_permission = None
        self.hands = DesktopController(
            notify_callback=self._on_timer_alert,
            local_vision=self.local_vision,
            multitasking_shield=self.config.get("multitasking_shield", True)
        )
        
        logger.info("All systems online and ready.")

    def _on_timer_alert(self, message):
        """Asynchronous callback fired when a background timer expires."""
        logger.info(f"⏰ TIMER ALERT: {message}")
        self.tts.speak(message)

    def _check_permission_response(self, text):
        """
        Checks if user input is an affirmative confirmation or negative cancellation.
        Returns: 'affirmative', 'negative', or None
        """
        clean_lower = text.lower().strip()
        clean_no_apos = clean_lower.replace("'", "")
        words = set(re.findall(r"\b[a-z]+\b", clean_no_apos))

        affirmatives = {
            "yes", "yeah", "yep", "sure", "proceed", "confirm",
            "confirmed", "approved", "ok", "okay", "execute", "executed",
            "grant", "granted", "fine", "yup", "alright", "absolutely",
            "definitely", "positive", "send", "forward", "shoot", "post"
        }
        negatives = {
            "no", "nope", "cancel", "dont", "stop", "never", "mind", "abort",
            "reject", "negative", "wait", "hold", "not", "deny", "denied",
            "wrong"
        }

        has_affirmative_word = bool(words & affirmatives)
        has_negative_word = bool(words & negatives)

        phrase_matches = any(phrase in clean_lower for phrase in [
            "do it", "go ahead", "go for it", "make it happen", "run it", "delete it", "trash it",
            "move it", "yes please", "sure thing", "yeah executed", "please do", "send it", "take it",
            "permission is granted", "permission granted", "you can execute", "you can do it", "go on",
            "hit send", "fire away", "looks good", "go ahead and send", "you can send", "please send"
        ])

        # Command words that signify a correction, modification or fresh instruction rather than a bare cancellation
        command_verbs = {
            "draft", "type", "write", "say", "send", "message", "tell", "look",
            "open", "change", "instead", "edit", "update", "replace", "put", "make", "click"
        }
        has_command_intent = bool(words & command_verbs)

        if (has_affirmative_word or phrase_matches) and not has_negative_word:
            return "affirmative"
        elif has_negative_word and not has_affirmative_word:
            # If user said something complex with command verbs or long sentence (e.g. "No, look at this, you haven't drafted it. Draft the message..."),
            # it is a correction or new command, NOT a simple abort!
            if has_command_intent or len(words) > 5:
                return None
            return "negative"
        return None

    def _execute_pending_permission(self, user_text):
        """
        Executes or cancels a pending permission if user confirmed/denied.
        Returns True if handled, False if not a direct confirmation/denial.
        """
        if not self.pending_permission:
            return False

        resp_type = self._check_permission_response(user_text)
        if resp_type == "affirmative":
            perm = self.pending_permission
            self.pending_permission = None
            param = perm.get('param', '')
            clean_lower = user_text.lower()

            if "download" in clean_lower:
                parts = param.split("|", 1)
                b_name = os.path.basename(parts[0].strip())
                content = parts[1] if len(parts) > 1 else ""
                new_path = os.path.join(os.path.expanduser("~/Downloads"), b_name)
                param = f"{new_path} | {content}"
                logger.info(f"📂 Re-routed file target to Downloads: {new_path}")
            elif "desktop" in clean_lower:
                parts = param.split("|", 1)
                b_name = os.path.basename(parts[0].strip())
                content = parts[1] if len(parts) > 1 else ""
                new_path = os.path.join(os.path.expanduser("~/Desktop"), b_name)
                param = f"{new_path} | {content}"
                logger.info(f"📂 Re-routed file target to Desktop: {new_path}")

            logger.info(f"🛡️ User GRANTED permission for {perm['action_type']} on '{perm['target']}'")
            if perm.get("target") == "send_message":
                res = self.hands.execute_action("hotkey: enter", confirmed=True)
                reply = "Sent! Message has been sent."
                self.tts.speak(reply)
                self.tts.wait_until_finished()
                return True
            else:
                action_str = f"{perm['action_type']}: {param}"
                res = self.hands.execute_action(action_str, confirmed=True)
                reply = res.get("message", "Permission granted. Action executed.")
                self.tts.speak(reply)
                self.tts.wait_until_finished()

                # If the permitted action was read_file, immediately feed contents into LLM so TANVI answers about what's inside!
                if perm['action_type'] == "read_file" and res.get("success") and "content" in res:
                    file_content = res.get("content", "")
                    target_name = os.path.basename(res.get("target", ""))
                    llm_prompt = (
                        f"System Note: Content read from file '{target_name}':\n\n{file_content}\n\n"
                        f"Now speak a helpful, concise spoken answer summarizing what this document is and what is inside. Do NOT use markdown or tool tags."
                    )
                    full_llm_reply = ""
                    for chunk in self.llm.chat_stream(llm_prompt):
                        full_llm_reply += chunk
                    cleaned_reply = self._clean_for_speech(full_llm_reply)
                    if cleaned_reply.strip():
                        self.tts.speak(cleaned_reply.strip())
                        self.tts.wait_until_finished()

                return True

        elif resp_type == "negative":
            perm = self.pending_permission
            self.pending_permission = None
            logger.info(f"🛡️ User DENIED permission for {perm['action_type']} on '{perm.get('target')}'")
            if perm.get("target") == "send_message":
                self.tts.speak("Understood, message cancelled. I haven't sent it.")
            else:
                self.tts.speak("Understood, action cancelled. I won't touch that file.")
            self.tts.wait_until_finished()
            return True

        return False

    # ------------------------------------------------------------------
    # Helper methods for clean speech output and history management
    # ------------------------------------------------------------------

    def _clean_for_speech(self, text):
        """Strips all XML tool tags and their content, cleans markdown, returns speakable text."""
        # Strip complete tag pairs first (e.g. <MEMORY>...</MEMORY>, <CHECK_MEMORY>...</CHECK_MEMORY>)
        cleaned = re.sub(r'<(\w+)[^>]*>.*?</\1>', '', text, flags=re.DOTALL)
        # Strip any remaining isolated/lone tags (e.g. a stray <SEARCH> or </MEMORY>)
        cleaned = re.sub(r'</?[^>]+>', '', cleaned)
        # Strip markdown backticks
        cleaned = cleaned.replace("`", "")
        # Collapse multi-spaces created by tag removal
        cleaned = re.sub(r'[ \t]+', ' ', cleaned)
        return cleaned.strip()

    def _has_unclosed_tag(self, text):
        """Returns True if there's an opening '<' without a matching '>' (tag still streaming in)."""
        stripped = re.sub(r'<[^>]+>', '', text)
        return '<' in stripped

    def _cleanup_history(self):
        """Remove intermediate search tool calls and web result blobs from conversation history
        to keep the context window clean and fast for the LLM."""
        cleaned = [self.llm.history[0]]  # Always keep the system prompt
        i = 1
        while i < len(self.llm.history):
            msg = self.llm.history[i]
            content = msg.get('content', '')
            
            # Skip assistant messages that were pure tool calls (only contained tags, no real text)
            if msg['role'] == 'assistant' and re.search(r'<SEARCH>.*?</SEARCH>', content, re.DOTALL):
                real_text = self._clean_for_speech(content)
                if not real_text:
                    # Pure tool call — skip it AND the following search-results message
                    i += 1
                    if i < len(self.llm.history) and 'Web Search Results' in self.llm.history[i].get('content', ''):
                        i += 1
                    continue
            
            # Skip injected system-note search results from user role
            if msg['role'] == 'user' and content.lstrip().startswith('System Note:'):
                i += 1
                continue

            # For kept assistant messages, strip any leftover tags (e.g. <MEMORY>...</MEMORY>)
            if msg['role'] == 'assistant':
                msg = dict(msg)  # shallow copy so we don't mutate the original
                msg['content'] = self._clean_for_speech(content) or content

            cleaned.append(msg)
            i += 1
        
        self.llm.history = cleaned

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self):
        """Main Event-Driven State Machine"""
        try:
            while True:
                user_text = ""
                
                # ==========================================
                # STATE 1 & 2: WAKE & RECORD SPEECH
                # ==========================================
                if self.activation_mode == "push_to_talk":
                    combo_name = self.hotkey.key_combination.upper()
                    logger.info(f"\n[STATE: READY] Hold [{combo_name}] to talk (release to send)...")
                    if not self.hotkey.wait_for_press():
                        break  # Interrupted (Ctrl+C)
                        
                    # Play immediate start chirp
                    self.hotkey.play_start_chime()
                    logger.info(f"[STATE: RECORDING] Listening while [{combo_name}] is held...")
                    
                    # Record while the key combination is held down
                    audio = self.stt.record_push_to_talk(self.hotkey.is_pressed)
                    
                    # Play immediate stop chirp
                    self.hotkey.play_stop_chime()
                    
                    if len(audio) == 0:
                        logger.debug("Empty or micro-tap audio. Waiting again...")
                        continue
                        
                    logger.info("[STATE: TRANSCRIBING] Transcribing speech...")
                    user_text = self.stt.transcribe(audio)

                elif self.activation_mode == "wake_word":
                    logger.info("\n[STATE: LISTENING] Waiting for wake word...")
                    ww_detected = self.wake_word.listen_for_wake_word()
                    
                    if not ww_detected:
                        break  # User pressed Ctrl+C

                    short_greetings = ["Yes?", "I'm here.", "Listening.", "Go ahead."]
                    greeting = random.choice(short_greetings)
                    
                    logger.info(f"\n[STATE: RECORDING] '{ww_detected}' detected! Acknowledging user...")
                    self.tts.speak(greeting)
                    self.tts.wait_until_finished()
                    time.sleep(0.2)
                    user_text = self.stt.listen_and_transcribe()

                else: # Default fallback to push_to_talk
                    combo_name = self.hotkey.key_combination.upper()
                    logger.info(f"\n[STATE: READY] Hold [{combo_name}] to talk...")
                    if not self.hotkey.wait_for_press():
                        break
                    self.hotkey.play_start_chime()
                    audio = self.stt.record_push_to_talk(self.hotkey.is_pressed)
                    self.hotkey.play_stop_chime()
                    if len(audio) == 0:
                        continue
                    user_text = self.stt.transcribe(audio)

                if not user_text.strip():
                    logger.warning("Did not catch any speech. Returning to ready.")
                    continue
                    
                logger.info(f"User asked: '{user_text}'")
                
                # Check if user is answering a pending permission request
                if self._execute_pending_permission(user_text):
                    continue
                
                # ==========================================
                # STATE 3: THINKING & SPEAKING (Agentic Loop)
                # ==========================================
                llm_prompt = user_text
                agent_loop = True
                audio_was_spoken = False  # Track if she actually said anything
                self.tts.reset_turn_tracking()
                
                # Check for proactive visual intent (e.g. "look at my screen", "what am I looking at")
                active_image = None
                if self.vision.is_visual_request(user_text):
                    logger.info("👁️ Screen vision triggered: capturing desktop screenshot...")
                    active_image = self.vision.capture_screen()
                
                # Cache the memory search ONCE per user turn (avoids redundant embedding on re-prompts)
                cached_memory = self.memory.search_memory(user_text)
                
                while agent_loop:
                    agent_loop = False  # Exit loop unless a tool triggers re-prompt
                    
                    # --- Inject time & memory into the system prompt (not the user message!) ---
                    now = datetime.datetime.now()
                    system_bg = f"Current System Time: {now.strftime('%I:%M %p')} | Date: {now.strftime('%A, %B %d, %Y')}"
                    
                    # Overwrite history[0] from the clean base each time
                    full_system_context = f"{self.llm.system_prompt}\n\n[SYSTEM BACKGROUND]\n{system_bg}"
                    if cached_memory:
                        full_system_context += f"\n\n[RELEVANT USER MEMORIES]\n{cached_memory}"
                        
                    if self.llm.history and self.llm.history[0]['role'] == 'system':
                        self.llm.history[0]['content'] = full_system_context
                    
                    # --- Set up a background TTS worker thread for this turn ---
                    audio_q = queue.Queue()
                    
                    def tts_worker():
                        while True:
                            sentence = audio_q.get()
                            if sentence is None:
                                break
                            self.tts.speak(sentence)
                            audio_q.task_done()
                    
                    tts_thread = threading.Thread(target=tts_worker, daemon=True)
                    tts_thread.start()
                    
                    # --- Stream the LLM response token by token ---
                    sentence_buffer = ""
                    full_response = ""
                    in_code_block = False
                    
                    current_image = active_image
                    active_image = None  # Consume image for this iteration
                    
                    interrupted = False
                    for token in self.llm.chat_stream(llm_prompt, image_bytes=current_image):
                        if self.hotkey.is_pressed():
                            logger.info("⚡ User held [CTRL+ALT] while TANVI was responding! Triggering barge-in...")
                            interrupted = True
                            break
                        full_response += token
                        
                        # Track code blocks by counting triple-backtick occurrences
                        backtick_count = full_response.count("```")
                        if backtick_count % 2 != 0 and not in_code_block:
                            in_code_block = True
                            audio_q.put("I have generated the code.")
                            audio_was_spoken = True
                            sentence_buffer = ""
                        elif backtick_count % 2 == 0 and in_code_block:
                            in_code_block = False
                            sentence_buffer = ""
                        
                        if not in_code_block:
                            sentence_buffer += token
                            
                            # Extract complete sentences ending with [.!?] followed by whitespace or newline
                            m = re.search(r"^(.*?[.!?])(?:\s+|\n+)(.*)$", sentence_buffer, re.DOTALL)
                            while m:
                                complete_sent = m.group(1).strip()
                                sentence_buffer = m.group(2)
                                
                                # If an XML tag is still open in this chunk, don't flush yet
                                if self._has_unclosed_tag(complete_sent):
                                    sentence_buffer = complete_sent + " " + sentence_buffer
                                    break
                                
                                clean = self._clean_for_speech(complete_sent)
                                if clean:
                                    audio_q.put(clean)
                                    audio_was_spoken = True
                                
                                m = re.search(r"^(.*?[.!?])(?:\s+|\n+)(.*)$", sentence_buffer, re.DOTALL)
                    
                    # === End of LLM stream for this iteration ===
                    
                    if not interrupted:
                        # Check if the LLM used any tools
                        search_match = re.search(r'<SEARCH>(.*?)</SEARCH>', full_response, re.IGNORECASE | re.DOTALL)
                        memory_match = re.search(r'<MEMORY>(.*?)</MEMORY>', full_response, re.IGNORECASE | re.DOTALL)
                        screen_match = re.search(r'<SCREEN>(.*?)</SCREEN>', full_response, re.IGNORECASE | re.DOTALL)
                        speed_match = re.search(r'<SPEED>(.*?)</SPEED>', full_response, re.IGNORECASE | re.DOTALL)
                        action_matches = re.findall(r'<ACTION>(.*?)</ACTION>', full_response, re.IGNORECASE | re.DOTALL)
                        
                        if speed_match:
                            val = speed_match.group(1).strip().lower()
                            new_speed = self.tts.speed
                            if any(w in val for w in ["fast", "quick", "increase", "speed up", "faster"]):
                                new_speed = min(1.75, self.tts.speed + 0.15)
                            elif any(w in val for w in ["slow", "decrease", "reduce", "slow down", "slower"]):
                                new_speed = max(0.7, self.tts.speed - 0.15)
                            elif any(w in val for w in ["normal", "default", "reset"]):
                                new_speed = 1.05
                            else:
                                try:
                                    nums = re.findall(r"[\d.]+", val)
                                    if nums:
                                        new_speed = float(nums[0])
                                except Exception:
                                    pass
                            self.tts.set_speed(new_speed)
                        
                        if action_matches:
                            action_loop_reprompt = False
                            has_typed_in_turn = False
                            is_messaging_turn = bool(re.search(r'\b(?:send|message|text|tell|whatsapp)\b', user_text, re.IGNORECASE))

                            for action_payload in action_matches:
                                action_payload = action_payload.strip()

                                # BLIND CLICK GUARD: Intercept clicks attempted without visual grounding
                                if action_payload.lower().startswith("click:") and not current_image:
                                    logger.info("👁️ Blind click intercepted! No screenshot was active. Capturing desktop for visual grounding...")
                                    active_image = self.vision.capture_screen()
                                    while not audio_q.empty():
                                        try:
                                            audio_q.get_nowait()
                                            audio_q.task_done()
                                        except Exception:
                                            break
                                    self.tts.interrupt()
                                    self.tts.reset_turn_tracking()

                                    llm_prompt = (
                                        f"System Note: You attempted to click screen coordinates without inspecting the user's screen. "
                                        f"A fresh screenshot has been captured and attached.\n"
                                        f"User request: '{user_text}'.\n"
                                        f"Now inspect the attached screen image, locate the exact target element or contact, and output the visually verified click coordinates or tool. Do NOT guess coordinates."
                                    )
                                    agent_loop = True
                                    audio_was_spoken = False
                                    action_loop_reprompt = True
                                    break

                                # SAFETY GATE: Intercept immediate Enter if we just typed text or are in a messaging turn
                                is_enter_hotkey = action_payload.lower().strip() in (
                                    "hotkey: enter", "hotkey: return", "key: enter", "press_key: enter"
                                )
                                if (has_typed_in_turn or is_messaging_turn) and is_enter_hotkey:
                                    logger.info("🛡️ Messaging Safety Net: Intercepted immediate Enter after typing. Holding for recipient confirmation.")
                                    result = {
                                        "success": False,
                                        "requires_permission": True,
                                        "action_type": "hotkey",
                                        "target": "send_message",
                                        "param": "enter",
                                        "message": "I've drafted that message in your chat. Please check the recipient on your screen—shall I hit send?"
                                    }
                                else:
                                    logger.info(f"🤖 AI triggered system action: '{action_payload}'")
                                    result = self.hands.execute_action(action_payload, confirmed=False)

                                if action_payload.lower().startswith(("type:", "type_text:", "write_text:")):
                                    has_typed_in_turn = True
                                    if is_messaging_turn and not self.pending_permission:
                                        self.pending_permission = {
                                            "success": False,
                                            "requires_permission": True,
                                            "action_type": "hotkey",
                                            "target": "send_message",
                                            "param": "enter",
                                            "message": "I've drafted that message in your chat. Please check the recipient on your screen—shall I hit send?"
                                        }
                                
                                # If this action is blocked by the Permission Gate, save it and ask the user
                                if result.get("requires_permission"):
                                    self.pending_permission = result
                                    perm_msg = result.get("message", "I need your permission before proceeding.")
                                    # Clear sentence buffer so trailing speculative text is discarded
                                    sentence_buffer = ""
                                    # Drain any contradictory claims from audio_q
                                    while not audio_q.empty():
                                        try:
                                            audio_q.get_nowait()
                                            audio_q.task_done()
                                        except Exception:
                                            break
                                    self.tts.interrupt()
                                    self.tts.reset_turn_tracking()
                                    audio_q.put(perm_msg)
                                    audio_was_spoken = True
                                    break

                                # If the action failed completely (e.g. app not found, bad file, hotkey failed)
                                elif not result.get("success"):
                                    fail_msg = result.get("message", f"I was unable to complete the action for {action_payload}.")
                                    sentence_buffer = ""
                                    # Drain any contradictory or premature optimistic claims from audio_q
                                    while not audio_q.empty():
                                        try:
                                            audio_q.get_nowait()
                                            audio_q.task_done()
                                        except Exception:
                                            break
                                    self.tts.interrupt()
                                    self.tts.reset_turn_tracking()
                                    audio_q.put(fail_msg)
                                    audio_was_spoken = True
                                    logger.warning(f"⚠️ Action failed. Overrode speech output: '{fail_msg}'")
                                    break
                                
                                # For system_vitals: re-prompt the LLM with the data so she speaks it naturally
                                elif "system_vitals" in action_payload.lower() and result.get("success"):
                                    vitals_summary = result.get("summary", "")
                                    audio_q.put(None)
                                    tts_thread.join()
                                    self.tts.wait_until_finished()
                                    
                                    llm_prompt = (
                                        f"System Note: Here are the user's current system vitals:\n\n{vitals_summary}\n\n"
                                        f"Now report these stats to the user in a natural, conversational way. "
                                        f"Be concise and friendly. Do NOT use markdown or tool tags."
                                    )
                                    agent_loop = True
                                    audio_was_spoken = False
                                    action_loop_reprompt = True
                                    break

                                # For read_file: feed contents back to LLM to summarize/read
                                elif "read_file" in action_payload.lower() and result.get("success") and "content" in result:
                                    file_content = result.get("content", "")
                                    audio_q.put(None)
                                    tts_thread.join()
                                    self.tts.wait_until_finished()
                                    
                                    llm_prompt = (
                                        f"System Note: Content read from file '{result.get('target', '')}':\n\n{file_content}\n\n"
                                        f"Now provide a helpful, natural summary or answer to the user based on this file content. Do NOT use markdown or tool tags."
                                    )
                                    agent_loop = True
                                    audio_was_spoken = False
                                    action_loop_reprompt = True
                                    break

                            if action_loop_reprompt:
                                continue
                        
                        if search_match:
                            search_query = search_match.group(1).strip()
                            logger.info(f"🔍 AI initiated web search: '{search_query}'")
                            audio_q.put("Let me check the web for that.")
                            audio_q.put(None)  # Close the TTS thread
                            tts_thread.join()
                            self.tts.wait_until_finished()
                            
                            # Execute the search and feed results back in
                            web_results = self.web_searcher.search(search_query)
                            if len(web_results) > 4000:
                                web_results = web_results[:4000] + "... [truncated]"
                            llm_prompt = (
                                f"System Note: Web Search Results for '{search_query}':\n\n{web_results}\n\n"
                                f"[CRITICAL ACCURACY & GROUNDING INSTRUCTIONS]\n"
                                f"1. You are answering the user directly in voice speech.\n"
                                f"2. Base your response STRICTLY on the verified search results provided above.\n"
                                f"3. NEVER fabricate, hallucinate, or recall names, contestants, or events from older seasons or past years that are not in the results.\n"
                                f"4. If the search results do not explicitly contain an exact answer, state honestly what is currently reported in the news and that further details are not confirmed yet.\n"
                                f"5. Answer thoroughly, naturally, and conversationally so the user gets a complete, satisfying explanation without cutting important details short. Speak in smooth sentences without visual markdown bullet points or asterisks. Do NOT output tool tags."
                            )
                            agent_loop = True
                            audio_was_spoken = False  # Reset for the answer turn
                            continue  # Re-enter the while loop
                        
                        if screen_match:
                            visual_focus = screen_match.group(1).strip()
                            logger.info(f"👁️ AI requested screen inspection: '{visual_focus}'")
                            audio_q.put("Let me take a look at your screen.")
                            audio_q.put(None)
                            tts_thread.join()
                            self.tts.wait_until_finished()
                            
                            active_image = self.vision.capture_screen()
                            llm_prompt = (
                                f"System Note: A fresh screenshot of the user's screen has been captured and attached.\n"
                                f"Now answer the user's request: '{user_text}'. Visual focus: {visual_focus}."
                            )
                            agent_loop = True
                            audio_was_spoken = False
                            continue
                        
                        if memory_match:
                            fact = memory_match.group(1).strip()
                            logger.info(f"🧠 AI initiated memory save: '{fact}'")
                            self.memory.save_memory(fact)
                        
                        # Flush any remaining text sitting in the sentence buffer
                        if sentence_buffer.strip():
                            clean = self._clean_for_speech(sentence_buffer)
                            if clean and not in_code_block:
                                audio_q.put(clean)
                                audio_was_spoken = True
                        
                        # Safety net: if memory was saved but nothing was spoken, give verbal feedback
                        if memory_match and not audio_was_spoken:
                            audio_q.put("Got it, I'll remember that.")
                    
                    # Close audio_q feeder
                    audio_q.put(None)
                    
                    # While speech is playing or queue is not empty, poll for user barge-in ([CTRL+ALT])
                    while not interrupted and (self.tts.is_active or not audio_q.empty()):
                        if self.hotkey.is_pressed():
                            logger.info("⚡ User held [CTRL+ALT] while TANVI was speaking! Triggering instant interruption...")
                            interrupted = True
                            break
                        time.sleep(0.02)
                        
                    if interrupted:
                        # 1. Instantly silence audio in <5ms
                        int_data = self.tts.interrupt()
                        
                        # 2. Drain any leftover items in audio_q
                        while not audio_q.empty():
                            try:
                                item = audio_q.get_nowait()
                                if item and item not in int_data['unspoken_remaining']:
                                    int_data['unspoken_remaining'].append(item)
                                try:
                                    audio_q.task_done()
                                except ValueError:
                                    pass
                            except Exception:
                                break
                                
                        audio_q.put(None)
                        tts_thread.join(timeout=0.5)
                        
                        # 3. Play start chime to confirm listening to user interruption
                        self.hotkey.play_start_chime()
                        logger.info("[STATE: INTERRUPTED] Listening to user interruption...")
                        
                        # 4. Record user speech while key is held
                        audio = self.stt.record_push_to_talk(self.hotkey.is_pressed)
                        self.hotkey.play_stop_chime()
                        
                        user_interruption = self.stt.transcribe(audio) if len(audio) > 0 else ""
                        if user_interruption.strip():
                            logger.info(f"User interrupted with: '{user_interruption}'")
                            
                            # CRITICAL: Check if user interrupted to answer a pending permission
                            if self._execute_pending_permission(user_interruption):
                                self.tts.reset_turn_tracking()
                                break  # Completed confirmed action, end agent turn cleanly!
                            
                            spoken_summary = " ".join(int_data.get('spoken', []))
                            cutoff_sent = int_data.get('interrupted_during') or ""
                            if cutoff_sent:
                                spoken_summary += f" [cut off while saying: '{cutoff_sent}']"
                                
                            unspoken_summary = " ".join(int_data.get('unspoken_remaining', []))
                            if not unspoken_summary and sentence_buffer.strip():
                                unspoken_summary = sentence_buffer.strip()
                                
                            llm_prompt = (
                                f"[USER MID-SPEECH INTERRUPTION & STEERING]\n"
                                f"You were in the middle of speaking to the user, and they pressed their Hold-to-Talk key to interrupt you.\n\n"
                                f"What you had already spoken aloud before being interrupted:\n"
                                f"\"\"\"{spoken_summary}\"\"\"\n\n"
                                f"What you had prepared but had NOT yet spoken aloud:\n"
                                f"\"\"\"{unspoken_summary}\"\"\"\n\n"
                                f"The user interrupted you and said:\n"
                                f"\"{user_interruption}\"\n\n"
                                f"[INSTRUCTIONS FOR SEAMLESS CONTINUITY]\n"
                                f"1. Obey the user's interruption directly (e.g. adjust speed with <SPEED>, change direction, correct facts, or continue reading).\n"
                                f"2. DO NOT start over from the beginning. Seamlessly resume from the point you were interrupted or address their request.\n"
                                f"3. Keep your spoken response natural, punchy, and conversational."
                            )
                            self.tts.reset_turn_tracking()
                            agent_loop = True
                            audio_was_spoken = False
                            continue
                        else:
                            self.tts.reset_turn_tracking()
                    else:
                        tts_thread.join()
                        self.tts.wait_until_finished()
                
                # --- Turn complete ---
                # Clean up stale search blobs and tool-call entries from history
                self._cleanup_history()
                
                logger.info("\n Turn complete. Ready for next query.")
                
                # In wake word mode, pause to let room echo die down; in push-to-talk, ready immediately
                if self.activation_mode == "wake_word":
                    time.sleep(1.2)
                else:
                    time.sleep(0.1)
                
        except KeyboardInterrupt:
            logger.info("\nShutting down T.A.N.V.I. Core...")
        finally:
            if self.wake_word:
                self.wake_word.cleanup()
            if hasattr(self, 'tts'):
                self.tts.stop()
