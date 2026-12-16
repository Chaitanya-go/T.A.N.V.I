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
from modules.hotkey import HotkeyDetector, PanicMonitor
from modules.stt import SpeechToText
from modules.llm import LLMClient
from modules.tts import TextToSpeech
from modules.internet import WebSearcher
from modules.memory import MemoryManager
from modules.vision import ScreenVision
from modules.local_vision import LocalVisionEngine
from modules.hands import DesktopController
from modules.hud import TanviHUD
from modules.safety_judge import SafetyJudge

logger = get_logger("Orchestrator")


class TanviOrchestrator:
    def __init__(self, headless_hud: bool = False):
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
        
        # 8. HUD, Safety Judge, Hardware Panic Switch & Hands
        self.hud = TanviHUD(
            enabled=self.config.get("hud_enabled", True),
            headless=headless_hud
        )
        self.safety_judge = SafetyJudge(
            dry_run=self.config.get("dry_run", False)
        )
        self.panic_monitor = PanicMonitor(on_panic=self._on_panic)

        self.pending_permission = None
        self.pending_user_goal = ""
        self.hands = DesktopController(
            notify_callback=self._on_timer_alert,
            local_vision=self.local_vision,
            multitasking_shield=self.config.get("multitasking_shield", True),
            hud=self.hud
        )
        
        logger.info("All systems online and ready.")

    def _on_panic(self):
        """Hardware Double-Esc panic handler: abort speech & active actions."""
        logger.warning("🛑 HARDWARE PANIC (Double-Esc): Aborting active T.A.N.V.I. execution!")
        self.pending_permission = None
        self.pending_user_goal = ""
        tts = getattr(self, "tts", None)
        if tts:
            try:
                tts.interrupt()
            except Exception:
                pass
        hud = getattr(self, "hud", None)
        if hud:
            hud.set_state("aborted", "Double-Esc Panic Stop")

    def _handle_runtime_command(self, user_text: str):
        """Handles instant local runtime commands like toggling dry-run preview mode."""
        normalized = (user_text or "").strip().lower().rstrip(".!?,")
        judge = getattr(self, "safety_judge", None)
        hud = getattr(self, "hud", None)
        if normalized in ("enable dry run", "turn on dry run", "start dry run", "dry run on", "enable dry-run", "turn on dry-run"):
            if judge:
                judge.set_dry_run(True)
            if hud:
                hud.set_state("dry_run", "Dry-Run Enabled")
            return "Dry-run preview mode is now enabled. I will preview actions without executing clicks or edits."
        if normalized in ("disable dry run", "turn off dry run", "stop dry run", "dry run off", "exit dry run", "disable dry-run", "turn off dry-run"):
            if judge:
                judge.set_dry_run(False)
            if hud:
                hud.set_state("ready", "Dry-Run Disabled")
            return "Dry-run preview mode is now disabled. Normal execution is restored."
        if normalized in ("toggle dry run", "toggle dry-run"):
            new_state = not bool(judge.dry_run) if judge else True
            if judge:
                judge.set_dry_run(new_state)
            if hud:
                hud.set_state("dry_run" if new_state else "ready", "Dry-Run On" if new_state else "Dry-Run Off")
            return (
                "Dry-run preview mode is now enabled."
                if new_state
                else "Dry-run preview mode is now disabled."
            )
        return None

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
            user_goal = getattr(self, "pending_user_goal", "") or ""
            self.pending_permission = None
            self.pending_user_goal = ""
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

                # If the permitted action was read_file, feed real contents back into LLM to answer/act!
                if perm['action_type'] == "read_file" and res.get("success") and "content" in res:
                    file_content = res.get("content", "")
                    target_name = os.path.basename(res.get("target", "")) or res.get("target", "")
                    goal_clause = f"Original user goal: '{user_goal}'.\n" if user_goal else ""
                    llm_prompt = (
                        f"System Note: Verified content read from '{target_name}':\n\n{file_content}\n\n"
                        f"{goal_clause}"
                        f"Now provide a helpful, concise spoken answer fulfilling the user's request based strictly on the real content above. "
                        f"Only emit an <ACTION> tag if the user also explicitly asked you to create/save a report or file (`create_word_report` / `write_file`) "
                        f"or draft/send the summary via WhatsApp or email (`whatsapp_draft` / `draft_email`); otherwise use plain spoken text with no markdown or tool tags."
                    )
                    full_llm_reply = ""
                    for chunk in self.llm.chat_stream(llm_prompt):
                        full_llm_reply += chunk

                    followup_actions = re.findall(r'<ACTION>(.*?)</ACTION>', full_llm_reply, re.IGNORECASE | re.DOTALL)
                    cleaned_reply = self._clean_for_speech(full_llm_reply)
                    if followup_actions:
                        for fa in followup_actions:
                            fres = self.hands.execute_action(fa.strip(), confirmed=False)
                            if fres.get("requires_permission"):
                                self.pending_permission = fres
                                self.pending_user_goal = user_goal
                                cleaned_reply = fres.get("message", "I need your permission before proceeding.")
                                break
                            elif not fres.get("success"):
                                cleaned_reply = fres.get("message", "Follow-up action failed.")
                                break

                    if cleaned_reply.strip():
                        self.tts.speak(cleaned_reply.strip())
                        self.tts.wait_until_finished()

                return True

        elif resp_type == "negative":
            perm = self.pending_permission
            self.pending_permission = None
            self.pending_user_goal = ""
            logger.info(f"🛡️ User DENIED permission for {perm['action_type']} on '{perm.get('target')}'")
            if perm.get("target") == "send_message":
                self.tts.speak("Understood, message cancelled. I haven't sent it.")
            else:
                self.tts.speak("Understood, action cancelled.")
            self.tts.wait_until_finished()
            return True

        return False

    # ------------------------------------------------------------------
    # Helper methods for clean speech output, closed-loop observations & history
    # ------------------------------------------------------------------

    @staticmethod
    def _should_defer_speech(full_response: str) -> bool:
        """
        True once the streaming LLM response includes a tool tag (<ACTION>, <SEARCH>, <SCREEN>)
        so TTS never speaks speculative promises ('I've drafted it' / 'Reading line by line')
        before the tool actually runs and verifies.
        """
        lower = full_response.lower()
        return any(tag in lower for tag in ("<action", "<search", "<screen"))

    @staticmethod
    def _format_observation_prompt(action_payload: str, result: dict, user_text: str) -> str:
        """Formats tool observation payloads for multi-step LLM reasoning."""
        act_lower = action_payload.lower()
        if "system_vitals" in act_lower:
            return (
                f"System Note: Here are the user's current system vitals:\n\n{result.get('summary', '')}\n\n"
                f"Now report these stats to the user in a natural, conversational way. "
                f"Be concise and friendly. Do NOT use markdown or tool tags."
            )
        if "read_file" in act_lower and "content" in result:
            return (
                f"System Note: Verified content read from '{result.get('target', '')}':\n\n{result.get('content', '')}\n\n"
                f"Original user request: '{user_text}'.\n"
                f"Provide an accurate, helpful spoken response based strictly on this content. Do NOT use markdown or unnecessary tool tags."
            )
        if any(k in act_lower for k in ("list_files", "dir", "ls", "scan_folder", "list_dir")):
            return (
                f"System Note: Directory listing observation:\n\n{result.get('summary', '')}\n\n"
                f"Original user request: '{user_text}'.\n"
                f"Use the exact filenames above for your next <ACTION> step (such as read_file or open_file), or answer the user directly."
            )
        if any(k in act_lower for k in ("uia_list", "list_controls", "inspect_window")):
            ctrls = result.get("controls", [])[:25]
            ctrl_lines = "\n".join([
                f"- [{c.get('ref', '')}] {c.get('name')} ({c.get('type')}) @ {c.get('center')}"
                for c in ctrls
            ])
            return (
                f"System Note: UI controls snapshot for '{result.get('window', '')}':\n{ctrl_lines}\n\n"
                f"Original user request: '{user_text}'. Use the short @eN reference IDs directly "
                f"(e.g. <ACTION>uia_click: @e1</ACTION> or <ACTION>uia_type: @e3 | text</ACTION>) or answer the user."
            )
        if any(k in act_lower for k in ("get_active_window", "active_window", "window_info", "check_window")):
            return (
                f"System Note: Window state observation:\n{result.get('summary', '')}\n\n"
                f"Original user request: '{user_text}'. Proceed with the next verified step or answer the user."
            )
        return ""

    @staticmethod
    def _is_recoverable_failure(step_count: int, result: dict) -> bool:
        """True if an action failure should be fed back to the LLM to diagnose and retry."""
        if step_count >= 3 or result.get("success") or result.get("requires_permission"):
            return False
        msg = result.get("message", "")
        if "Safety Shield" in msg:
            return False
        return True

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
        """Remove intermediate search tool calls and observation blobs from conversation history
        to keep the context window clean and fast for the LLM."""
        cleaned = [self.llm.history[0]]  # Always keep the system prompt
        i = 1
        while i < len(self.llm.history):
            msg = self.llm.history[i]
            content = msg.get('content', '')
            
            # Skip assistant messages that were pure tool calls (only contained tags, no real text)
            if msg['role'] == 'assistant' and re.search(r'<(?:SEARCH|ACTION|SCREEN)>.*?</(?:SEARCH|ACTION|SCREEN)>', content, re.DOTALL | re.IGNORECASE):
                real_text = self._clean_for_speech(content)
                if not real_text:
                    i += 1
                    if i < len(self.llm.history) and self.llm.history[i].get('content', '').lstrip().startswith('System Note:'):
                        i += 1
                    continue
            
            # Skip injected system-note intermediate results from user role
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

    def _drain_audio_queue(self, audio_q):
        """Safely clears any queued speech sentences."""
        while not audio_q.empty():
            try:
                audio_q.get_nowait()
                audio_q.task_done()
            except Exception:
                break

    def _build_system_context(self, cached_memory: str = ""):
        """Refreshes history[0] with live time/date and cached semantic memories."""
        now = datetime.datetime.now()
        system_bg = f"Current System Time: {now.strftime('%I:%M %p')} | Date: {now.strftime('%A, %B %d, %Y')}"
        full_system_context = f"{self.llm.system_prompt}\n\n[SYSTEM BACKGROUND]\n{system_bg}"
        if cached_memory:
            full_system_context += f"\n\n[RELEVANT USER MEMORIES]\n{cached_memory}"
        if self.llm.history and self.llm.history[0]['role'] == 'system':
            self.llm.history[0]['content'] = full_system_context

    def _execute_action_sequence(self, action_matches, user_text: str, current_image, step_count: int) -> dict:
        """
        Executes extracted <ACTION> payloads with:
        - Blind-click visual grounding guard
        - Messaging Enter safety net
        - Permission Gate + multi-step goal preservation
        - Observation loop continuation (list_files, read_file, system_vitals, uia_list, get_active_window)
        - Closed-loop self-healing recovery on recoverable action failures
        """
        has_typed_in_turn = False
        is_messaging_turn = bool(re.search(r'\b(?:send|message|text|tell|whatsapp)\b', user_text, re.IGNORECASE))
        last_verified_speech = None

        for action_payload in action_matches:
            action_payload = action_payload.strip()

            panic_monitor = getattr(self, "panic_monitor", None)
            if panic_monitor and panic_monitor.abort_event.is_set():
                return {"status": "aborted", "speech": "Stopped immediately."}

            hud = getattr(self, "hud", None)
            if hud:
                hud.set_state("acting", action_payload)

            # 1. BLIND CLICK GUARD
            if action_payload.lower().startswith("click:") and not current_image:
                logger.info("👁️ Blind click intercepted! Capturing desktop for visual grounding...")
                return {
                    "status": "blind_click",
                    "active_image": self.vision.capture_screen(),
                    "llm_prompt": (
                        f"System Note: You attempted to click screen coordinates without inspecting the user's screen. "
                        f"A fresh screenshot has been captured and attached.\n"
                        f"User request: '{user_text}'.\n"
                        f"Now inspect the attached screen image, locate the exact target element or contact, "
                        f"and output the visually verified click coordinates or tool. Do NOT guess coordinates."
                    )
                }

            # 2. SAFETY GATE: Intercept immediate Enter after typing or during messaging turns
            is_enter_hotkey = action_payload.lower().strip() in (
                "hotkey: enter", "hotkey: return", "key: enter", "press_key: enter"
            )
            if (has_typed_in_turn or is_messaging_turn) and is_enter_hotkey:
                logger.info("🛡️ Messaging Safety Net: Intercepted immediate Enter after typing. Holding for confirmation.")
                result = {
                    "success": False,
                    "requires_permission": True,
                    "action_type": "hotkey",
                    "target": "send_message",
                    "param": "enter",
                    "message": "I've drafted that message in your chat. Please check the recipient on your screen—shall I hit send?"
                }
            else:
                judge = getattr(self, "safety_judge", None)
                if judge:
                    verdict = judge.evaluate(action_payload, user_text=user_text, confirmed=False)
                    if verdict.get("dry_run_block"):
                        if hud:
                            hud.set_state("dry_run", action_payload)
                            if verdict.get("action_type") == "click":
                                coords = re.findall(r'\d+', verdict.get("param", ""))
                                if len(coords) >= 2:
                                    hud.show_target_highlight(
                                        int(coords[0]), int(coords[1]),
                                        label=f"DRY-RUN ({coords[0]}, {coords[1]})",
                                        color="#f59e0b"
                                    )
                        return {
                            "status": "done",
                            "verified_speech": f"Dry-run preview: {verdict['reason']}"
                        }
                    if verdict.get("requires_permission"):
                        perm_result = {
                            "success": False,
                            "requires_permission": True,
                            "action_type": verdict["action_type"],
                            "target": verdict["param"] or action_payload,
                            "param": verdict["param"],
                            "message": f"Safety check: {verdict['reason']} Should I proceed?"
                        }
                        self.pending_permission = perm_result
                        self.pending_user_goal = user_text
                        if hud:
                            hud.set_state("permission", verdict["param"] or verdict["action_type"])
                        return {
                            "status": "permission",
                            "result": perm_result,
                            "speech": perm_result["message"]
                        }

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

            # 3. Permission Gate
            if result.get("requires_permission"):
                self.pending_permission = result
                self.pending_user_goal = user_text
                if hud:
                    hud.set_state("permission", result.get("target") or result.get("action_type", ""))
                return {
                    "status": "permission",
                    "result": result,
                    "speech": result.get("message", "I need your permission before proceeding.")
                }

            # 4. Failure handling with closed-loop self-healing retry
            if not result.get("success"):
                fail_msg = result.get("message", f"I was unable to complete the action for {action_payload}.")
                if self._is_recoverable_failure(step_count, result):
                    logger.info(f"🔄 Self-healing retry (step {step_count}) for failed action '{action_payload}': {fail_msg}")
                    return {
                        "status": "self_heal",
                        "llm_prompt": (
                            f"System Note: Action '{action_payload}' failed with error: '{fail_msg}'.\n"
                            f"Original user request: '{user_text}'.\n"
                            f"Diagnose what went wrong and either call an observation tool (such as list_files, "
                            f"get_active_window, uia_list, or <SCREEN>) to fix it and retry, or honestly explain the issue to the user without tool tags."
                        )
                    }
                return {"status": "error", "speech": fail_msg}

            # 5. Observation tools feed back into the LLM for the next autonomous step
            obs_prompt = self._format_observation_prompt(action_payload, result, user_text)
            if obs_prompt:
                return {"status": "observe", "llm_prompt": obs_prompt}

            # Track authoritative verified feedback for email/word actions
            if any(action_payload.lower().startswith(p) for p in ("draft_email", "email_draft", "email", "mail", "create_word_report", "word_report", "create_doc")):
                last_verified_speech = result.get("message")

        return {"status": "done", "verified_speech": last_verified_speech}

    def process_text_turn(self, user_text: str, max_steps: int = 5) -> dict:
        """
        Executes a complete multi-step text turn synchronously through the orchestrator's
        closed-loop pipeline (used for headless verification and E2E testing).
        """
        panic_monitor = getattr(self, "panic_monitor", None)
        if panic_monitor:
            panic_monitor.clear()

        if self._execute_pending_permission(user_text):
            return {"status": "permission_handled", "speech": "", "steps": 0}

        cmd_reply = self._handle_runtime_command(user_text)
        if cmd_reply:
            return {"status": "complete", "speech": cmd_reply, "steps": 0, "actions": []}

        llm_prompt = user_text
        active_image = self.vision.capture_screen() if self.vision.is_visual_request(user_text) else None
        cached_memory = self.memory.search_memory(user_text)
        step_count = 0
        final_speech = ""
        actions_trace = []

        while step_count < max_steps:
            if panic_monitor and panic_monitor.abort_event.is_set():
                return {"status": "aborted", "speech": "Stopped immediately.", "steps": step_count, "actions": actions_trace}
            step_count += 1
            self._build_system_context(cached_memory)
            current_image = active_image
            active_image = None

            chunks = []
            for chunk in self.llm.chat_stream(llm_prompt, image_bytes=current_image):
                if panic_monitor and panic_monitor.abort_event.is_set():
                    return {"status": "aborted", "speech": "Stopped immediately.", "steps": step_count, "actions": actions_trace}
                chunks.append(chunk)
            full_response = "".join(chunks)
            action_matches = re.findall(r'<ACTION>(.*?)</ACTION>', full_response, re.IGNORECASE | re.DOTALL)
            search_match = re.search(r'<SEARCH>(.*?)</SEARCH>', full_response, re.IGNORECASE | re.DOTALL)
            screen_match = re.search(r'<SCREEN>(.*?)</SCREEN>', full_response, re.IGNORECASE | re.DOTALL)
            memory_match = re.search(r'<MEMORY>(.*?)</MEMORY>', full_response, re.IGNORECASE | re.DOTALL)

            if memory_match:
                self.memory.save_memory(memory_match.group(1).strip())

            if action_matches:
                actions_trace.extend([a.strip() for a in action_matches])
                outcome = self._execute_action_sequence(action_matches, user_text, current_image, step_count)
                st = outcome["status"]
                if st == "aborted":
                    self._cleanup_history()
                    return {"status": "aborted", "speech": outcome["speech"], "steps": step_count, "actions": actions_trace}
                if st in ("blind_click", "observe", "self_heal"):
                    if outcome.get("active_image"):
                        active_image = outcome["active_image"]
                    llm_prompt = outcome["llm_prompt"]
                    continue
                if st in ("permission", "error"):
                    final_speech = outcome["speech"]
                    break
                final_speech = outcome.get("verified_speech") or self._clean_for_speech(full_response)
                break

            if search_match:
                query = search_match.group(1).strip()
                web_results = self.web_searcher.search(query)[:4000]
                llm_prompt = f"System Note: Web Search Results for '{query}':\n\n{web_results}\n\nAnswer cleanly without tool tags."
                continue

            if screen_match:
                visual_focus = screen_match.group(1).strip()
                active_image = self.vision.capture_screen()
                llm_prompt = f"System Note: Fresh screenshot captured. Answer '{user_text}'. Focus: {visual_focus}."
                continue

            final_speech = self._clean_for_speech(full_response)
            break

        self._cleanup_history()
        return {"status": "complete", "speech": final_speech, "steps": step_count, "actions": actions_trace}

    def run(self):
        """Main Event-Driven State Machine"""
        hud = getattr(self, "hud", None)
        panic_monitor = getattr(self, "panic_monitor", None)
        try:
            if hud:
                hud.start()
            if panic_monitor:
                panic_monitor.start()

            while True:
                user_text = ""
                if panic_monitor:
                    panic_monitor.clear()
                
                # ==========================================
                # STATE 1 & 2: WAKE & RECORD SPEECH
                # ==========================================
                if self.activation_mode == "push_to_talk":
                    combo_name = self.hotkey.key_combination.upper()
                    if hud:
                        hud.set_state("ready", f"Hold {combo_name}")
                    logger.info(f"\n[STATE: READY] Hold [{combo_name}] to talk (release to send)...")
                    if not self.hotkey.wait_for_press():
                        break  # Interrupted (Ctrl+C)
                        
                    # Play immediate start chirp
                    self.hotkey.play_start_chime()
                    if hud:
                        hud.set_state("listening", "Recording...")
                    logger.info(f"[STATE: RECORDING] Listening while [{combo_name}] is held...")
                    
                    # Record while the key combination is held down
                    audio = self.stt.record_push_to_talk(self.hotkey.is_pressed)
                    
                    # Play immediate stop chirp
                    self.hotkey.play_stop_chime()
                    
                    if len(audio) == 0:
                        logger.debug("Empty or micro-tap audio. Waiting again...")
                        continue
                        
                    if hud:
                        hud.set_state("transcribing", "Transcribing speech...")
                    logger.info("[STATE: TRANSCRIBING] Transcribing speech...")
                    user_text = self.stt.transcribe(audio)

                elif self.activation_mode == "wake_word":
                    if hud:
                        hud.set_state("ready", "Waiting for wake word")
                    logger.info("\n[STATE: LISTENING] Waiting for wake word...")
                    ww_detected = self.wake_word.listen_for_wake_word()
                    
                    if not ww_detected:
                        break  # User pressed Ctrl+C

                    short_greetings = ["Yes?", "I'm here.", "Listening.", "Go ahead."]
                    greeting = random.choice(short_greetings)
                    
                    if hud:
                        hud.set_state("listening", f"Wake word: {ww_detected}")
                    logger.info(f"\n[STATE: RECORDING] '{ww_detected}' detected! Acknowledging user...")
                    self.tts.speak(greeting)
                    self.tts.wait_until_finished()
                    time.sleep(0.2)
                    if hud:
                        hud.set_state("transcribing", "Transcribing speech...")
                    user_text = self.stt.listen_and_transcribe()

                else: # Default fallback to push_to_talk
                    combo_name = self.hotkey.key_combination.upper()
                    if hud:
                        hud.set_state("ready", f"Hold {combo_name}")
                    logger.info(f"\n[STATE: READY] Hold [{combo_name}] to talk...")
                    if not self.hotkey.wait_for_press():
                        break
                    self.hotkey.play_start_chime()
                    if hud:
                        hud.set_state("listening", "Recording...")
                    audio = self.stt.record_push_to_talk(self.hotkey.is_pressed)
                    self.hotkey.play_stop_chime()
                    if len(audio) == 0:
                        continue
                    if hud:
                        hud.set_state("transcribing", "Transcribing speech...")
                    user_text = self.stt.transcribe(audio)

                if not user_text.strip():
                    logger.warning("Did not catch any speech. Returning to ready.")
                    continue
                    
                logger.info(f"User asked: '{user_text}'")
                
                # Check if user is answering a pending permission request
                if self._execute_pending_permission(user_text):
                    continue

                # Check instant local runtime commands (e.g. Dry-Run toggle)
                cmd_reply = self._handle_runtime_command(user_text)
                if cmd_reply:
                    self.tts.speak(cmd_reply)
                    self.tts.wait_until_finished()
                    continue
                
                # ==========================================
                # STATE 3: THINKING & SPEAKING (Closed-Loop Agentic Engine)
                # ==========================================
                llm_prompt = user_text
                agent_loop = True
                audio_was_spoken = False
                step_count = 0
                max_agent_steps = 6
                self.tts.reset_turn_tracking()
                
                active_image = None
                if self.vision.is_visual_request(user_text):
                    if hud:
                        hud.set_state("vision", "Capturing screen")
                    logger.info("👁️ Screen vision triggered: capturing desktop screenshot...")
                    active_image = self.vision.capture_screen()
                
                cached_memory = self.memory.search_memory(user_text)
                
                while agent_loop and step_count < max_agent_steps:
                    if panic_monitor and panic_monitor.abort_event.is_set():
                        if hud:
                            hud.set_state("aborted", "Double-Esc Panic Stop")
                        break

                    agent_loop = False
                    step_count += 1
                    self._build_system_context(cached_memory)
                    if hud:
                        hud.set_state("thinking", user_text)
                    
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
                    
                    sentence_buffer = ""
                    deferred_speech_sentences = []
                    full_response = ""
                    in_code_block = False
                    
                    current_image = active_image
                    active_image = None
                    
                    interrupted = False
                    aborted_by_panic = False
                    for token in self.llm.chat_stream(llm_prompt, image_bytes=current_image):
                        if panic_monitor and panic_monitor.abort_event.is_set():
                            aborted_by_panic = True
                            break
                        if self.hotkey.is_pressed():
                            logger.info("⚡ User held [CTRL+ALT] while TANVI was responding! Triggering barge-in...")
                            interrupted = True
                            break
                        full_response += token
                        
                        backtick_count = full_response.count("```")
                        if backtick_count % 2 != 0 and not in_code_block:
                            in_code_block = True
                            if self._should_defer_speech(full_response):
                                deferred_speech_sentences.append("I have generated the code.")
                            else:
                                audio_q.put("I have generated the code.")
                                audio_was_spoken = True
                            sentence_buffer = ""
                        elif backtick_count % 2 == 0 and in_code_block:
                            in_code_block = False
                            sentence_buffer = ""
                        
                        if not in_code_block:
                            sentence_buffer += token
                            
                            m = re.search(r"^(.*?[.!?])(?:\s+|\n+)(.*)$", sentence_buffer, re.DOTALL)
                            while m:
                                complete_sent = m.group(1).strip()
                                sentence_buffer = m.group(2)
                                
                                if self._has_unclosed_tag(complete_sent):
                                    sentence_buffer = complete_sent + " " + sentence_buffer
                                    break
                                
                                clean = self._clean_for_speech(complete_sent)
                                if clean:
                                    # Defer TTS whenever the LLM has emitted a tool tag so we never speak premature promises
                                    if self._should_defer_speech(full_response):
                                        deferred_speech_sentences.append(clean)
                                    else:
                                        audio_q.put(clean)
                                        audio_was_spoken = True
                                
                                m = re.search(r"^(.*?[.!?])(?:\s+|\n+)(.*)$", sentence_buffer, re.DOTALL)
                    
                    # === End of LLM stream for this step ===
                    if aborted_by_panic:
                        self.tts.interrupt()
                        self._drain_audio_queue(audio_q)
                        audio_q.put(None)
                        tts_thread.join(timeout=0.5)
                        self.tts.reset_turn_tracking()
                        if hud:
                            hud.set_state("aborted", "Double-Esc Panic Stop")
                        break

                    if not interrupted:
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

                        if memory_match:
                            fact = memory_match.group(1).strip()
                            logger.info(f"🧠 AI initiated memory save: '{fact}'")
                            self.memory.save_memory(fact)

                        if action_matches:
                            outcome = self._execute_action_sequence(action_matches, user_text, current_image, step_count)
                            st = outcome["status"]

                            if st == "aborted":
                                self.tts.interrupt()
                                self._drain_audio_queue(audio_q)
                                audio_q.put(None)
                                tts_thread.join(timeout=0.5)
                                self.tts.reset_turn_tracking()
                                if hud:
                                    hud.set_state("aborted", "Double-Esc Panic Stop")
                                break

                            if st in ("blind_click", "observe", "self_heal"):
                                self._drain_audio_queue(audio_q)
                                audio_q.put(None)
                                tts_thread.join()
                                self.tts.wait_until_finished()
                                if outcome.get("active_image"):
                                    active_image = outcome["active_image"]
                                llm_prompt = outcome["llm_prompt"]
                                agent_loop = True
                                audio_was_spoken = False
                                continue

                            elif st in ("permission", "error"):
                                self._drain_audio_queue(audio_q)
                                self.tts.interrupt()
                                self.tts.reset_turn_tracking()
                                sentence_buffer = ""
                                deferred_speech_sentences.clear()
                                audio_q.put(outcome["speech"])
                                audio_was_spoken = True
                                if st == "error":
                                    logger.warning(f"⚠️ Action failed: '{outcome['speech']}'")

                            elif st == "done":
                                verified_override = outcome.get("verified_speech")
                                if verified_override:
                                    deferred_speech_sentences.clear()
                                    sentence_buffer = ""
                                    audio_q.put(verified_override)
                                    audio_was_spoken = True
                                else:
                                    for d_sent in deferred_speech_sentences:
                                        audio_q.put(d_sent)
                                        audio_was_spoken = True
                                    deferred_speech_sentences.clear()

                        elif search_match:
                            search_query = search_match.group(1).strip()
                            logger.info(f"🔍 AI initiated web search: '{search_query}'")
                            self._drain_audio_queue(audio_q)
                            audio_q.put("Let me check the web for that.")
                            audio_q.put(None)
                            tts_thread.join()
                            self.tts.wait_until_finished()
                            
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
                            audio_was_spoken = False
                            continue
                        
                        elif screen_match:
                            visual_focus = screen_match.group(1).strip()
                            if hud:
                                hud.set_state("vision", visual_focus)
                            logger.info(f"👁️ AI requested screen inspection: '{visual_focus}'")
                            self._drain_audio_queue(audio_q)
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
                        else:
                            for d_sent in deferred_speech_sentences:
                                audio_q.put(d_sent)
                                audio_was_spoken = True
                            deferred_speech_sentences.clear()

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

                    if hud and not self.pending_permission and (self.tts.is_active or not audio_q.empty()):
                        hud.set_state("speaking", user_text)
                    
                    # While speech is playing or queue is not empty, poll for user barge-in ([CTRL+ALT]) or Double-Esc Panic
                    while not interrupted and not aborted_by_panic and (self.tts.is_active or not audio_q.empty()):
                        if panic_monitor and panic_monitor.abort_event.is_set():
                            aborted_by_panic = True
                            break
                        if self.hotkey.is_pressed():
                            logger.info("⚡ User held [CTRL+ALT] while TANVI was speaking! Triggering instant interruption...")
                            interrupted = True
                            break
                        time.sleep(0.02)

                    if aborted_by_panic:
                        self.tts.interrupt()
                        self._drain_audio_queue(audio_q)
                        audio_q.put(None)
                        tts_thread.join(timeout=0.5)
                        self.tts.reset_turn_tracking()
                        if hud:
                            hud.set_state("aborted", "Double-Esc Panic Stop")
                        break
                        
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
            if panic_monitor:
                panic_monitor.stop()
            if hud:
                hud.stop()
            if self.wake_word:
                self.wake_word.cleanup()
            if hasattr(self, 'tts'):
                self.tts.stop()
