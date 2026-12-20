"""
src/tanvi/tasks/manager.py — Owns the running task and routes the user's speech while it runs.

  start_task(goal)            -> starts a TaskEngine in the background
  route(text)                 -> handles answers to the task's questions/approvals, progress
                                 questions, pause / resume / cancel, undo and "what did you find";
                                 returns None for anything else (the normal assistant answers it,
                                 with the task's status in its context, and can call task_control)
  control(command, detail)    -> what the assistant's task_control tool calls
  context_section()           -> the [ACTIVE TASK] / [TASK ENGINE] text for the system prompt

Desktop actions requested by the planner run through the existing ActionRunner, so ActionGate
rules, taint tracking and approval binding apply unchanged inside tasks.
"""

import re
import threading
import time
from typing import Any, Callable, Optional

from tanvi.actions.call import from_native_call
from tanvi.actions.registry import GLOBAL_ACTION_REGISTRY
from tanvi.tasks import fileops
from tanvi.tasks.analyst import DocumentAnalyst
from tanvi.tasks.confirm import (_ALLOWED_OPS, expected_operation, interpret_reply, mentioned_operations,
                                  yes_with_time_question)
from tanvi.tasks.engine import TaskEngine
from tanvi.tasks.scanner import DocumentScanner
from tanvi.tasks.state import TaskState, mark_interrupted_tasks
from tanvi.tasks.tools import (
    EXCLUDED_DESKTOP_ACTIONS, TASK_TOOL_NAMES, ApprovalRequest, TaskToolbox, ToolOutcome, task_tool_declarations,
)
from tanvi.utils.logger import get_logger

logger = get_logger("TaskManager")

_STATUS_RE = re.compile(
    r"\b(how (?:much|long|far|many)|progress|status|are you (?:done|finished|still)|what are you doing|"
    r"where are you|how is it going|time (?:will|is) (?:it|this))\b", re.IGNORECASE)
_PAUSE_RE = re.compile(r"^(?:please\s+)?(?:pause|hold on|wait a (?:minute|moment|sec(?:ond)?))\b(?: (?:the|this) task| it)?[.! ]*$", re.IGNORECASE)
_RESUME_RE = re.compile(r"^(?:please\s+)?(?:resume|continue|carry on|go on|keep going)\b(?: (?:the|this) task| with it)?[.! ]*$", re.IGNORECASE)
_CANCEL_RE = re.compile(
    r"^(?:(?:i\s+said|please|okay|ok|no)[,\s]+)*(?:cancel|stop|abort|quit|end)(?:\s+(?:the|this)\s+task|\s+it|\s+that|"
    r"\s+everything|\s+working|\s+now)?[.!,\s]*(?:(?:abort|cancel|stop)\s+(?:the|this)\s+task[.!\s]*)?$", re.IGNORECASE)
STOP_ACK = "Stopping now."
_PLAN_RE = re.compile(
    r"\b(?:what(?:\s+exactly)?\s+(?:are|will)\s+you\s+(?:going\s+to\s+)?do(?:ing)?|what'?s\s+(?:the|your)\s+plan|"
    r"how\s+(?:are|will)\s+you\s+(?:going\s+to\s+)?(?:do|find|sort|handle)|what\s+(?:are|will)\s+you\s+(?:look(?:ing)?|search(?:ing)?)\s+for|"
    r"which\s+files\s+(?:are|will)\s+you)\b", re.IGNORECASE)
_UNDO_RE = re.compile(r"^(?:please\s+)?(?:undo|revert|reverse)(?: (?:it|that|this|the last(?: (?:change|move|operation|one))?|everything|what you did))?[.! ]*$", re.IGNORECASE)
_SHOW_RE = re.compile(r"\b(?:(?:show|tell) me what you (?:found|did)|what did you (?:find|do)|which (?:ones|files) (?:did you|are they))\b", re.IGNORECASE)

RECENT_TASK_SECONDS = 30 * 60


class TaskBriefWords:
    @staticmethod
    def of(brief: dict) -> list:
        """Distinctive words of the running task's target (to recognise follow-ups about the same task)."""
        target = (brief or {}).get("target", "")
        return [w for w in re.findall(r"[a-z]{5,}", target.lower())]


class TaskManager:
    def __init__(
        self,
        *,
        llm_factory: Callable[[], Any],
        notify: Callable[[str], None],
        analyst_factory: Optional[Callable[[], DocumentAnalyst]] = None,
        scanner: Optional[DocumentScanner] = None,
        run_desktop: Optional[Callable[..., Any]] = None,
        include_desktop_tools: bool = True,
        is_dry_run: Optional[Callable[[], bool]] = None,
        planner_is_cloud: bool = True,
        goal_checker_factory: Optional[Callable[[], Any]] = None,
        require_brief: bool = True,
        memory=None,
    ):
        self.memory = memory  # TaskMemory: what was learned in earlier tasks (local only); None = off
        self.goal_checker_factory = goal_checker_factory
        self.require_brief = require_brief
        self.llm_factory = llm_factory
        self.notify = notify
        self.analyst_factory = analyst_factory or (lambda: DocumentAnalyst())
        self.scanner = scanner
        self.run_desktop = run_desktop
        self.include_desktop_tools = include_desktop_tools
        self.is_dry_run = is_dry_run or (lambda: False)
        self.planner_is_cloud = planner_is_cloud
        self.engine: Optional[TaskEngine] = None
        self.finished_at: float = 0.0
        self._pending_undo = None  # ApprovalRequest-like (kind 'undo') after a task ended
        self._lock = threading.Lock()
        # Startup: finish or report operations a crash interrupted; never resume old tasks or their grants
        self.recovery_note = ""
        try:
            notes = fileops.recover_interrupted_operations()
            interrupted = mark_interrupted_tasks()
            parts = notes + ([f"{interrupted} task(s) were interrupted by a restart and were not resumed."] if interrupted else [])
            self.recovery_note = " ".join(parts)
            if self.recovery_note:
                logger.warning(f"Recovery at startup: {self.recovery_note}")
        except Exception as e:
            logger.warning(f"Startup recovery check failed: {type(e).__name__}")

    def emergency_stop(self):
        """Panic switch: cancel the running task, drop every pending task approval, stop mid-operation."""
        self._pending_undo = None
        eng = self.engine
        if eng is not None:
            eng.pending = None
            eng.cancel()
            logger.warning("🛑 Task stopped by the panic switch.")

    # ── lifecycle ──
    @property
    def active(self) -> bool:
        return bool(self.engine and self.engine.state.active and self.engine.alive)

    @property
    def state(self) -> Optional[TaskState]:
        return self.engine.state if self.engine else None

    def _tool_declarations(self):
        decls = task_tool_declarations()
        if self.include_desktop_tools and self.run_desktop is not None:
            for d in GLOBAL_ACTION_REGISTRY.to_tool_declarations():
                if d["name"] not in EXCLUDED_DESKTOP_ACTIONS and d["name"] not in TASK_TOOL_NAMES:
                    decls.append(d)
        return decls

    def start_task(self, goal: str) -> str:
        goal = (goal or "").strip()
        if not goal:
            return "What would you like me to do?"
        with self._lock:
            if self.active:
                import difflib

                cur = self.engine.state.goal
                same = difflib.SequenceMatcher(None, cur.lower(), goal.lower()).ratio() > 0.5 or any(
                    w in goal.lower() for w in (TaskBriefWords.of(self.engine.state.brief)))
                if same:  # the user is asking about the task, not for a new one: explain it
                    return self.plan_text()
                return (f"I'm still working on: {cur}. Say cancel to stop it first, or tell me how to change it. "
                        f"{self.status_text()}")
            state = TaskState(goal=goal)
            toolbox = TaskToolbox(state, scanner=self.scanner or DocumentScanner(), analyst=self.analyst_factory(),
                                  desktop_executor=self._desktop_executor(state) if self.run_desktop else None,
                                  is_dry_run=self.is_dry_run, planner_is_cloud=self.planner_is_cloud,
                                  speak=self.notify, require_brief=self.require_brief, memory=self.memory)
            checker = self.goal_checker_factory() if self.goal_checker_factory else None
            self.engine = TaskEngine(state, self.llm_factory(), toolbox, self._tool_declarations(),
                                     notify=self.notify, on_finish=self._on_finish, goal_checker=checker)
            self._pending_undo = None
            self.engine.start()
        logger.info(f"🧭 Task {state.task_id} started.")
        return "On it. I'll work on that in the background and keep you posted."

    def _on_finish(self, engine: TaskEngine):
        self.finished_at = time.monotonic()

    def _desktop_executor(self, state: TaskState):
        def _run(name: str, args: dict) -> ToolOutcome:
            try:
                call = from_native_call({"name": name, "args": args})
            except ValueError as e:
                return ToolOutcome(f"Invalid call: {e}", ok=False)
            if call.spec is None:
                return ToolOutcome(f"Unknown tool '{name}'.", ok=False)
            outcome = self.run_desktop(call, state)
            status = getattr(getattr(outcome, "status", None), "value", "")
            if outcome is None:
                return ToolOutcome("The desktop controller is unavailable.", ok=False)
            if getattr(outcome, "tainted", False):
                state.tainted = True
            if status == "permission":
                return ToolOutcome(outcome.speech or "I need your permission for that.", desktop_pending=True)
            if status in ("observe", "self_heal", "blind_click"):
                return ToolOutcome(outcome.llm_prompt or "Observed.", image=outcome.active_image)
            if status in ("error", "aborted"):
                return ToolOutcome(outcome.speech or "That action failed.", ok=False)
            text = outcome.verified_speech or outcome.speech or "Done."
            state.record(name, text)
            return ToolOutcome(text)
        return _run

    # ── speech routing ──
    def owns_store_approval(self) -> bool:
        return bool(self.engine and self.engine.awaiting_desktop and self.engine.alive)

    def deliver_desktop_result(self, result: Optional[dict]):
        if self.engine and self.engine.awaiting_desktop:
            self.engine.deliver_desktop_result(result)

    def status_text(self) -> str:
        st = self.state
        if st is None:
            return "I'm not working on any task right now."
        if st.status == "awaiting_user" and st.pending_question:
            return f"I'm waiting for your answer: {st.pending_question}"
        if st.status == "paused":
            return f"The task is paused. Say continue to resume: {st.goal}."
        if st.active:
            prog = st.progress_text()
            if prog:
                return f"Still working. {prog}."
            last = st.log[-1]["summary"] if st.log else ""
            return f"Still working on it. Last step: {last}." if last else "Still working on it; I've just started."
        return st.final_report or f"The last task is {st.status}."

    def _recent(self) -> bool:
        if self.engine is None:
            return False
        return self.active or time.time() - self.engine.state.updated_at < RECENT_TASK_SECONDS

    def route(self, text: str) -> Optional[str]:
        """Returns what to say if the task handled this utterance ("" = handled silently), else None."""
        t = (text or "").strip()
        if not t or not self._recent():
            return None
        eng = self.engine

        if self._pending_undo is not None:
            req = self._pending_undo
            decision, msg = interpret_reply(t, req)
            if req.expired() or decision is None:
                self._pending_undo = None
            elif decision == "conflict":
                return msg
            elif decision == "condition":
                return f"{msg} Say yes to undo exactly as I asked, or no."
            else:
                self._pending_undo = None
                if decision == "no":
                    return "Okay, I'll leave everything as it is."
                if self.is_dry_run():
                    return "Dry-run is on, so I didn't undo anything."
                ok, out = fileops.undo_operation(req.payload)
                return out

        if self.active:
            with eng.state._lock:  # the user's own words: a correction is only remembered if they said it
                eng.state.user_said.append(t)

        if self.active and eng.pending is not None:
            req = eng.pending
            if _CANCEL_RE.match(t):  # cancelling the task always wins over answering the approval
                eng.cancel()
                return STOP_ACK
            combined = self._yes_plus_question(t, req)
            if combined is not None:
                return combined
            if req.kind == "question":
                eng.answer("answer", t)
                return ""
            # The whole utterance is interpreted first: a restriction or refusal is never lost to a question
            decision, msg = interpret_reply(t, req)
            if decision is None and _PLAN_RE.search(t):
                return f"{self.plan_text()} First I need your answer: {req.question}"
            if decision is None and _STATUS_RE.search(t):
                est = f" {req.estimate_text}" if getattr(req, "estimate_text", "") else ""
                return f"I'm waiting for your answer: {req.question}{est}"
            if decision == "yes":
                eng.answer("yes")
                return ""
            if decision == "no":
                eng.answer("no", t)
                return "Okay, I'll keep everything on this computer." if req.kind == "cloud" else "Okay, I won't."
            if decision in ("conflict", "condition"):
                # Not an unconditional yes: the request is withdrawn (a later "yes" can't run the old version) and
                # the planner gets the user's exact words to rework it before asking again
                eng.withdraw(t)
                base = msg if decision == "condition" else "That isn't what I asked, so I haven't done anything."
                return f"{base} I'll take that into account and ask again if it's still needed."
            return None  # something else: the assistant answers it; the question stays pending

        if self.active:
            if eng.awaiting_desktop:
                if _STATUS_RE.search(t):
                    return self.status_text()
                return None  # the normal approval flow handles yes/no and reports back to the task
            if _CANCEL_RE.match(t):
                eng.cancel()
                return STOP_ACK
            if _PAUSE_RE.match(t):
                eng.pause()
                return "Paused. Say continue when you want me to carry on."
            if _RESUME_RE.match(t):
                eng.resume()
                return "Continuing."
            if _PLAN_RE.search(t):
                return self.plan_text()
            if _STATUS_RE.search(t):
                return self.status_text()

        st = self.state
        if st is not None and _UNDO_RE.match(t):
            if self.active:
                eng.add_user_update("The user asked to undo the last file operation of this task.")
                return "Okay, I'll undo the last change as part of the task."
            undoable = [op for op in st.operations if (rec := fileops.load_operation(op)) and not rec.undone]
            if not undoable:
                return "There's nothing from the last task to undo."
            rec = fileops.load_operation(undoable[-1])
            n = sum(1 for i in rec.items if i.status == "done")
            q = (f"Undo the last {rec.kind} of {n} file{'s' if n != 1 else ''}?" if rec.items else "Undo creating that folder?")
            self._pending_undo = ApprovalRequest("undo", q, rec.op_id, frozenset({"it", "go", "do", "that"}),
                                                 tool_name="undo_operation", ttl_seconds=60)
            return q
        if st is not None and _SHOW_RE.search(t):
            return self.findings_text()
        if _RESUME_RE.match(t) and self.active:
            eng.resume()
            return "Continuing."
        return None

    def _yes_plus_question(self, text: str, req) -> Optional[str]:
        """'Yes, and how long will it take?' -> approve AND answer. Only a plain yes plus a question about
        duration qualifies; privacy preferences ('keep it local') or restrictions go through interpret_reply."""
        if req.kind == "question" or not yes_with_time_question(text):
            return None
        if req.kind == "cloud" and has_local_intent(text):
            return None
        if mentioned_operations(text) - _ALLOWED_OPS.get(expected_operation(req), set()):
            return None
        self.engine.answer("yes")
        est = getattr(req, "estimate_text", "")
        return f"Okay, starting now. {est}".strip() if est else "Okay, starting now. I'll tell you how long once I've measured the first files."

    def plan_text(self) -> str:
        st = self.state
        if st is None:
            return "I'm not working on any task right now."
        brief = getattr(st, "brief", None) or {}
        parts = []
        if brief.get("objective"):
            parts.append(f"The goal: {brief['objective']}.")
        if brief.get("target") and brief.get("likely_forms"):
            parts.append(f"I'm looking for {brief['target']} in these forms: {', '.join(brief['likely_forms'][:6])}.")
        if brief.get("scope"):
            parts.append(f"Where: {', '.join(brief['scope'][:4])}.")
        if st.plan:
            parts.append("Steps: " + "; ".join(st.plan[:6]) + ".")
        if brief.get("deliverable"):
            parts.append(f"When I'm done: {brief['deliverable']}.")
        prog = st.progress_text()
        if prog and st.active:
            parts.append(f"Right now: {prog}.")
        return " ".join(parts) or f"I'm working on: {st.goal}. I'm still working out the plan."

    def findings_text(self) -> str:
        st = self.state
        if st is None:
            return "I haven't done any task yet."
        parts = []
        for rs in st.result_sets.values():
            if rs.kind == "classification":
                matches = [it["path"] for it in rs.items if it.get("verdict") == "match"]
                possible = [it["path"] for it in rs.items if it.get("verdict") == "possible"]
                names = ", ".join(p.rsplit("\\", 1)[-1] for p in matches[:6])
                parts.append(f"For {rs.meta.get('label', 'your request')}: {len(matches)} matches"
                             + (f", including {names}" if names else "")
                             + (f"; {len(possible)} possible" if possible else "") + ".")
        if not parts:
            return st.final_report or self.status_text()
        return " ".join(parts)

    # ── assistant-facing ──
    def control(self, command: str, detail: str = "") -> str:
        cmd = (command or "").strip().lower()
        if cmd in ("start", "new"):
            return self.start_task(detail)
        if not self.active:
            if cmd in ("status", "findings", "show"):
                return self.findings_text() if cmd != "status" else self.status_text()
            return "There's no task running right now."
        eng = self.engine
        if cmd in ("update", "change", "add", "modify"):
            if detail.strip():
                eng.add_user_update(detail.strip())
                return "Got it, I'll take that into account."
            return "What should I change?"
        if cmd == "pause":
            eng.pause()
            return "Paused."
        if cmd in ("resume", "continue"):
            eng.resume()
            return "Continuing."
        if cmd in ("cancel", "stop"):
            eng.cancel()
            return "Cancelling the task."
        if cmd in ("status", "progress"):
            return self.status_text()
        if cmd in ("findings", "show"):
            return self.findings_text()
        return "I can update, pause, resume, cancel or report on the task."

    def context_section(self) -> str:
        if self.active or (self.engine and self._recent()):
            st = self.state
            lines = [f"[ACTIVE TASK] Goal: {st.goal}", f"Status: {st.status}."]
            if st.brief:
                lines.append(f"Understood as: {self.plan_text()}")
            prog = st.progress_text()
            if prog:
                lines.append(f"Progress: {prog}.")
            lines.append("Answer the user's questions about this task (what you are doing, how long, what you found) "
                         "from this section; never call start_task again for the same task.")
            if st.pending_question:
                lines.append(f"Waiting for the user's answer to: {st.pending_question}")
            if st.final_report and not st.active:
                lines.append(f"Result: {st.final_report}")
            lines.append(
                "If the user's message changes or adds to this task (e.g. 'also include Documents', 'skip the "
                "certificates'), call task_control with command 'update' and their words. For status, call "
                "task_control 'status'. If the message is unrelated, just answer it normally."
            )
            return "\n".join(lines)
        return (
            "[TASK ENGINE] For any request that needs several steps or covers many files or apps — going through "
            "documents to find, sort, summarize or total things by their content; organizing files; multi-app "
            "workflows — call start_task with the user's goal in their own words, and do not attempt the steps "
            "yourself. For a single simple action, use the normal tools."
        )
