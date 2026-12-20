"""
src/tanvi/tasks/verify.py — The goal check: is the user's goal actually achieved? If not, what is missing?

Runs whenever the planner says it is done (finish_task or a plain-text ending). Two layers:

1. Deterministic checks (always, no model): evidence the records can prove or disprove for any task —
   claims without matching operations, unscanned candidates from the survey, scans that didn't cover
   everything, failed or skipped operations, uncertain results nobody reported.
2. A goal checker (a separate model call with a fresh context, no tools): given the brief, the success
   checks and a compact evidence record, it answers achieved / unmet / next steps / question for the user.
   It judges only from the evidence, never from the planner's own claims.

If the goal is not met, the engine sends the planner back with exactly what is missing (bounded rounds).
Works for any task (files, apps, browser, messages): the evidence is the task log and results.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from tanvi.utils.logger import get_logger

logger = get_logger("GoalCheck")

MAX_VERIFY_ROUNDS = 3

CHECKER_PROMPT = """You are the goal checker of a desktop assistant. Decide strictly from the EVIDENCE whether the
user's goal has been achieved. The planner's own summary is a claim, not evidence.

USER GOAL (their words): {goal}
TASK BRIEF: {brief}
PLANNER'S FINAL SUMMARY (claim): {summary}

EVIDENCE (tool results and records, newest last):
{evidence}

Rules:
- achieved=true only if every success check is supported by the evidence, or a check is impossible and the
  summary says so honestly (then put it under 'unmet' with the reason and set achieved=false unless the user
  must decide, in which case set needs_user).
- If part of the scope was never examined (e.g. candidates not scanned), the goal is not achieved yet.
- Uncertain items ("needs review") do NOT block success once the summary tells the user about them, or once
  the user declined acting on them (see 'declined' in the evidence). Never ask for an uncertain item to be
  acted on again after the user declined it; respecting that decision is part of achieving the goal.
- Partly read documents, files skipped or changed after approval, and incomplete scans are NOT full coverage.
- For EVERY success check in the brief, give one entry in "checks": met=true only with concrete evidence
  quoted from the EVIDENCE above (a set id, a count, an operation record); otherwise met=false.
- achieved=true only if every check is met; then "unmet" must be empty.
- next_steps must be concrete actions with the available tools, not advice to the user.
- needs_user: a short question only if progress truly requires the user's decision; otherwise "".
Reply with JSON only: {{"checks": [{{"check": "...", "met": true|false, "evidence": "..."}}], "achieved": true|false,
"unmet": ["..."], "next_steps": ["..."], "needs_user": ""}}"""


@dataclass
class GoalVerdict:
    achieved: bool
    unmet: List[str] = field(default_factory=list)
    next_steps: List[str] = field(default_factory=list)
    needs_user: str = ""
    source: str = "deterministic"
    unverified: bool = False  # the check itself could not be done: never treated as success


def evidence_record(state, toolbox, limit: int = 60) -> str:
    lines = []
    for e in state.log[-limit:]:
        lines.append(f"[{'ok' if e.get('ok') else 'FAILED'}] {e.get('tool')}: {e.get('summary')}")
    for rs in state.result_sets.values():
        meta = rs.meta or {}
        if rs.kind == "scan":
            line = f"set {rs.set_id} (scan): counts={meta.get('counts')} complete={meta.get('complete')}"
            if not meta.get("complete", True):
                line += f" (NOT complete: {meta.get('incomplete_reason') or 'unknown'})"
            if meta.get("partly_read"):
                line += f"; {meta['partly_read']} documents only partly read (long, or OCR incomplete)"
            if meta.get("changed_after_approval"):
                line += f"; {meta['changed_after_approval']} files changed after approval and were not read"
            if meta.get("skipped_reasons"):
                line += f"; skipped: {meta['skipped_reasons']}"
            lines.append(line)
        elif rs.kind == "classification":
            stale = sum(1 for it in rs.items if it.get("stale"))
            lines.append(f"set {rs.set_id} (classification '{meta.get('label')}'): counts={meta.get('counts')} "
                         f"needs_review={meta.get('needs_review')} not_judged={meta.get('not_judged') or {}}"
                         + (f" outdated_verdicts={stale} (files changed since)" if stale else ""))
        elif rs.kind == "candidates":
            lines.append(f"set {rs.set_id} (survey candidates): {len(rs.items)} candidates of "
                         f"{meta.get('total_files')} files; excluded={meta.get('excluded')}")
    done = toolbox._done_counts() if toolbox is not None else {}
    if done:
        lines.append(f"verified file operations (journal): {done}")
    return "\n".join(lines) or "(no evidence recorded)"


def deterministic_problems(state, toolbox, summary: str) -> List[str]:
    problems = []
    if toolbox is not None:
        problems += [f"unsupported claim: {p}" for p in toolbox.unsupported_claims(summary)]
    scanned = set()
    for rs in state.result_sets.values():
        if rs.kind == "scan":
            scanned.update(it.get("path") for it in rs.items)
    for rs in state.result_sets.values():
        if rs.kind == "candidates" and rs.items:
            never = [it for it in rs.items if it["path"] not in scanned]
            if scanned and never:
                kinds = {}
                for it in never:
                    kinds[it.get("kind", "file")] = kinds.get(it.get("kind", "file"), 0) + 1
                desc = ", ".join(f"{n} {k}s" for k, n in kinds.items())
                problems.append(f"{len(never)} candidate files from {rs.set_id} were never examined ({desc}); "
                                f"scan them (scan_documents from_set='{rs.set_id}') or explain why they can't be relevant")
            elif not scanned and state.brief and _looks_like_file_goal(state.brief):
                problems.append(f"no candidates from {rs.set_id} were examined at all")
    if state.brief and _changes_files(state.brief) and not _dry_run(state):
        confirmed = sum((rs.meta or {}).get("counts", {}).get("match", 0)
                        for rs in state.result_sets.values() if rs.kind == "classification")
        done = toolbox._done_counts() if toolbox is not None else {}
        declined = any(not e.get("ok") and str(e.get("summary", "")).startswith(("declined", "not asked again"))
                       for e in state.log)
        in_place = any(e.get("ok") and str(e.get("summary", "")).startswith("nothing to do") for e in state.log)
        if confirmed and not any(done.get(k) for k in ("move", "copy", "rename")) and not declined and not in_place:
            problems.append(f"the goal changes files and {confirmed} confirmed match(es) were found, but no file "
                            "operation was completed; carry it out (the user approves the exact list) or explain why not")
    if toolbox is not None:
        assessment = toolbox.assessment()
        for note in assessment["notes"]:
            if "need your review" in note and "review" not in (summary or "").lower():
                problems.append(f"{note}, but the summary doesn't tell the user; do NOT move or change them — "
                                "mention them in the finish_task summary as needing the user's review")
    return problems


def _looks_like_file_goal(brief: dict) -> bool:
    return bool(brief.get("likely_forms"))


_CHANGE_RE = re.compile(r"\b(?:move|moved|moving|copy|copied|rename|renamed|organi[sz]e|sort|put\s+(?:all\s+)?\w*\s*(?:\w+\s+)?(?:in|into))\b")


def _changes_files(brief: dict) -> bool:
    """The deliverable requires files to be moved, copied or renamed (not just found or reported)."""
    text = " ".join([str(brief.get("objective", "")), str(brief.get("deliverable", ""))]
                    + [str(x) for x in brief.get("success_checks", []) or []]).lower()
    return bool(_CHANGE_RE.search(text)) and _looks_like_file_goal(brief)


def _dry_run(state) -> bool:
    return any(e.get("tool") == "dry_run" for e in state.log)


def _parse(raw: str) -> Optional[dict]:
    """Strict: a JSON object whose 'achieved' is a real boolean and whose lists hold strings. Anything else: None."""
    raw = (raw or "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("achieved"), bool):
        return None  # "false", "yes", 1, null ... are not answers
    for key in ("unmet", "next_steps"):
        val = obj.get(key, [])
        if val is None:
            val = []
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            return None
        obj[key] = [x.strip() for x in val if x.strip()]
    if not isinstance(obj.get("needs_user", ""), (str, type(None))):
        return None
    checks = obj.get("checks", [])
    if checks is None:
        checks = []
    if not isinstance(checks, list):
        return None
    clean = []
    for c in checks:
        if not isinstance(c, dict) or not isinstance(c.get("met"), bool):
            return None
        clean.append({"check": str(c.get("check") or "").strip(), "met": c["met"],
                      "evidence": str(c.get("evidence") or "").strip()})
    obj["checks"] = clean
    return obj


_PLACEHOLDER_EVIDENCE = {"n/a", "na", "none", "nothing", "unknown", "unverified", "todo", "tbd", "pending"}
_CHECK_STOPWORDS = frozenset({
    "a", "an", "the", "all", "every", "any", "and", "or", "in", "on", "at", "to", "for", "of", "from", "into",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "it", "no", "not", "none", "only", "found",
})


def _check_tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _CHECK_STOPWORDS}


def _check_matches(returned: str, expected: str) -> bool:
    rn = " ".join(re.findall(r"[a-z0-9]+", (returned or "").lower()))
    en = " ".join(re.findall(r"[a-z0-9]+", (expected or "").lower()))
    if not rn or not en:
        return False
    if rn == en or en in rn or rn in en:
        return True
    rt, et = _check_tokens(returned), _check_tokens(expected)
    if not rt or not et:
        return False
    inter = rt & et
    return len(inter) / len(et) >= 0.6 and len(inter) / len(rt | et) >= 0.4


def _valid_evidence(text: str) -> bool:
    s = (text or "").strip().lower()
    if not s or s in _PLACEHOLDER_EVIDENCE:
        return False
    return bool(re.search(r"[a-z0-9]", s))


def _unmatched_checks(checks: List[dict], expected_checks: List[str]) -> Optional[str]:
    """One-to-one matching between brief success_checks and checker items; rejects duplicates and unrelated items."""
    seen_titles = set()
    for c in checks:
        norm = " ".join(re.findall(r"[a-z0-9]+", (c.get("check") or "").lower()))
        if norm and norm in seen_titles:
            return "duplicate success check in goal-checker answer"
        if norm:
            seen_titles.add(norm)
    if not expected_checks:
        return None if len(checks) >= 1 and len(seen_titles) == len(checks) else "the goal checker did not name every success check"
    used = set()
    for c in checks:
        match_idx = next((i for i, exp in enumerate(expected_checks)
                          if i not in used and _check_matches(c.get("check", ""), exp)), None)
        if match_idx is None:
            return "the goal checker returned duplicate or unrelated checks instead of matching each success check"
        used.add(match_idx)
    if len(used) != len(expected_checks):
        return "the goal checker did not verify every success check one-to-one"
    return None


class GoalChecker:
    def __init__(self, check_fn: Optional[Callable[[str], str]] = None):
        self.check_fn = check_fn  # prompt -> JSON text, from a separate model call (no tools, fresh context)

    def verify(self, state, toolbox, summary: str) -> GoalVerdict:
        problems = deterministic_problems(state, toolbox, summary)
        if problems:
            return GoalVerdict(False, problems, [p.split(";")[-1].strip() for p in problems], source="deterministic")
        if self.check_fn is None:  # nothing can confirm the success checks: never reported as success
            return GoalVerdict(False, ["no goal checker was available, so the result could not be verified"],
                               source="no checker", unverified=True)
        prompt = CHECKER_PROMPT.format(
            goal=state.goal, brief=json.dumps(state.brief or {}, ensure_ascii=False)[:2500],
            summary=(summary or "")[:800], evidence=evidence_record(state, toolbox)[:9000])
        try:
            parsed = _parse(self.check_fn(prompt))
        except Exception as e:
            logger.warning(f"Goal checker unavailable ({type(e).__name__}).")
            return GoalVerdict(False, ["the goal checker was unavailable, so the result could not be verified"],
                               source="checker unavailable", unverified=True)
        if parsed is None:
            return GoalVerdict(False, ["the goal checker gave no valid answer, so the result could not be verified"],
                               source="checker answer invalid", unverified=True)
        expected_checks = [str(c).strip() for c in (state.brief or {}).get("success_checks", []) if str(c).strip()]
        checks = parsed["checks"]
        failed = [c["check"] or "a success check" for c in checks if not c["met"]]
        needs_user = str(parsed.get("needs_user") or "").strip()
        if parsed["achieved"] is True:
            if parsed["unmet"] or failed or needs_user or parsed["next_steps"]:
                # Contradictory: "achieved" alongside unmet checks, next steps or a question for the user
                unmet = list(parsed["unmet"]) + [f"not met: {f}" for f in failed]
                if needs_user:
                    unmet.append(f"needs user clarification: {needs_user}")
                if parsed["next_steps"] and not unmet:
                    unmet.append("next steps remain unfinished")
                return GoalVerdict(False, unmet, parsed["next_steps"], needs_user,
                                   source="checker (contradictory answer)")
            mismatch = _unmatched_checks(checks, expected_checks)
            if mismatch or any(not _valid_evidence(c["evidence"]) for c in checks):
                return GoalVerdict(False, [mismatch or "the goal checker did not give evidence for every success check, so the "
                                           "result could not be verified"], source="checker without evidence",
                                   unverified=True)
            return GoalVerdict(True, source="checker")
        unmet = parsed["unmet"] or [f"not met: {f}" for f in failed] or [
            "the goal checker found the goal not achieved but gave no reason"]
        return GoalVerdict(False, unmet, parsed["next_steps"], needs_user, source="checker")
