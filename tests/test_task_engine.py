"""
tests/test_task_engine.py — M0–M4: the general task engine, document pipeline, native file operations,
task-scoped approvals, interruption routing and verified reporting. Offline: scripted planner, fake
judges, temp folders (tests/conftest.py keeps task data out of data/tasks).
"""

import re
import json
import os
import shutil
import threading
import time
from unittest.mock import MagicMock

import pytest

from tanvi.tasks import fileops
from tanvi.tasks.analyst import Criteria, DocInput, DocumentAnalyst, aggregate, parse_number
from tanvi.tasks.benchmark import BENCHMARK_TASKS, build_corpus, score
from tanvi.tasks.engine import TaskEngine
from tanvi.tasks.extract import extract_document
from tanvi.tasks.manager import TaskManager
from tanvi.tasks.scanner import DocumentScanner
from tanvi.tasks.scope import resolve_root, walk_files
from tanvi.tasks.state import TaskState
from tanvi.tasks.tools import TaskToolbox, task_tool_declarations


# ───────────────────────────── fixtures ─────────────────────────────

@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    folder = os.path.join(root, "docs")
    corpus = build_corpus(folder, seed=7, include_scans=True)
    return folder, corpus


@pytest.fixture(scope="session")
def scan_report(corpus_dir):
    folder, _ = corpus_dir
    return DocumentScanner().scan([folder])


@pytest.fixture
def work_copy(corpus_dir, tmp_path):
    folder, corpus = corpus_dir
    dest = os.path.join(tmp_path, "Downloads")
    shutil.copytree(folder, dest)
    return dest, corpus


def _docs(report):
    ok = [r for r in report.records if r.status == "ok"]
    return [DocInput(str(i), r.name, r.text) for i, r in enumerate(ok)], {str(i): r.name for i, r in enumerate(ok)}


# ───────────────────────────── M1: scanning accounts for every file ─────────────────────────────

def test_scan_accounts_for_every_eligible_file(scan_report, corpus_dir):
    _, corpus = corpus_dir
    c = scan_report.counts()
    assert scan_report.accounted() and scan_report.complete()
    assert c["eligible"] == len(corpus.files)  # every document-type file, nothing silently dropped
    assert c["readable"] + c["empty"] + c["unreadable"] + c["skipped"] == c["eligible"]
    names = {r.name: r for r in scan_report.records}
    assert "setup.exe" not in names and "photos.zip" not in names  # not documents: not eligible


def test_unreadable_files_are_reported_with_reasons(scan_report):
    by = {r.name: r for r in scan_report.records}
    assert by["corrupt.pdf"].status == "unreadable" and "damaged" in by["corrupt.pdf"].reason
    assert by["locked_resume.pdf"].status == "unreadable" and "password" in by["locked_resume.pdf"].reason
    assert by["empty.txt"].status == "empty"
    assert by["legacy.doc"].status == "unreadable" and ".doc" in by["legacy.doc"].reason
    assert by["passwords.txt"].status == "skipped" and "secrets" in by["passwords.txt"].reason


def test_scanned_pdfs_are_read_with_ocr(scan_report):
    by = {r.name: r for r in scan_report.records}
    for name in ("scan_0042.pdf", "IMG_2231.pdf"):
        assert by[name].status == "ok", by[name].reason
        assert by[name].method == "pdf+ocr"
        assert "education" in by[name].text.lower()


def test_ocr_glued_words_are_separated_and_signals_still_match():
    """Live-run regression: OCR returned 'Lastdateforsubmissionofform:2January2027' and the deadline was missed."""
    from tanvi.tasks.analyst import _phrase_hits
    from tanvi.tasks.extract import unglue_ocr

    fixed = unglue_ocr("Lastdateforsubmissionofform:2January2027 Examinationfee:Rs.1800 on the 2nd")
    assert "2 January 2027" in fixed and "2nd" in fixed
    assert parse_number("Examinationfee: Rs.1800") == 1800.0
    assert _phrase_hits(["last date for submission", "examination fee"], fixed.lower()) == ["last date for submission", "examination fee"]


def test_scan_is_not_limited_to_a_sample(tmp_path):
    for i in range(130):
        with open(tmp_path / f"note_{i:03d}.txt", "w") as fh:
            fh.write(f"note number {i}")
    rep = DocumentScanner(workers=8).scan([str(tmp_path)])
    assert rep.counts()["readable"] == 130 and rep.complete()


def test_cancelled_scan_still_accounts_for_every_file(tmp_path):
    for i in range(40):
        (tmp_path / f"n{i}.txt").write_text("x" * 50)
    cancel = threading.Event()
    seen = []

    def slow_extract(path, **kw):
        seen.append(path)
        if len(seen) == 5:
            cancel.set()
        return extract_document(path)

    rep = DocumentScanner(workers=1, extractor=slow_extract).scan([str(tmp_path)], cancel=cancel)
    assert rep.accounted() and rep.cancelled and not rep.complete()
    assert any(r.reason == "cancelled" for r in rep.records)


def test_denied_location_is_reported_not_silently_ignored():
    rep = DocumentScanner().scan([r"C:\Windows\System32"])
    assert rep.denied_roots and not rep.complete()


def test_resolve_root_refuses_system_and_unknown_folders():
    assert resolve_root(r"C:\Windows")[0] is None
    assert resolve_root(r"C:\Program Files")[0] is None
    assert resolve_root("definitely_not_a_real_folder_xyz")[0] is None
    path, err = resolve_root("Downloads")
    assert err is None and path.lower().endswith("downloads")


def test_extraction_cache_skips_unchanged_and_rereads_changed(tmp_path):
    from tanvi.tasks.doc_index import DocumentIndex

    f = tmp_path / "a.txt"
    f.write_text("first version")
    calls = []

    def counting(path, **kw):
        calls.append(path)
        return extract_document(path)

    idx = DocumentIndex(tmp_path / "idx.sqlite")
    sc = DocumentScanner(index=idx, extractor=counting)
    sc.scan([str(tmp_path)], extensions=[".txt"])
    rep2 = sc.scan([str(tmp_path)], extensions=[".txt"])
    assert len(calls) == 1 and rep2.from_cache == 1
    time.sleep(0.01)
    f.write_text("second, longer version")
    rep3 = sc.scan([str(tmp_path)], extensions=[".txt"])
    assert len(calls) == 2 and "second" in rep3.records[0].text
    idx.close()


# ───────────────────────────── M1: content-based, category-agnostic analysis ─────────────────────────────

@pytest.mark.parametrize("task", list(BENCHMARK_TASKS))
def test_local_screening_baseline_on_four_different_tasks(scan_report, corpus_dir, task):
    """Same code, four unrelated criteria. Signals-only baseline (the judge model raises precision further)."""
    _, corpus = corpus_dir
    docs, names = _docs(scan_report)
    res = DocumentAnalyst(judge=None).classify(BENCHMARK_TASKS[task]["criteria"], docs)
    m = {names[k] for k, j in res.items() if j.verdict == "match"}
    p = {names[k] for k, j in res.items() if j.verdict == "possible"}
    s = score(m, p, corpus.truth(task))
    assert s["recall_incl_possible"] >= 0.9, s
    assert s["precision"] >= 0.8, s


def _fake_judge(rule):
    """A judge that answers from the excerpt with `rule(text) -> verdict`, in the real JSON format."""
    def _call(prompt):
        import re
        out = []
        for doc_id, body in re.findall(r'<document id="([^"]+)"[^>]*>\n(.*?)\n</document>', prompt, re.DOTALL):
            out.append({"id": doc_id, "verdict": rule(body), "confidence": 0.9, "reason": "fake"})
        return json.dumps({"results": out})
    _call.batch_size = 5
    _call.backend = "fake"
    return _call


def test_judge_corrects_look_alikes_that_signals_cannot(scan_report, corpus_dir):
    _, corpus = corpus_dir
    docs, names = _docs(scan_report)
    rule = lambda t: "no_match" if ("how to write" in t.lower() or "tip 4" in t.lower()) else ("match" if "education" in t.lower() and "experience" in t.lower() else "no_match")
    res = DocumentAnalyst(judge=_fake_judge(rule)).classify(BENCHMARK_TASKS["resume"]["criteria"], docs)
    m = {names[k] for k, j in res.items() if j.verdict == "match"}
    s = score(m, set(), corpus.truth("resume"))
    assert s["precision"] == 1.0 and s["recall"] == 1.0, s
    assert sum(1 for j in res.values() if j.stage == "screen") > 0  # obvious non-matches never reach the model


def test_judge_failure_falls_back_to_local_signals_and_says_so():
    def broken(prompt):
        raise ConnectionError("ollama down")
    broken.batch_size = 4
    docs = [DocInput("1", "a.pdf", "Education Experience Skills Projects Internship CGPA")]
    res = DocumentAnalyst(judge=broken).classify(BENCHMARK_TASKS["resume"]["criteria"], docs)
    assert res["1"].stage == "fallback" and res["1"].verdict == "match" and res["1"].needs_review


def test_garbage_or_low_confidence_judge_output_is_never_trusted():
    docs = [DocInput("1", "a", "resume education skills"), DocInput("2", "b", "resume experience projects")]
    judge = lambda p: json.dumps({"results": [{"id": "1", "verdict": "maybe!!"}, {"id": "2", "verdict": "match", "confidence": 0.3}]})
    res = DocumentAnalyst(judge=judge).classify(Criteria("resume", "a CV", ["education", "experience"]), docs)
    assert res["1"].stage == "fallback" and res["1"].needs_review
    assert res["2"].verdict == "possible"  # a low-confidence "match" is only "possible"


def test_criteria_come_from_the_request_not_a_fixed_list():
    """A category nobody programmed: 'documents about cricket'."""
    docs = [DocInput("1", "x.txt", "The batsman scored a century; the bowler took five wickets at the stadium."),
            DocInput("2", "y.txt", "Quarterly tax filing instructions for salaried employees.")]
    crit = Criteria("cricket document", "anything about the sport of cricket", ["batsman", "bowler", "wickets", "innings", "stadium"])
    res = DocumentAnalyst(judge=None).classify(crit, docs)
    assert res["1"].verdict == "match" and res["2"].verdict == "no_match"


def test_extraction_and_exact_arithmetic_on_payment_receipts(scan_report, corpus_dir):
    _, corpus = corpus_dir
    docs, names = _docs(scan_report)
    payment_docs = [d for d in docs if "payment successful" in d.text.lower()]

    def judge(prompt):
        import re
        out = []
        for doc_id, body in re.findall(r'<document id="([^"]+)"[^>]*>\n(.*?)\n</document>', prompt, re.DOTALL):
            m = re.search(r"Amount Paid: (Rs\. [\d,]+\.\d\d)", body)
            out.append({"id": doc_id, "found": bool(m), "values": {"amount": m.group(1) if m else None}})
        return json.dumps({"results": out})
    judge.batch_size = 4
    res = DocumentAnalyst(judge=judge).extract("total paid", [{"name": "amount", "description": "amount paid"}], payment_docs)
    total = aggregate([r.values["amount"] for r in res.values() if r.found], "sum")
    truth = round(sum(f.amount for f in corpus.files if f.category == "payment"), 2)
    assert total["result"] == truth and total["numbers_used"] == 10


def test_parse_number_handles_indian_and_currency_formats():
    assert parse_number("Rs. 12,000/-") == 12000.0
    assert parse_number("₹1,250.50") == 1250.5
    assert parse_number("INR 3,45,678.00") == 345678.0
    assert parse_number("not a number") is None
    assert aggregate(["Rs. 10", "20.5", None, "n/a"], "sum") == {"operation": "sum", "result": 30.5, "numbers_used": 2, "values_not_numeric": 1}


# ───────────────────────────── M2: native file operations ─────────────────────────────

def _files(tmp_path, *names, content="data"):
    paths = []
    for n in names:
        p = tmp_path / n
        p.write_text(f"{content} {n}")
        paths.append(str(p))
    return paths


def test_move_is_planned_verified_journaled_and_undoable(tmp_path):
    srcs = _files(tmp_path, "a.pdf", "b.pdf")
    dest = str(tmp_path / "resume")
    plan = fileops.plan_transfer("move", srcs, dest)
    assert plan.create_destination and len(plan.items) == 2 and not plan.conflicts
    rec = fileops.execute_plan(plan)
    assert rec.counts() == {"done": 2}
    assert all(os.path.isfile(os.path.join(dest, n)) for n in ("a.pdf", "b.pdf"))
    assert not any(os.path.exists(s) for s in srcs)
    ok, msg = fileops.undo_operation(rec.op_id)
    assert ok and "moved back 2 files" in msg
    assert all(os.path.exists(s) for s in srcs) and not os.path.exists(dest)  # empty created folder removed too


def test_move_never_overwrites_and_reports_conflicts(tmp_path):
    srcs = _files(tmp_path, "a.pdf", "b.pdf")
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "a.pdf").write_text("existing, must survive")
    plan = fileops.plan_transfer("move", srcs + [str(tmp_path / "missing.pdf")], str(dest))
    assert [os.path.basename(i.src) for i in plan.items] == ["b.pdf"]
    reasons = dict((os.path.basename(s), r) for s, r in plan.conflicts)
    assert "already there" in reasons["a.pdf"] and "no longer exists" in reasons["missing.pdf"]
    fileops.execute_plan(plan)
    assert (dest / "a.pdf").read_text() == "existing, must survive"


def test_file_changed_after_approval_is_not_touched(tmp_path):
    (src,) = _files(tmp_path, "a.pdf")
    plan = fileops.plan_transfer("move", [src], str(tmp_path / "out"))
    time.sleep(0.01)
    with open(src, "a") as fh:
        fh.write(" edited after approval")
    rec = fileops.execute_plan(plan)
    assert rec.items[0].status == "skipped" and "changed" in rec.items[0].reason
    assert os.path.exists(src)


def test_sensitive_and_protected_files_are_never_moved(tmp_path):
    srcs = _files(tmp_path, "passwords.txt", "id_rsa", "ok.pdf")
    plan = fileops.plan_transfer("move", srcs, str(tmp_path / "out"))
    assert [os.path.basename(i.src) for i in plan.items] == ["ok.pdf"]
    assert fileops.plan_transfer("move", srcs[2:], r"C:\Windows\Temp\x").items == []


def test_copy_and_rename_and_undo(tmp_path):
    (src,) = _files(tmp_path, "scan001.pdf")
    rec = fileops.execute_plan(fileops.plan_transfer("copy", [src], str(tmp_path / "backup")))
    assert rec.counts() == {"done": 1} and os.path.exists(src)
    plan = fileops.plan_rename([(src, "Resume_Aarav")])
    assert plan.items[0].dest.endswith("Resume_Aarav.pdf")  # extension kept
    rrec = fileops.execute_plan(plan)
    assert os.path.exists(tmp_path / "Resume_Aarav.pdf") and not os.path.exists(src)
    assert fileops.undo_operation(rrec.op_id)[0] and os.path.exists(src)
    assert fileops.undo_operation(rec.op_id)[0] and not os.path.exists(tmp_path / "backup" / "scan001.pdf")


def test_undo_refuses_files_changed_since(tmp_path):
    (src,) = _files(tmp_path, "a.pdf")
    rec = fileops.execute_plan(fileops.plan_transfer("move", [src], str(tmp_path / "out")))
    with open(tmp_path / "out" / "a.pdf", "a") as fh:
        fh.write(" user edited the moved file")
    ok, msg = fileops.undo_operation(rec.op_id)
    assert not ok and "changed since" in msg and os.path.exists(tmp_path / "out" / "a.pdf")


# ───────────────────────────── M3: the task engine end to end ─────────────────────────────

class ScriptedPlanner:
    """Plays a fixed list of steps. Each step: list of (tool, args) or a plain text reply."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.prompts, self.tool_results = [], []
        self.last_tool_calls = []

    def chat_stream(self, prompt, image_bytes=None, tools=None):
        self.prompts.append(prompt)
        self.tools = tools
        step = self.steps.pop(0) if self.steps else "I have nothing more to do."
        if isinstance(step, str):
            self.last_tool_calls = []
            return iter([step])
        self.last_tool_calls = [{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(step)]
        return iter([])

    def record_tool_results(self, results):
        self.tool_results.append(results)


def _content_judge():
    """Stands in for the local model: judges by content the way a working model would (resume sections,
    and resume-writing guides / cover letters are not resumes)."""
    def rule(t):
        low = t.lower()
        if "how to write" in low or "dear hiring manager" in low:
            return "no_match"
        return "match" if ("education" in low and "experience" in low and "skills" in low) else "no_match"
    return _fake_judge(rule)


def approving_checker(prompt):
    """A goal-checker model that finds the evidence sufficient: one met check, with evidence, per success check."""
    m = re.search(r"TASK BRIEF: (.*?)\nPLANNER", prompt, re.DOTALL)
    try:
        checks = json.loads(m.group(1)).get("success_checks", []) if m else []
    except ValueError:
        checks = []
    checks = checks or ["the user's goal"]
    return json.dumps({"checks": [{"check": c, "met": True, "evidence": "shown by the task records"} for c in checks],
                       "achieved": True, "unmet": [], "next_steps": [], "needs_user": ""})


def approving_goal_checker():
    from tanvi.tasks.verify import GoalChecker

    return GoalChecker(approving_checker)


def _manager(planner, spoken, analyst=None, run_desktop=None, **kw):
    return TaskManager(
        llm_factory=lambda: planner,
        notify=spoken.append,
        analyst_factory=lambda: analyst or DocumentAnalyst(judge=_content_judge(), mode="local"),
        scanner=DocumentScanner(),
        run_desktop=run_desktop,
        **{"require_brief": False, "goal_checker_factory": approving_goal_checker, **kw},
    )


def _wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


RESUME_CRIT = {k: v for k, v in BENCHMARK_TASKS["resume"]["criteria"].__dict__.items()}


def test_one_instruction_two_approvals_verified_outcome(work_copy):
    """The acceptance scenario: find resumes by content and organise them, with one read and one move approval."""
    folder, corpus = work_copy
    dest = os.path.join(folder, "resume")
    planner = ScriptedPlanner([
        [("update_plan", {"steps": ["scan", "classify", "move", "report"]})],
        [("scan_documents", {"folders": [folder]})],
        [("classify_documents", {"scan_set": "scan_1", **RESUME_CRIT})],
        [("move_files", {"set_id": "classify_2", "verdict": "match", "destination": dest})],
        [("finish_task", {"summary": "I found 12 resumes by their content and moved all 12 into the resume folder."})],
    ])
    spoken = []
    tm = _manager(planner, spoken)
    assert tm.start_task("find all my resumes and put them in a folder").startswith("On it")
    _wait(lambda: tm.state.status == "awaiting_user")
    assert spoken[-1].startswith("May I read the 89 documents")  # 90 minus passwords.txt, never read
    assert tm.route("how long will it take?").startswith("I'm waiting for your answer")  # does not disturb the approval
    assert tm.route("yes") == ""
    _wait(lambda: tm.state.status == "awaiting_user" and "Move" in tm.state.pending_question)
    assert "Move 12 files" in spoken[-1]
    assert tm.route("yes move them") == ""
    _wait(lambda: not tm.active)
    moved = sorted(os.listdir(dest))
    truth = sorted(corpus.truth("resume"))
    assert moved == truth  # all 12 resumes, including scanned and misleadingly named ones
    assert "how_to_write_resume.docx" in os.listdir(folder)  # look-alike left alone (signal baseline marks guides 'possible')
    report = tm.state.final_report
    assert tm.state.status == "done"
    assert "3 files couldn't be opened" in report and "1 file had no readable text" in report and "undo" in report
    # verified-move evidence reached the planner
    move_result = planner.tool_results[3][0]["output"]
    assert "Moved 12 of 12 files" in move_result and "verified" in move_result


def test_declined_move_changes_nothing(work_copy):
    folder, _ = work_copy
    before = sorted(os.listdir(folder))
    planner = ScriptedPlanner([
        [("scan_documents", {"folders": [folder]})],
        [("classify_documents", {"scan_set": "scan_1", **RESUME_CRIT})],
        [("move_files", {"set_id": "classify_2", "destination": os.path.join(folder, "resume")})],
        [("finish_task", {"summary": "You declined the move, so nothing was changed."})],
    ])
    spoken = []
    tm = _manager(planner, spoken)
    tm.start_task("organise my resumes")
    _wait(lambda: tm.state.status == "awaiting_user")
    tm.route("yes")
    _wait(lambda: tm.state.status == "awaiting_user" and "Move" in tm.state.pending_question)
    assert tm.route("no") == "Okay, I won't."
    _wait(lambda: not tm.active)
    assert sorted(os.listdir(folder)) == before
    assert "declined" in planner.tool_results[2][0]["output"]


def test_progress_questions_pause_resume_and_user_updates(tmp_path):
    for i in range(5):
        (tmp_path / f"n{i}.txt").write_text("hello")
    gate = threading.Event()
    planner = ScriptedPlanner([
        [("update_plan", {"steps": ["wait"]})],
        [("find_files", {"folders": [str(tmp_path)]})],
        [("finish_task", {"summary": "Found 5 files."})],
    ])
    orig = planner.chat_stream

    def gated(prompt, **kw):
        if len(planner.prompts) == 1:
            gate.wait(5)
        return orig(prompt, **kw)

    planner.chat_stream = gated
    spoken = []
    tm = _manager(planner, spoken)
    tm.start_task("count my notes")
    _wait(lambda: len(planner.prompts) >= 1)
    assert tm.route("pause") == "Paused. Say continue when you want me to carry on."
    assert tm.state.status == "paused"
    assert "paused" in tm.route("what's the status?").lower()
    assert tm.route("continue") == "Continuing."
    assert tm.control("update", "also include Documents") == "Got it, I'll take that into account."
    gate.set()
    _wait(lambda: not tm.active)
    assert tm.state.final_report.startswith("Found 5 files")
    all_outputs = " ".join(r["output"] for step in planner.tool_results for r in step)
    assert "[USER UPDATE" in all_outputs and "also include Documents" in all_outputs


def test_cancel_stops_the_task(tmp_path):
    planner = ScriptedPlanner([[("ask_user", {"question": "Which folder?"})]])
    spoken = []
    tm = _manager(planner, spoken)
    tm.start_task("tidy up")
    _wait(lambda: tm.state.status == "awaiting_user")
    assert spoken[-1] == "Which folder?"
    assert tm.route("cancel") == "Stopping now."
    _wait(lambda: not tm.active)
    assert tm.state.status == "cancelled"


def test_ask_user_answer_reaches_the_planner():
    planner = ScriptedPlanner([
        [("ask_user", {"question": "Which folder should I use?"})],
        [("finish_task", {"summary": "Okay."})],
    ])
    tm = _manager(planner, [])
    tm.start_task("organise")
    _wait(lambda: tm.state.status == "awaiting_user")
    assert tm.route("the Documents folder please") == ""
    _wait(lambda: not tm.active)
    assert "The user answered: the Documents folder please" in planner.tool_results[0][0]["output"]


def test_repeated_identical_calls_end_the_task_as_blocked(tmp_path):
    step = [("find_files", {"folders": ["definitely_missing_folder_q"]})]
    planner = ScriptedPlanner([step] * 10)
    tm = _manager(planner, [])
    tm.start_task("find it")
    _wait(lambda: not tm.active)
    assert tm.state.status == "failed" and "same step" in tm.state.final_report


def test_plain_text_without_finish_is_nudged_once():
    planner = ScriptedPlanner(["I think I'm done.", "All done: nothing needed changing."])
    tm = _manager(planner, [])
    tm.start_task("check something")
    _wait(lambda: not tm.active)
    assert "continue by calling tools" in planner.prompts[1]
    assert tm.state.final_report.startswith("All done")


def test_finish_claiming_full_coverage_is_rejected_when_scan_was_incomplete(tmp_path):
    state = TaskState(goal="g")
    from tanvi.tasks.state import ResultSet
    state.add_set(ResultSet("scan_1", "scan", "d", [], {"complete": False, "incomplete_reason": "cancelled"}))
    tb = TaskToolbox(state, analyst=DocumentAnalyst())
    out = tb.execute("finish_task", {"summary": "I checked all your documents."})
    assert not out.ok and "claims full coverage" in out.output
    assert tb.execute("finish_task", {"summary": "I checked 40 of 90 documents before you cancelled."}).finished


def test_classification_never_runs_on_filenames_alone():
    state = TaskState(goal="g")
    tb = TaskToolbox(state, analyst=DocumentAnalyst())
    out = tb.execute("classify_documents", {"scan_set": "files_1", "label": "resume", "description": "cv", "positive_signals": ["education"]})
    assert not out.ok and "scan_documents first" in out.output


def test_planner_sees_generic_tools_and_desktop_tools_but_not_shell():
    planner = ScriptedPlanner([[("finish_task", {"summary": "ok"})]])
    tm = _manager(planner, [], run_desktop=lambda call, st: None)
    tm.start_task("x")
    _wait(lambda: not tm.active)
    names = {t["name"] for t in planner.tools}
    assert {"scan_documents", "classify_documents", "extract_information", "compute", "move_files", "finish_task"} <= names
    assert "open_app" in names and "uia_click" in names
    assert not names & {"run_command", "read_file", "list_files", "delete_file", "write_file"}


def test_desktop_action_needing_approval_waits_for_the_normal_approval_flow():
    from tanvi.agent.action_runner import StepResult, StepStatus

    runs = []

    def run_desktop(call, st):
        runs.append(call.as_legacy_string())
        return StepResult(status=StepStatus.PERMISSION, speech="Should I close Word?")

    planner = ScriptedPlanner([
        [("close_app", {"param": "Word"})],
        [("finish_task", {"summary": "Closed Word."})],
    ])
    spoken = []
    tm = _manager(planner, spoken, run_desktop=run_desktop)
    tm.start_task("close word")
    _wait(lambda: tm.owns_store_approval())
    assert spoken[-1] == "Should I close Word?"
    assert tm.route("yes") is None  # yes/no for desktop approvals goes through ApprovalFlow/ActionGate
    tm.deliver_desktop_result({"success": True, "message": "Closed Word."})
    _wait(lambda: not tm.active)
    assert runs == ["close_app: Word"]
    assert planner.tool_results[0][0]["output"] == "Closed Word."


def test_undo_after_the_task_asks_first(work_copy):
    folder, corpus = work_copy
    dest = os.path.join(folder, "resume")
    planner = ScriptedPlanner([
        [("scan_documents", {"folders": [folder]})],
        [("classify_documents", {"scan_set": "scan_1", **RESUME_CRIT})],
        [("move_files", {"set_id": "classify_2", "destination": dest})],
        [("finish_task", {"summary": "Moved 12 resumes."})],
    ])
    tm = _manager(planner, [])
    tm.start_task("organise resumes")
    _wait(lambda: tm.state.status == "awaiting_user")
    tm.route("yes")
    _wait(lambda: tm.state.status == "awaiting_user" and "Move" in tm.state.pending_question)
    tm.route("yes")
    _wait(lambda: not tm.active)
    assert len(os.listdir(dest)) == 12
    q = tm.route("undo that")
    assert q.startswith("Undo the last move of 12 files")
    assert "moved back 12 files" in tm.route("yes")
    assert not os.path.exists(dest)
    assert corpus.truth("resume") <= set(os.listdir(folder))  # every resume is back where it was


def test_findings_are_reported_on_request(work_copy):
    folder, _ = work_copy
    planner = ScriptedPlanner([
        [("scan_documents", {"folders": [folder]})],
        [("classify_documents", {"scan_set": "scan_1", **RESUME_CRIT})],
        [("finish_task", {"summary": "Found 12 resumes."})],
    ])
    tm = _manager(planner, [])
    tm.start_task("which of my files are resumes")
    _wait(lambda: tm.state.status == "awaiting_user")
    tm.route("yes")
    _wait(lambda: not tm.active)
    assert tm.route("what did you find?").startswith("For resume: 12 matches")


def _toolbox_working_in(folder):
    state = TaskState(goal="g")
    state.grant_folder(str(folder))
    tb = TaskToolbox(state, analyst=DocumentAnalyst())
    return state, tb


def test_relative_destination_stays_inside_the_task_folder(tmp_path):
    """Live-run regression: 'a folder called resume inside it' must never land in the real Downloads."""
    work = tmp_path / "MyDownloads"
    work.mkdir()
    (src,) = _files(work, "cv.pdf")
    state, tb = _toolbox_working_in(work)
    for dest in ("resume", "MyDownloads/resume", "MyDownloads\\resume"):
        out = tb.execute("move_files", {"paths": [src], "destination": dest})
        assert out.approval is not None, (dest, out.output)
        assert os.path.normcase(out.approval.payload.destination) == os.path.normcase(str(work / "resume"))


def test_destination_outside_the_task_folder_needs_explicit_intent(tmp_path):
    work = tmp_path / "MyDownloads"
    work.mkdir()
    (src,) = _files(work, "cv.pdf")
    state, tb = _toolbox_working_in(work)
    out = tb.execute("move_files", {"paths": [src], "destination": "Downloads/resume"})
    assert out.approval is None and not out.ok and "OUTSIDE the folder this task works in" in out.output
    out2 = tb.execute("move_files", {"paths": [src], "destination": "Downloads/resume", "outside_ok": True})
    assert out2.approval is not None and out2.approval.question.startswith("Note, this is outside the folder you asked about.")
    blocked = tb.execute("create_folder", {"path": "Downloads/resume"})
    assert not blocked.ok and "OUTSIDE" in blocked.output
    assert not os.path.isdir(os.path.join(os.path.expanduser("~"), "Downloads", "resume_tanvi_test_never"))


def test_task_tool_schemas_are_valid_json_schema():
    for d in task_tool_declarations():
        params = d["parameters"]
        assert params["type"] == "object"
        for name, prop in params["properties"].items():
            assert prop["type"] in ("string", "array", "integer", "boolean"), (d["name"], name)
            if prop["type"] == "array":
                assert prop["items"] == {"type": "string"}
        assert set(params.get("required", [])) <= set(params["properties"])


# ───────────────────────────── integration with the assistant ─────────────────────────────

def test_parse_reply_extracts_start_task_and_task_control():
    from tanvi.agent.tool_calls import parse_reply

    r = parse_reply("", [{"name": "start_task", "args": {"goal": "find my resumes"}},
                         {"name": "task_control", "args": {"command": "update", "detail": "include Documents"}}])
    assert r.task_goal == "find my resumes" and r.task_commands == [("update", "include Documents")]
    assert r.actions == []
    assert parse_reply("<TASK>total my receipts</TASK> Sure.", []).task_goal == "total my receipts"


def test_assistant_turn_hands_goal_to_task_engine():
    from tests.test_multistep_and_spotify import _orch

    orch, hands = _orch([([{"name": "start_task", "args": {"goal": "find all my resumes"}, "id": "t1"}], "")])
    tm = MagicMock()
    tm.route.return_value = None
    tm.start_task.return_value = "On it. I'll work on that in the background and keep you posted."
    tm.context_section.return_value = "[TASK ENGINE] ..."
    orch.task_manager = tm
    spoken = []
    res = orch._run_turn_engine("find all my resumes", on_sentence=spoken.append)
    tm.start_task.assert_called_once_with("find all my resumes")
    assert res["status"] == "complete" and spoken == ["On it. I'll work on that in the background and keep you posted."]
    hands.execute_action.assert_not_called()


def test_task_route_answers_before_normal_turn():
    from tests.test_multistep_and_spotify import _orch

    orch, hands = _orch([])
    tm = MagicMock()
    tm.route.return_value = "Still working. Reading documents: 40 of 90."
    orch.task_manager = tm
    spoken = []
    res = orch._run_turn_engine("how much is done?", on_sentence=spoken.append)
    assert spoken == ["Still working. Reading documents: 40 of 90."] and res["steps"] == 0


def test_tts_timeout_uses_real_clip_length():
    from tanvi.voice.tts import playback_timeout

    assert playback_timeout(3.2, "x" * 55) == pytest.approx(5.7)
    assert playback_timeout(0, "x" * 55) < 9  # previously 13.75 s for a 55-character sentence
