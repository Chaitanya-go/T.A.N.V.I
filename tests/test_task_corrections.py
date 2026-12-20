"""
tests/test_task_corrections.py — Regression tests for the M0–M4 review findings (commit 151595a):
contradictory confirmations, cloud refusal, dry-run and panic inside background tasks, exact file grants,
privacy at every planner boundary, digest-checked undo, journal durability and recovery, fabricated
completion, nothing after finish_task, late evidence, stale and uncertain items, honest totals,
cache identity, restart handling, pause between calls and honest benchmark metrics.
All offline with temp folders, scripted planners and fake judges.
"""

import json
import os
import threading
import time

import pytest

from tanvi.tasks import fileops
from tanvi.tasks.analyst import ClassificationCache, Criteria, DocInput, DocumentAnalyst
from tanvi.tasks.benchmark import score
from tanvi.tasks.confirm import interpret_reply
from tanvi.tasks.extract import extract_document
from tanvi.tasks.manager import TaskManager
from tanvi.tasks.scanner import DocumentScanner
from tanvi.tasks.state import TaskState, mark_interrupted_tasks
from tanvi.tasks.storage import states_dir
from tanvi.tasks.tools import ApprovalRequest, TaskToolbox
from tests.test_task_engine import approving_goal_checker, ScriptedPlanner, _wait
from tests.test_hybrid_documents import CV, CRIT_ARGS, FakeJudge, RESUME, UNSURE, BANK, cloud_rule, local_rule


def _plan(kind):
    return fileops.TransferPlan(kind=kind, destination="x")


def _req(kind, payload=None, q="Move 2 files into resume?"):
    return ApprovalRequest(kind, q, payload, frozenset({"them", "it", "go", "do", "all", "files"}))


# ───────────────────────────── 1. contradictory confirmations ─────────────────────────────

@pytest.mark.parametrize("reply,expected", [
    ("Yes, keep them local.", "no"),
    ("yes but keep it on my computer", "no"),
    ("yes, don't send anything", "no"),
    ("no, keep it here", "no"),
    ("yes, send them", "yes"),
    ("yes", "yes"),
])
def test_cloud_consent_local_intent_always_wins(reply, expected):
    assert interpret_reply(reply, _req("cloud", q="May I send excerpts to Gemini?"))[0] == expected


@pytest.mark.parametrize("reply,expected", [
    ("Yes, copy them.", "conflict"),
    ("yes delete them", "conflict"),
    ("yes rename them", "conflict"),
    ("yes, move them", "yes"),
    ("yes", "yes"),
    ("no", "no"),
])
def test_a_different_operation_is_never_consent(reply, expected):
    assert interpret_reply(reply, _req("transfer", _plan("move")))[0] == expected


def test_copy_approval_rejects_move_wording():
    assert interpret_reply("yes move them", _req("transfer", _plan("copy"), "Copy 2 files?"))[0] == "conflict"
    assert interpret_reply("yes copy them", _req("transfer", _plan("copy"), "Copy 2 files?"))[0] == "yes"


@pytest.fixture
def docs_dir(tmp_path):
    d = tmp_path / "Docs"
    d.mkdir()
    (d / "cv.txt").write_text(RESUME)
    (d / "note.txt").write_text(UNSURE)
    (d / "bank.txt").write_text(BANK)
    return str(d)


def _manager(planner, spoken, analyst, **kw):
    return TaskManager(llm_factory=lambda: planner, notify=spoken.append, scanner=DocumentScanner(),
                       analyst_factory=lambda: analyst,
                       **{"require_brief": False, "goal_checker_factory": approving_goal_checker, **kw})


def test_yes_keep_them_local_does_not_send_anything(docs_dir):
    local, cloud = FakeJudge(local_rule), FakeJudge(cloud_rule)
    planner = ScriptedPlanner([[("scan_documents", {"folders": [docs_dir]})],
                               [("classify_documents", {"scan_set": "scan_1", **CRIT_ARGS})],
                               [("finish_task", {"summary": "Checked."})]])
    spoken = []
    tm = _manager(planner, spoken, DocumentAnalyst(judge=local, cloud_judge=cloud, mode="hybrid"))
    tm.start_task("find resumes")
    _wait(lambda: tm.state.status == "awaiting_user")
    tm.route("yes")
    _wait(lambda: tm.state.status == "awaiting_user" and "Gemini" in tm.state.pending_question)
    tm.route("Yes, keep them local.")
    _wait(lambda: not tm.active)
    assert cloud.calls == 0 and tm.state.cloud_declined and not tm.state.cloud_consent


def test_yes_copy_them_during_a_move_moves_nothing_and_withdraws_the_request(docs_dir):
    planner = ScriptedPlanner([[("move_files", {"paths": [os.path.join(docs_dir, "cv.txt")], "destination": os.path.join(docs_dir, "out")})],
                               [("finish_task", {"summary": "done", "blocked": True})]])
    spoken = []
    tm = _manager(planner, spoken, DocumentAnalyst(judge=FakeJudge(local_rule), mode="local"))
    tm.engine = None
    tm.start_task("move my cv")
    tm.state.grant_folder(docs_dir)
    _wait(lambda: tm.state.status == "awaiting_user")
    reply = tm.route("Yes, copy them.")
    assert reply.startswith("That isn't what I asked, so I haven't done anything")
    _wait(lambda: not tm.active)
    outputs = [r["output"] for batch in planner.tool_results for r in batch]
    assert any("Not approved" in o and "Yes, copy them." in o for o in outputs)  # the planner reworks it
    assert os.path.exists(os.path.join(docs_dir, "cv.txt")) and not os.path.exists(os.path.join(docs_dir, "out"))
    assert tm.route("yes, move it") is None  # the old request can no longer be approved


# ───────────────────────────── 2. dry-run and panic reach background tasks ─────────────────────────────

def test_dry_run_task_changes_nothing_and_cannot_claim_success(docs_dir):
    planner = ScriptedPlanner([
        [("create_folder", {"path": os.path.join(docs_dir, "new")})],
        [("move_files", {"paths": [os.path.join(docs_dir, "cv.txt")], "destination": os.path.join(docs_dir, "new")})],
        [("finish_task", {"summary": "I created the folder and moved 1 file."})],
        [("finish_task", {"summary": "Dry-run: previewed only.", "blocked": True})],
    ])
    tm = _manager(planner, [], DocumentAnalyst(mode="local"), is_dry_run=lambda: True)
    tm.start_task("organise")
    _wait(lambda: not tm.active)
    assert not os.path.exists(os.path.join(docs_dir, "new"))
    assert os.path.exists(os.path.join(docs_dir, "cv.txt"))
    outs = [r["output"] for step in planner.tool_results for r in step]
    assert outs[0].startswith("Dry-run is on") and outs[1].startswith("Dry-run is on")
    assert outs[2].startswith("Rejected")  # the success claim is not backed by any operation


def test_dry_run_switched_on_while_approval_pending_blocks_execution(docs_dir):
    dry = {"on": False}
    planner = ScriptedPlanner([
        [("move_files", {"paths": [os.path.join(docs_dir, "cv.txt")], "destination": os.path.join(docs_dir, "out")})],
        [("finish_task", {"summary": "Nothing moved.", "blocked": True})]])
    tm = _manager(planner, [], DocumentAnalyst(mode="local"), is_dry_run=lambda: dry["on"])
    tm.start_task("move")
    tm.state.grant_folder(docs_dir)
    _wait(lambda: tm.state.status == "awaiting_user")
    dry["on"] = True
    tm.route("yes")
    _wait(lambda: not tm.active)
    assert os.path.exists(os.path.join(docs_dir, "cv.txt")) and not os.path.exists(os.path.join(docs_dir, "out"))


def test_panic_during_pending_approval_stops_the_task_for_good(docs_dir):
    planner = ScriptedPlanner([
        [("move_files", {"paths": [os.path.join(docs_dir, "cv.txt")], "destination": os.path.join(docs_dir, "out")})],
        [("create_folder", {"path": os.path.join(docs_dir, "after_panic")})]])
    tm = _manager(planner, [], DocumentAnalyst(mode="local"))
    tm.start_task("move")
    tm.state.grant_folder(docs_dir)
    _wait(lambda: tm.state.status == "awaiting_user")
    tm.emergency_stop()
    assert tm.route("yes") is None  # the approval is gone
    _wait(lambda: not tm.engine.alive)
    time.sleep(0.2)
    assert tm.state.status == "cancelled"
    assert os.path.exists(os.path.join(docs_dir, "cv.txt"))
    assert not os.path.exists(os.path.join(docs_dir, "out")) and not os.path.exists(os.path.join(docs_dir, "after_panic"))


def test_orchestrator_panic_reaches_the_task_manager():
    from tests.test_multistep_and_spotify import _orch
    from unittest.mock import MagicMock

    orch, _ = _orch([])
    orch.task_manager = MagicMock()
    orch._on_panic()
    orch.task_manager.emergency_stop.assert_called_once()


# ───────────────────────────── 3. exact grants ─────────────────────────────

def test_approving_one_file_does_not_open_its_folder(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("alpha")
    b.write_text("beta")
    state = TaskState(goal="g")
    tb = TaskToolbox(state, analyst=DocumentAnalyst(mode="local"), planner_is_cloud=False)
    req = tb.execute("read_document", {"path": str(a)}).approval
    assert req is not None and req.kind == "read_one"
    assert "alpha" in tb.resume(req).output
    assert tb.execute("read_document", {"path": str(b)}).approval is not None  # still needs its own approval
    a.write_text("alpha changed")
    assert tb.execute("read_document", {"path": str(a)}).approval is not None  # grant was for that version only


def test_non_recursive_folder_grant_does_not_cover_subfolders(tmp_path):
    (tmp_path / "sub").mkdir()
    state = TaskState(goal="g")
    state.grant_folder(str(tmp_path), recursive=False)
    assert state.is_read_granted(str(tmp_path / "x.txt"))
    assert not state.is_read_granted(str(tmp_path / "sub" / "y.txt"))


def test_scan_from_a_file_set_grants_only_those_files(tmp_path):
    (tmp_path / "keep.txt").write_text("k")
    (tmp_path / "other.txt").write_text("o")
    state = TaskState(goal="g")
    tb = TaskToolbox(state, analyst=DocumentAnalyst(mode="local"), planner_is_cloud=False)
    state.grant_folder(str(tmp_path), recursive=False)
    tb.execute("find_files", {"folders": [str(tmp_path)], "name_contains": ["keep"]})
    state.folder_grants.clear()
    req = tb.execute("scan_documents", {"from_set": "files_1"}).approval
    tb.resume(req)
    assert state.is_read_granted(str(tmp_path / "keep.txt"))
    assert not state.is_read_granted(str(tmp_path / "other.txt"))


# ───────────────────────────── 4. privacy at every planner boundary ─────────────────────────────

def _scanned(folder, mode="local", planner_is_cloud=True, judge=None):
    state = TaskState(goal="g")
    state.grant_folder(folder)
    tb = TaskToolbox(state, scanner=DocumentScanner(), planner_is_cloud=planner_is_cloud,
                     analyst=DocumentAnalyst(judge=judge or FakeJudge(local_rule), mode=mode))
    tb.execute("scan_documents", {"folders": [folder]})
    return state, tb


def test_local_only_mode_never_shows_document_text_to_a_cloud_planner(docs_dir):
    state, tb = _scanned(docs_dir)
    out = tb.execute("read_document", {"path": os.path.join(docs_dir, "cv.txt")})
    assert not out.ok and "Local Only" in out.output and "Priya" not in out.output


def test_hybrid_read_document_asks_consent_and_respects_refusal(docs_dir):
    state, tb = _scanned(docs_dir, mode="hybrid")
    req = tb.execute("read_document", {"path": os.path.join(docs_dir, "note.txt")}).approval
    assert req is not None and req.kind == "cloud" and "Gemini" in req.question
    assert interpret_reply("yes, keep it local", req)[0] == "no"
    refused = tb.resume(req, "declined")
    assert not refused.ok and state.cloud_declined
    again = tb.execute("read_document", {"path": os.path.join(docs_dir, "note.txt")})
    assert again.approval is None and not again.ok  # never asked twice after a refusal


def test_list_set_and_notes_follow_the_same_privacy_rules(docs_dir, tmp_path):
    (tmp_path / "Docs" / "r.txt").write_text("PAYMENT RECEIPT Payment Successful Amount Paid: Rs. 777.00 UTR: 123456789012")
    state, tb = _scanned(docs_dir)  # Local Only + cloud planner
    out = tb.execute("extract_information", {"from_set": "scan_1", "instruction": "amounts", "fields": ["amount: paid"]}).output
    assert "777" not in out
    listing = tb.execute("list_set", {"set_id": "extract_2"}).output
    assert "777" not in listing and "SBIN" not in listing and "123456789012" not in listing
    assert "values kept on this computer" in listing
    cls = tb.execute("classify_documents", {"scan_set": "scan_1", **CRIT_ARGS}).output
    cls_list = tb.execute("list_set", {"set_id": "classify_3"}).output
    assert "fake" not in cls_list and "decided on this computer" in cls_list  # judge reasons stay local


def test_values_can_still_be_answered_locally_with_filter_and_tell_user(docs_dir, tmp_path):
    for name, date in (("f1.txt", "15 January 2027"), ("f2.txt", "3 March 2027")):
        (tmp_path / "Docs" / name).write_text(f"EXAM FORM Last date for submission: {date}")

    def judge(prompt):
        import re
        out = []
        for doc_id, body in re.findall(r'<document id="([^"]+)"[^>]*>\n(.*?)\n</document>', prompt, re.DOTALL):
            m = re.search(r"submission: (.+)", body)
            out.append({"id": doc_id, "found": bool(m), "values": {"deadline": m.group(1).strip() if m else None}})
        return json.dumps({"results": out})
    judge.batch_size = 10
    spoken = []
    state, tb = _scanned(docs_dir, judge=judge)
    tb.speak = spoken.append
    tb.execute("extract_information", {"from_set": "scan_1", "instruction": "deadlines", "fields": ["deadline: last date"]})
    out = tb.execute("filter_set", {"set_id": "extract_2", "field": "deadline", "op": "month", "value": "January 2027"})
    assert out.output.startswith("filtered_3: 1 of") and "15 January" not in out.output
    told = tb.execute("tell_user", {"set_id": "filtered_3", "fields": ["deadline"]})
    assert "f1: deadline 15 January 2027" in spoken[-1] and "15 January" not in told.output


# ───────────────────────────── 5. undo never destroys a changed file ─────────────────────────────

def test_same_size_edit_blocks_undo_even_with_restored_mtime(tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("original")
    rec = fileops.execute_plan(fileops.plan_transfer("copy", [str(src)], str(tmp_path / "out")))
    dest = tmp_path / "out" / "a.txt"
    st = os.stat(dest)
    dest.write_text("ORIGINAL")  # same size, different content
    os.utime(dest, ns=(st.st_atime_ns, st.st_mtime_ns))  # even the modification time is put back
    ok, msg = fileops.undo_operation(rec.op_id)
    assert not ok and "changed since" in msg and dest.read_text() == "ORIGINAL"


# ───────────────────────────── 6. journal durability and recovery ─────────────────────────────

def test_journal_failure_before_anything_changes_means_nothing_changes(tmp_path, monkeypatch):
    srcs = [tmp_path / f"{i}.txt" for i in range(3)]
    for s in srcs:
        s.write_text("x")

    def broken(record):
        raise OSError("disk full")
    monkeypatch.setattr(fileops, "_save", broken)
    rec = fileops.execute_plan(fileops.plan_transfer("move", [str(s) for s in srcs], str(tmp_path / "out")))
    assert rec.journal_error and all(i.status == "skipped" for i in rec.items)
    assert all(s.exists() for s in srcs) and not (tmp_path / "out").exists()


def test_journal_failure_mid_batch_stops_and_is_recovered_at_startup(tmp_path, monkeypatch):
    srcs = [tmp_path / f"{i}.txt" for i in range(4)]
    for s in srcs:
        s.write_text(f"file {s.name}")
    real_save, calls = fileops._save, {"n": 0}

    def flaky(record):
        calls["n"] += 1
        if calls["n"] >= 3:  # intent + first file journaled, then the disk "fails"
            raise OSError("disk full")
        real_save(record)
    monkeypatch.setattr(fileops, "_save", flaky)
    rec = fileops.execute_plan(fileops.plan_transfer("move", [str(s) for s in srcs], str(tmp_path / "out")))
    assert rec.journal_error
    assert [i.status for i in rec.items][2:] == ["skipped", "skipped"]  # nothing more after the failure
    monkeypatch.setattr(fileops, "_save", real_save)
    notes = fileops.recover_interrupted_operations()
    assert any("interrupted move" in n and "1 of 4" in n for n in notes)  # proven by its journaled fingerprint
    recovered = fileops.load_operation(rec.op_id)
    assert recovered.state == "recovered" and sum(i.status == "done" for i in recovered.items) == 1
    assert fileops.undo_operation(rec.op_id)[0] and all(s.exists() for s in srcs)


# ───────────────────────────── 7. completion must be backed by evidence ─────────────────────────────

def test_fabricated_completion_is_rejected_and_the_task_is_not_done(tmp_path):
    planner = ScriptedPlanner([
        [("finish_task", {"summary": "I moved all 12 resumes into the resume folder."})],
        "Done: moved 12 files.",
        "Done: moved 12 files.",
    ])
    tm = _manager(planner, [], DocumentAnalyst(mode="local"))
    tm.start_task("organise")
    _wait(lambda: not tm.active)
    assert planner.tool_results[0][0]["output"].startswith("Rejected")
    assert tm.state.status == "failed" and "couldn't confirm" in tm.state.final_report


def test_wrong_counts_are_rejected_but_true_negations_are_fine(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    state = TaskState(goal="g")
    state.grant_folder(str(tmp_path))
    tb = TaskToolbox(state, analyst=DocumentAnalyst(mode="local"))
    tb.resume(tb.execute("move_files", {"paths": [str(tmp_path / "a.txt")], "destination": "out"}).approval)
    assert tb.unsupported_claims("I moved 5 files into out.")
    assert not tb.unsupported_claims("I moved 1 file into out.")
    assert not tb.unsupported_claims("No files were copied or renamed.")
    assert tb.unsupported_claims("I renamed them as well.")


def test_nothing_runs_after_finish_task_in_the_same_response(tmp_path):
    planner = ScriptedPlanner([[("finish_task", {"summary": "All set."}),
                                ("create_folder", {"path": str(tmp_path / "late")})]])
    tm = _manager(planner, [], DocumentAnalyst(mode="local"))
    tm.start_task("x")
    _wait(lambda: not tm.active)
    assert not (tmp_path / "late").exists()
    assert planner.tool_results[0][1]["output"].startswith("Not executed: the task was already finished")


def test_partial_outcomes_are_reported_as_partial(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "out").mkdir()
    (tmp_path / "b.txt").write_text("b")
    planner = ScriptedPlanner([
        [("move_files", {"paths": [str(tmp_path / "a.txt"), str(tmp_path / "b.txt")], "destination": str(tmp_path / "out")})],
        [("finish_task", {"summary": "Moved 1 file."})]])
    tm = _manager(planner, [], DocumentAnalyst(mode="local"))
    tm.start_task("move")
    tm.state.grant_folder(str(tmp_path))
    _wait(lambda: tm.state.status == "awaiting_user")
    with open(tmp_path / "b.txt", "a") as fh:  # changes after approval -> skipped at execution
        fh.write("changed")
    tm.route("yes")
    _wait(lambda: not tm.active)
    assert tm.state.status == "partial" and "not moved" in tm.state.final_report


# ───────────────────────────── 8. late evidence ─────────────────────────────

def test_evidence_late_in_a_long_document_is_found(tmp_path):
    p = tmp_path / "long.txt"
    p.write_text("filler text " * 2000 + "\nEDUCATION B.Tech\nEXPERIENCE intern\nSKILLS Python\nPROJECTS app\n")
    ex = extract_document(str(p))
    assert ex.complete and "PROJECTS" in ex.text
    a = DocumentAnalyst(judge=FakeJudge(local_rule), mode="local")
    res = a.classify(CV, [DocInput("1", "long.txt", ex.text)])
    assert res["1"].stage != "screen" and res["1"].signals  # not rejected by screening


def test_partly_read_documents_are_never_confident_negatives(tmp_path):
    p = tmp_path / "huge.txt"
    p.write_text("x " * 40000)
    ex = extract_document(str(p), max_chars=5000)
    assert not ex.complete
    res = DocumentAnalyst(mode="local").classify(CV, [DocInput("1", "huge.txt", ex.text, complete=ex.complete)])
    assert res["1"].verdict == "no_match" and res["1"].confidence < 0.75 and "partly read" in res["1"].reason


def test_long_pdfs_are_sampled_across_all_pages(tmp_path):
    import pymupdf

    doc = pymupdf.open()
    for i in range(120):
        doc.new_page().insert_text((72, 72), f"page {i} body text")
    doc[110].insert_text((72, 120), "LATE EVIDENCE: EDUCATION and EXPERIENCE")
    path = str(tmp_path / "big.pdf")
    doc.save(path)
    doc.close()
    ex = extract_document(path)
    assert "[page 111]" in ex.text or "LATE EVIDENCE" in ex.text or not ex.complete


# ───────────────────────────── 9/10. uncertain and stale items never move ─────────────────────────────

def _classified(tmp_path, rule):
    d = tmp_path / "D"
    d.mkdir()
    (d / "sure.txt").write_text(RESUME)
    (d / "unsure.txt").write_text(UNSURE)
    state = TaskState(goal="g")
    state.grant_folder(str(d))
    tb = TaskToolbox(state, scanner=DocumentScanner(), analyst=DocumentAnalyst(judge=FakeJudge(rule), mode="local"))
    tb.execute("scan_documents", {"folders": [str(d)]})
    tb.execute("classify_documents", {"scan_set": "scan_1", **CRIT_ARGS})
    return d, tb


def test_uncertain_matches_are_not_taken_from_a_set(tmp_path):
    rule = lambda t: ("match", 0.95) if "EXPERIENCE Intern" in t else ("match", 0.6)  # second is a low-confidence match
    d, tb = _classified(tmp_path, rule)
    out = tb.execute("move_files", {"set_id": "classify_2", "destination": "resume"})
    plan = out.approval.payload
    assert [os.path.basename(i.src) for i in plan.items] == ["sure.txt"]
    assert any("uncertain" in r for _, r in plan.conflicts)
    refused = tb.execute("move_files", {"set_id": "classify_2", "verdict": "possible", "destination": "resume"})
    assert not refused.ok and "ask_user" in refused.output


def test_file_changed_after_classification_is_not_moved(tmp_path):
    d, tb = _classified(tmp_path, lambda t: ("match", 0.95))
    time.sleep(0.01)
    with open(d / "sure.txt", "a") as fh:
        fh.write("\nedited after it was checked")
    out = tb.execute("move_files", {"set_id": "classify_2", "destination": "resume"})
    plan = out.approval.payload
    assert "sure.txt" not in [os.path.basename(i.src) for i in plan.items]
    assert any("changed since it was" in r for _, r in plan.conflicts)


# ───────────────────────────── 11. honest totals ─────────────────────────────

def _extraction_set(state, items):
    from tanvi.tasks.state import ResultSet
    state.add_set(ResultSet("extract_1", "extraction", "x", items, {"fields": ["amount"]}))


def test_totals_separate_verified_uncertain_and_missing():
    state = TaskState(goal="g")
    tb = TaskToolbox(state, analyst=DocumentAnalyst(mode="local"))
    _extraction_set(state, [
        {"path": "a", "found": True, "values": {"amount": "Rs. 100"}, "needs_review": False},
        {"path": "b", "found": True, "values": {"amount": "Rs. 50"}, "needs_review": True},
        {"path": "c", "found": False, "values": {}, "needs_review": True},
    ])
    out = tb.execute("compute", {"set_id": "extract_1", "field": "amount", "operation": "sum"}).output
    assert out.startswith("Verified sum of amount: 100.0 from 1")
    assert "1 uncertain value" in out and "would be 50.0" in out and "1 document(s) had no usable value" in out


def test_no_values_is_unavailable_not_zero():
    state = TaskState(goal="g")
    tb = TaskToolbox(state, analyst=DocumentAnalyst(mode="local"))
    _extraction_set(state, [{"path": "c", "found": False, "values": {}, "needs_review": True}])
    out = tb.execute("compute", {"set_id": "extract_1", "field": "amount", "operation": "sum"})
    assert not out.ok and "Do not report 0" in out.output


# ───────────────────────────── 12. cache identity ─────────────────────────────

def test_cache_identity_includes_signals_and_models(tmp_path):
    cache = ClassificationCache(tmp_path / "c.sqlite")
    doc = [DocInput("1", "a", RESUME, "doc|v1")]
    j = FakeJudge(local_rule)
    DocumentAnalyst(judge=j, mode="local", cache=cache).classify(CV, doc)
    other_signals = Criteria(CV.label, CV.description, ["education"], [])
    assert DocumentAnalyst(judge=j, mode="local", cache=cache).classify(other_signals, doc)["1"].stage == "local"
    other_model = FakeJudge(local_rule, backend="other-model")
    assert DocumentAnalyst(judge=other_model, mode="local", cache=cache).classify(CV, doc)["1"].stage == "local"
    assert DocumentAnalyst(judge=j, mode="local", cache=cache).classify(CV, doc)["1"].stage == "cache:local"


# ───────────────────────────── 13. lifecycle ─────────────────────────────

def test_interrupted_tasks_are_marked_and_never_resumed():
    path = states_dir() / "crashed-task.json"
    path.write_text(json.dumps({"task_id": "crashed-task", "status": "running", "goal": "x"}))
    assert mark_interrupted_tasks() >= 1
    assert json.loads(path.read_text())["status"] == "interrupted"
    tm = TaskManager(llm_factory=lambda: None, notify=lambda _t: None)
    assert tm.engine is None  # nothing resumed, no grants carried over


def test_pause_takes_effect_between_calls_of_one_response(tmp_path):
    planner = ScriptedPlanner([[("create_folder", {"path": str(tmp_path / "one")}),
                                ("create_folder", {"path": str(tmp_path / "two")})],
                               [("finish_task", {"summary": "Created the folders."})]])
    gate = threading.Event()
    real_stream = planner.chat_stream

    def gated(prompt, **kw):
        gate.wait(5)
        return real_stream(prompt, **kw)
    planner.chat_stream = gated
    tm = _manager(planner, [], DocumentAnalyst(mode="local"))
    tm.start_task("make folders")
    tm.state.grant_folder(str(tmp_path))
    orig = tm.engine.toolbox.execute
    first = threading.Event()

    def pausing(name, args):
        out = orig(name, args)
        if not first.is_set():
            first.set()
            tm.engine.pause()
        return out
    tm.engine.toolbox.execute = pausing
    gate.set()
    _wait(lambda: first.is_set())
    time.sleep(0.3)
    assert (tmp_path / "one").exists() and not (tmp_path / "two").exists()
    tm.engine.resume()
    _wait(lambda: not tm.active)
    assert (tmp_path / "two").exists()


def test_timeouts_and_malformed_answers_from_models_degrade_safely():
    def timeout(prompt):
        raise TimeoutError("model too slow")
    timeout.batch_size = 2
    res = DocumentAnalyst(judge=timeout, mode="local").classify(CV, [DocInput("1", "a", RESUME), DocInput("2", "b", RESUME)])
    assert all(j.stage == "fallback" and j.needs_review for j in res.values())
    garbage = lambda p: "<html>502 Bad Gateway</html>"
    res2 = DocumentAnalyst(judge=garbage, mode="local").classify(CV, [DocInput("1", "a", RESUME)])
    assert res2["1"].needs_review


# ───────────────────────────── 14. benchmark metrics ─────────────────────────────

def test_precision_is_not_applicable_when_nothing_was_confirmed():
    s = score(set(), {"a", "b"}, {"a", "b"}, total_docs=10)
    assert s["precision"] is None and s["confirmed_recall"] == 0.0 and s["candidate_recall"] == 1.0
    assert s["review_rate"] == 0.2 and s["automation_rate"] == 0.8
