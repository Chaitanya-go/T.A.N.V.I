"""
tests/test_task_review_5e67453.py — Regression tests for the review of commit 5e67453, scenario by scenario.

P0: unconditional approvals only, verdicts bound to file versions, version-bound and revocable cloud consent,
    evidence-based goal verification, digest-verified file operations.
P1: identical kind filtering on every route, accurate reporting.
"""

import json
import os
import shutil
import time

import pytest

from tanvi.tasks import fileops
from tanvi.tasks.analyst import DocumentAnalyst
from tanvi.tasks.benchmark import _text_image, _write_pdf
from tanvi.tasks.confirm import interpret_reply, yes_with_time_question
from tanvi.tasks.manager import TaskManager
from tanvi.tasks.scanner import DocumentScanner
from tanvi.tasks.state import TaskState
from tanvi.tasks.tools import ApprovalRequest, TaskToolbox
from tanvi.tasks.verify import GoalChecker, evidence_record
from tests.test_task_engine import ScriptedPlanner, _wait, approving_checker, approving_goal_checker
from tests.test_task_intelligence import CERT_BRIEF, CERT_CRIT, cert_judge

CERT = "Certificate of Completion. This certifies that Aarav Mehta has successfully completed the Python course."
CERT2 = "Certificate of Completion. This certifies that Priya Shah has successfully completed the Data course."
INVOICE = "Invoice 4471. Total amount due 500 rupees by 30 March. Thank you for your business."


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "Downloads"
    d.mkdir()
    _write_pdf(str(d / "python_cert.pdf"), CERT)
    _write_pdf(str(d / "data_cert.pdf"), CERT2)
    _write_pdf(str(d / "invoice.pdf"), INVOICE)
    return str(d)


def _toolbox(**kw):
    st = TaskState(goal="put my certificates in a certificates folder")
    tb = TaskToolbox(st, analyst=kw.pop("analyst", None) or DocumentAnalyst(judge=cert_judge(), mode="local"),
                     require_brief=True, **kw)
    assert tb.execute("define_task", CERT_BRIEF).ok
    return st, tb


def _run(tb, name, args, answer="yes"):
    out = tb.execute(name, args)
    while out.approval is not None:
        out = tb.resume(out.approval, answer)
    return out


def _sid(out, prefix):
    import re
    return re.search(rf"\b({prefix}_\d+)\b", out.output).group(1)


def _rewrite(path, text):
    _write_pdf(path, text)
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))  # a clearly different version


# ───────────────────────────── P0-1 only plain approvals execute ─────────────────────────────

YES_BUT = ["Yes, but can you wait a minute?", "Yes, but can you show me the list first?",
           "Yes, but can you do it next week?"]


@pytest.mark.parametrize("reply", YES_BUT)
def test_yes_but_is_never_an_approval(reply):
    req = ApprovalRequest("transfer", "Move 2 files into certificates?", fileops.plan_transfer("move", [], "x"),
                          frozenset({"them", "all", "files", "it", "go", "do"}))
    decision, msg = interpret_reply(reply, req)
    assert decision == "condition" and msg.startswith("I haven't started")
    assert not yes_with_time_question(reply)


def test_plain_and_duration_approvals_still_work():
    req = ApprovalRequest("read", "May I read them?", {}, frozenset({"read", "them", "it", "go"}))
    for reply in ("yes", "yes please", "okay, go ahead", "yes, read them"):
        assert interpret_reply(reply, req)[0] == "yes", reply
    assert yes_with_time_question("Yes, and how long will it take?")
    assert not yes_with_time_question("Yes, but how long will it take?")


def _move_manager(planner, spoken):
    return TaskManager(llm_factory=lambda: planner, notify=spoken.append, scanner=DocumentScanner(),
                       analyst_factory=lambda: DocumentAnalyst(judge=cert_judge(), mode="local"),
                       goal_checker_factory=approving_goal_checker)


def _move_steps(folder, extra=()):
    return [[("define_task", CERT_BRIEF)],
            [("move_files", {"destination": "certificates",
                             "paths": [os.path.join(folder, "python_cert.pdf"), os.path.join(folder, "data_cert.pdf")]})],
            *extra,
            [("finish_task", {"summary": "Waiting for the user.", "blocked": True})]]


@pytest.mark.parametrize("reply", YES_BUT)
def test_yes_but_moves_nothing_and_a_later_yes_cannot_run_the_old_request(folder, reply):
    planner = ScriptedPlanner(_move_steps(folder))
    spoken = []
    tm = _move_manager(planner, spoken)
    tm.start_task("put my certificates in a certificates folder")
    tm.state.grant_folder(folder)
    _wait(lambda: tm.engine.pending is not None)
    answer = tm.route(reply)
    assert answer.startswith("I haven't started")
    _wait(lambda: not tm.active)
    assert tm.route("yes") is None
    assert not os.path.exists(os.path.join(folder, "certificates"))
    assert os.path.exists(os.path.join(folder, "python_cert.pdf")) and os.path.exists(os.path.join(folder, "data_cert.pdf"))
    outputs = [r["output"] for batch in planner.tool_results for r in batch]
    assert any("Not approved" in o and reply in o and "withdrawn" in o for o in outputs)


def test_a_declined_operation_is_not_asked_again(folder):
    paths = [os.path.join(folder, "python_cert.pdf"), os.path.join(folder, "data_cert.pdf")]
    again = [("move_files", {"destination": "certificates", "paths": paths})]
    planner = ScriptedPlanner(_move_steps(folder, extra=[again]))
    spoken = []
    tm = _move_manager(planner, spoken)
    tm.start_task("put my certificates in a certificates folder")
    tm.state.grant_folder(folder)
    _wait(lambda: tm.engine.pending is not None)
    tm.route("no")
    _wait(lambda: not tm.active)
    assert sum(1 for s in spoken if s.startswith("Move 2 files")) == 1  # asked once
    outputs = [r["output"] for batch in planner.tool_results for r in batch]
    assert any(o.startswith("Not asked: the user already declined exactly this") for o in outputs)
    assert not os.path.exists(os.path.join(folder, "certificates"))


# ───────────────────────────── P0-2 verdicts bound to file versions ─────────────────────────────

def test_a_certificate_replaced_by_an_invoice_is_never_moved_from_the_old_set(folder):
    st, tb = _toolbox()
    scan = _run(tb, "scan_documents", {"folders": [folder]})
    old = _run(tb, "classify_documents", {"scan_set": _sid(scan, "scan"), **CERT_CRIT})
    old_id = _sid(old, "classify")
    cert = os.path.join(folder, "python_cert.pdf")
    assert {i["path"]: i["verdict"] for i in st.result_sets[old_id].items}[cert] == "match"
    _rewrite(cert, INVOICE)
    scan2 = _run(tb, "scan_documents", {"folders": [folder]})
    new = _run(tb, "classify_documents", {"scan_set": _sid(scan2, "scan"), **CERT_CRIT})
    assert {i["path"]: i["verdict"] for i in st.result_sets[_sid(new, "classify")].items}[cert] == "no_match"
    stale = [i for i in st.result_sets[old_id].items if i["path"] == cert][0]
    assert stale.get("stale") is True
    move = tb.execute("move_files", {"destination": "certificates", "set_id": old_id})
    assert move.approval is not None and "python_cert.pdf" not in move.approval.question
    assert "data_cert.pdf" in move.approval.question  # the unchanged certificate can still be moved


def test_old_scan_text_is_not_judged_after_the_file_changed(folder):
    st, tb = _toolbox()
    scan = _run(tb, "scan_documents", {"folders": [folder]})
    _rewrite(os.path.join(folder, "python_cert.pdf"), INVOICE)  # changed, not rescanned
    out = _run(tb, "classify_documents", {"scan_set": _sid(scan, "scan"), **CERT_CRIT})
    paths = {os.path.basename(i["path"]) for i in st.result_sets[_sid(out, "classify")].items}
    assert "python_cert.pdf" not in paths and "1 changed since they were read" in out.output


def test_file_modified_while_queued_for_an_approved_scan_is_not_read(folder):
    target = os.path.join(folder, "invoice.pdf")
    calls = []

    def extractor(path):
        from tanvi.tasks.extract import extract_document
        if not calls:  # while the first file is read, another queued file changes
            _rewrite(target, INVOICE + " Paid.")
        calls.append(os.path.basename(path))
        return extract_document(path)
    paths = sorted(os.path.join(folder, n) for n in os.listdir(folder))
    paths.remove(target)
    paths.append(target)  # read last
    st, tb = _toolbox(scanner=DocumentScanner(workers=1, extractor=extractor))
    out = _run(tb, "scan_documents", {"from_set": _files_set(tb, folder, paths)})
    assert "invoice.pdf" not in calls
    rec = [i for i in st.result_sets[_sid(out, "scan")].items if i["path"] == target][0]
    assert rec["status"] == "skipped" and rec["reason"] == "changed after you approved reading it"
    assert st.result_sets[_sid(out, "scan")].meta["complete"] is False


def test_file_changed_while_being_read_is_discarded(folder):
    target = os.path.join(folder, "invoice.pdf")

    def extractor(path):
        from tanvi.tasks.extract import extract_document
        ex = extract_document(path)
        if path == target:
            _rewrite(target, INVOICE + " Paid.")
        return ex
    rep = DocumentScanner(workers=1, extractor=extractor).scan([folder])
    rec = [r for r in rep.records if r.path == target][0]
    assert rec.status == "skipped" and rec.reason == "changed while it was being read" and not rep.complete()


def _files_set(tb, folder, order=None):
    out = tb.execute("find_files", {"folders": [folder]})
    sid = _sid(out, "files")
    if order:
        rs = tb.state.result_sets[sid]
        rank = {p: i for i, p in enumerate(order)}
        rs.items.sort(key=lambda it: rank.get(it["path"], 0))
    return sid


# ───────────────────────────── P0-3 cloud consent ─────────────────────────────

def _cloud_toolbox():
    return _toolbox(analyst=DocumentAnalyst(judge=cert_judge(), mode="hybrid"), planner_is_cloud=True)


def test_cloud_consent_covers_one_version_and_refusal_revokes_everything(folder):
    st, tb = _cloud_toolbox()
    a, b = os.path.join(folder, "python_cert.pdf"), os.path.join(folder, "data_cert.pdf")
    first = tb.execute("read_document", {"path": a})
    assert first.approval.kind == "read_one"
    second = tb.resume(first.approval, "yes")
    assert second.approval is not None and second.approval.kind == "cloud"
    shown = tb.resume(second.approval, "yes")
    assert "Aarav" in shown.output
    # Content replaced: the earlier consent does not carry over
    _rewrite(a, CERT2.replace("Priya Shah", "Kabir Rao"))
    out = tb.execute("read_document", {"path": a})
    assert out.approval.kind == "read_one"  # the read grant was for the old version too
    out = tb.resume(out.approval, "yes")
    assert out.approval is not None and out.approval.kind == "cloud", out.output
    # The user refuses for another document: every earlier grant is void too
    other = tb.resume(tb.execute("read_document", {"path": b}).approval, "yes")
    assert other.approval.kind == "cloud"
    refused = tb.resume(other.approval, "declined")
    assert not refused.ok and st.cloud_declined
    again = tb.execute("read_document", {"path": a})
    again = tb.resume(again.approval, "yes") if again.approval else again
    assert again.approval is None and not again.ok and "Kabir" not in again.output and "Aarav" not in again.output


def test_consent_given_after_the_file_changed_sends_nothing(folder):
    st, tb = _cloud_toolbox()
    a = os.path.join(folder, "python_cert.pdf")
    req = tb.resume(tb.execute("read_document", {"path": a}).approval, "yes").approval
    _rewrite(a, INVOICE)  # changes between the question and the answer
    out = tb.resume(req, "yes")
    assert not out.ok and "changed after the user agreed" in out.output and st.cloud_doc_consent == []


def test_engine_asks_both_approvals_and_returns_the_real_result(folder):
    a = os.path.join(folder, "python_cert.pdf")
    planner = ScriptedPlanner([[("define_task", CERT_BRIEF)], [("read_document", {"path": a})],
                               [("finish_task", {"summary": "Read it.", "blocked": True})]])
    spoken = []
    tm = TaskManager(llm_factory=lambda: planner, notify=spoken.append, scanner=DocumentScanner(),
                     analyst_factory=lambda: DocumentAnalyst(judge=cert_judge(), mode="hybrid"),
                     goal_checker_factory=approving_goal_checker)
    tm.start_task("what does my python certificate say")
    _wait(lambda: tm.engine.pending is not None and tm.engine.pending.kind == "read_one")
    tm.route("yes")
    _wait(lambda: tm.engine.pending is not None and tm.engine.pending.kind == "cloud")
    tm.route("yes")
    _wait(lambda: not tm.active)
    result = planner.tool_results[1][0]["output"]
    assert result.startswith("Content of python_cert.pdf") and "Aarav" in result


# ───────────────────────────── P0-4 goal verification ─────────────────────────────

def _state_with_brief():
    st = TaskState(goal="put my certificates in a certificates folder")
    st.brief = dict(CERT_BRIEF)
    return st


def test_no_checker_is_never_success():
    v = GoalChecker().verify(_state_with_brief(), None, "Done.")
    assert not v.achieved and v.unverified


@pytest.mark.parametrize("answer,unverified", [
    ({"achieved": True, "unmet": ["the certificates were never moved"], "next_steps": [], "needs_user": "",
      "checks": [{"check": "moved", "met": True, "evidence": "x"}]}, False),
    ({"achieved": True, "unmet": [], "next_steps": [], "needs_user": "",
      "checks": [{"check": "all certificates are in the folder", "met": False, "evidence": ""},
                 {"check": "nothing else moved", "met": True, "evidence": "journal"}]}, False),
    ({"achieved": True, "unmet": [], "next_steps": [], "needs_user": ""}, True),  # no evidence at all
    ({"achieved": True, "unmet": [], "next_steps": [], "needs_user": "",
      "checks": [{"check": "a", "met": True, "evidence": ""}, {"check": "b", "met": True, "evidence": "y"}]}, True),
])
def test_contradictory_or_evidence_free_success_is_rejected(answer, unverified):
    v = GoalChecker(lambda p: json.dumps(answer)).verify(_state_with_brief(), None, "Done.")
    assert not v.achieved and v.unverified is unverified


def test_evidence_for_every_check_is_success():
    v = GoalChecker(approving_checker).verify(_state_with_brief(), None, "Done.")
    assert v.achieved


def test_confirmed_matches_but_no_file_operation_is_not_success(folder):
    st, tb = _toolbox()
    scan = _run(tb, "scan_documents", {"folders": [folder]})
    _run(tb, "classify_documents", {"scan_set": _sid(scan, "scan"), **CERT_CRIT})
    v = GoalChecker(approving_checker).verify(st, tb, "All set.")
    assert not v.achieved and any("no file operation was completed" in u for u in v.unmet)


def test_evidence_record_carries_partial_and_changed_coverage(folder):
    st, tb = _toolbox()
    scan = _run(tb, "scan_documents", {"folders": [folder]})
    rs = st.result_sets[_sid(scan, "scan")]
    rs.meta.update({"complete": False, "incomplete_reason": "1 only partly read", "partly_read": 1,
                    "changed_after_approval": 2})
    rec = evidence_record(st, tb)
    assert "NOT complete: 1 only partly read" in rec and "1 documents only partly read" in rec
    assert "2 files changed after approval" in rec


# ───────────────────────────── P0-5 file integrity ─────────────────────────────

def _corrupting_copy(real):
    def _copy(src, dst, *a, **k):
        real(src, dst, *a, **k)
        data = bytearray(open(dst, "rb").read())
        data[len(data) // 2] ^= 0xFF  # same size, different content
        open(dst, "wb").write(bytes(data))
        return dst
    return _copy


def test_same_size_corrupted_copy_is_a_failure_and_leaves_nothing_behind(folder, tmp_path, monkeypatch):
    monkeypatch.setattr(fileops.shutil, "copy2", _corrupting_copy(shutil.copy2))
    src = os.path.join(folder, "python_cert.pdf")
    before = fileops.file_digest(src)
    rec = fileops.execute_plan(fileops.plan_transfer("copy", [src], str(tmp_path / "out")))
    item = rec.items[0]
    assert item.status == "failed" and "didn't match the original" in item.reason
    assert not os.path.exists(item.dest) and fileops.file_digest(src) == before
    assert not [n for n in os.listdir(tmp_path / "out") if n.endswith(".part")]


def test_cross_drive_move_keeps_the_source_until_the_copy_is_verified(folder, tmp_path, monkeypatch):
    src = os.path.join(folder, "python_cert.pdf")
    real_rename = os.rename

    def rename(a, b):
        if os.path.abspath(a) == os.path.abspath(src):
            err = OSError("different drive")
            err.winerror = 17
            raise err
        return real_rename(a, b)
    monkeypatch.setattr(fileops.os, "rename", rename)
    monkeypatch.setattr(fileops.shutil, "copy2", _corrupting_copy(shutil.copy2))
    before = fileops.file_digest(src)
    rec = fileops.execute_plan(fileops.plan_transfer("move", [src], str(tmp_path / "D")))
    assert rec.items[0].status == "failed" and os.path.exists(src) and fileops.file_digest(src) == before
    assert not os.path.exists(rec.items[0].dest)


def test_cross_drive_move_with_a_good_copy_completes(folder, tmp_path, monkeypatch):
    src = os.path.join(folder, "python_cert.pdf")
    real_rename = os.rename

    def rename(a, b):
        if os.path.abspath(a) == os.path.abspath(src):
            err = OSError("different drive")
            err.winerror = 17
            raise err
        return real_rename(a, b)
    monkeypatch.setattr(fileops.os, "rename", rename)
    before = fileops.file_digest(src)
    rec = fileops.execute_plan(fileops.plan_transfer("move", [src], str(tmp_path / "D")))
    item = rec.items[0]
    assert item.status == "done" and not os.path.exists(src) and fileops.file_digest(item.dest) == before


# ───────────────────────────── P1-6 selection consistency ─────────────────────────────

@pytest.fixture
def mixed(folder):
    _text_image(os.path.join(folder, "award_photo.png"), "Certificate of Completion awarded to Aarav Mehta")
    return folder


def test_find_files_sets_carry_kind_and_roots(mixed):
    st, tb = _toolbox()
    rs = st.result_sets[_files_set(tb, mixed)]
    kinds = {os.path.basename(i["path"]): i["kind"] for i in rs.items}
    assert kinds["award_photo.png"] == "image" and kinds["invoice.pdf"] == "document"
    assert rs.meta["roots"] == [os.path.abspath(mixed)]


@pytest.mark.parametrize("route", ["find_files", "folders"])
def test_kind_selection_is_identical_on_every_route(mixed, route):
    for kind, expect in (("image", {"award_photo.png"}), ("document", {"python_cert.pdf", "data_cert.pdf", "invoice.pdf"})):
        st, tb = _toolbox()
        args = {"kinds": [kind]}
        args.update({"from_set": _files_set(tb, mixed)} if route == "find_files" else {"folders": [mixed]})
        out = _run(tb, "scan_documents", args)
        got = {os.path.basename(i["path"]) for i in st.result_sets[_sid(out, "scan")].items}
        assert got == expect, (route, kind, got)


def test_image_only_scan_works_even_with_doc_only_brief_or_without_brief(mixed):
    st = TaskState(goal="check images")
    tb = TaskToolbox(st, analyst=DocumentAnalyst(judge=cert_judge(), mode="local"), require_brief=True)
    assert tb.execute("define_task", {**CERT_BRIEF, "likely_forms": ["pdf"]}).ok
    for args in ({"folders": [mixed], "kinds": ["image"]}, {"from_set": _files_set(tb, mixed), "kinds": ["image"]}):
        out = _run(tb, "scan_documents", args)
        got = {os.path.basename(i["path"]) for i in st.result_sets[_sid(out, "scan")].items}
        assert got == {"award_photo.png"}, (args, got)
    st_nb = TaskState(goal="check images")
    tb_nb = TaskToolbox(st_nb, analyst=DocumentAnalyst(judge=cert_judge(), mode="local"), require_brief=False)
    req = tb_nb.execute("scan_documents", {"folders": [mixed], "kinds": ["image"]}).approval
    assert "1 images" in req.question and "documents" not in req.question
    out_nb = tb_nb.resume(req, "yes")
    assert {os.path.basename(i["path"]) for i in st_nb.result_sets[_sid(out_nb, "scan")].items} == {"award_photo.png"}


# ───────────────────────────── P1-7 reporting accuracy ─────────────────────────────

def test_empty_images_and_unreadable_files_are_reported_apart(folder):
    import pymupdf
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 300, 300), 0)
    pix.clear_with(255)
    pix.save(os.path.join(folder, "blank_photo.png"))
    with open(os.path.join(folder, "broken.pdf"), "wb") as fh:
        fh.write(b"%PDF-1.4 this is not really a pdf")
    st, tb = _toolbox()
    scan = _run(tb, "scan_documents", {"folders": [folder], "include_images": True})
    out = _run(tb, "classify_documents", {"scan_set": _sid(scan, "scan"), **CERT_CRIT})
    assert "1 with no readable text (e.g. photos without writing)" in out.output, out.output
    assert "1 unreadable (damaged, locked or password-protected)" in out.output
    meta = st.result_sets[_sid(out, "classify")].meta["not_judged"]
    assert sum(meta.values()) == 2


def test_unverified_without_changes_does_not_claim_work():
    planner = ScriptedPlanner([[("define_task", CERT_BRIEF)], [("finish_task", {"summary": "Checked."})]])
    tm = TaskManager(llm_factory=lambda: planner, notify=lambda _t: None)  # no checker available
    tm.start_task("x")
    _wait(lambda: not tm.active)
    assert tm.state.status == "unverified"
    assert "I did the work" not in tm.state.final_report and "didn't change anything" in tm.state.final_report
