"""
tests/test_task_review_fixes.py — Regression tests for the independent review of 3dc68df, in PRODUCTION
mode (the task brief is required, exactly as in the running app).

P0: conditional approvals, exact read grants, scoped cloud consent, strict goal verification,
    cancellation priority, evidence-based crash recovery.
P1: survey file-level exceptions, one selection policy for every route, OCR coverage, cache-aware
    estimates, transfer eligibility and rename display.
"""

import json
import os
import re
import shutil
import threading
import time

import pytest

from tanvi.tasks import fileops
from tanvi.tasks.analyst import DocumentAnalyst
from tanvi.tasks.benchmark import _text_image, _write_pdf, build_messy_downloads
from tanvi.tasks.confirm import conditions_in, interpret_reply
from tanvi.tasks.doc_index import DocumentIndex
from tanvi.tasks.extract import extract_document
from tanvi.tasks.manager import TaskManager
from tanvi.tasks.scanner import DocumentScanner
from tanvi.tasks.state import TaskState
from tanvi.tasks.survey import survey
from tanvi.tasks.tools import ApprovalRequest, TaskToolbox
from tanvi.tasks.verify import GoalChecker
from tests.test_task_engine import approving_checker, approving_goal_checker, ScriptedPlanner, _wait
from tests.test_hybrid_documents import FakeJudge, RESUME, UNSURE, cloud_rule, local_rule
from tests.test_task_intelligence import CERT_BRIEF, CERT_CRIT, cert_judge


@pytest.fixture
def messy(tmp_path):
    folder = str(tmp_path / "Downloads")
    info = build_messy_downloads(folder)
    return folder, info


def _prod(planner, spoken=None, analyst=None, **kw):
    """A TaskManager exactly as production builds it: brief required (the default)."""
    return TaskManager(llm_factory=lambda: planner, notify=(spoken if spoken is not None else []).append,
                       scanner=kw.pop("scanner", DocumentScanner()),
                       analyst_factory=lambda: analyst or DocumentAnalyst(judge=cert_judge(), mode="local"),
                       **{"goal_checker_factory": approving_goal_checker, **kw})


def _toolbox(analyst=None, **kw):
    st = TaskState(goal="g")
    tb = TaskToolbox(st, analyst=analyst or DocumentAnalyst(judge=cert_judge(), mode="local"), require_brief=True, **kw)
    assert tb.execute("define_task", CERT_BRIEF).ok
    return st, tb


# ───────────────────────────── P0-1 conditional approvals ─────────────────────────────

@pytest.mark.parametrize("reply", [
    "yes but only the PDFs", "yes, after lunch", "yes, except the Camera folder", "yes if it's quick",
    "yes, just the first 5", "okay, skip the images", "yes, in an hour", "yes, but not the template",
])
def test_restrictions_are_never_dropped(reply):
    req = ApprovalRequest("read", "May I read the 8 documents?", {}, frozenset({"read", "them"}))
    decision, msg = interpret_reply(reply, req)
    assert decision == "condition", (reply, decision)
    assert "I haven't started" in msg


def test_plain_answers_still_work():
    req = ApprovalRequest("read", "May I read them?", {}, frozenset({"read", "them", "it", "go"}))
    assert interpret_reply("yes", req)[0] == "yes" and interpret_reply("yes, go ahead", req)[0] == "yes"
    assert interpret_reply("no, don't read them if you can avoid it", req)[0] == "no"
    assert conditions_in("yes please") == []
    assert interpret_reply("no problem, go ahead", req)[0] != "no"


def test_yes_with_condition_and_question_defers_and_tells_the_planner(messy):
    folder, _ = messy
    planner = ScriptedPlanner([[("define_task", CERT_BRIEF)], [("survey_folders", {"folders": [folder]})],
                               [("scan_documents", {"from_set": "candidates_1", "kinds": ["document"]})],
                               [("finish_task", {"summary": "Stopped.", "blocked": True})]])
    tm = _prod(planner)
    tm.start_task("sort my certificates in downloads")
    _wait(lambda: tm.state.status == "awaiting_user")
    reply = tm.route("Yes, but only the PDFs, and how long will it take?")
    assert reply.startswith("I haven't started") and "only" in reply
    _wait(lambda: not tm.active)
    # The approval was withdrawn, not left pending: nothing was read, and the planner got the user's words
    assert not any(rs.kind == "scan" for rs in tm.state.result_sets.values())
    outputs = [r["output"] for batch in planner.tool_results for r in batch]
    assert any("Not approved" in o and "only the PDFs" in o and "withdrawn" in o for o in outputs)
    assert tm.route("yes") is None  # a later yes has nothing left to run


# ───────────────────────────── P0-2 exact read grants ─────────────────────────────

def test_survey_approval_grants_only_the_selected_files(messy):
    folder, _ = messy
    st, tb = _toolbox()
    tb.execute("survey_folders", {"folders": [folder]})
    req = tb.execute("scan_documents", {"from_set": "candidates_1", "kinds": ["document"]}).approval
    tb.resume(req)
    assert st.is_read_granted(os.path.join(folder, "resume.pdf"))
    assert not st.folder_grants  # no folder-level access was created
    sibling = os.path.join(folder, "notes.txt")  # same folder, excluded by the brief (not a certificate form)
    assert not st.is_read_granted(sibling)
    assert tb.execute("read_document", {"path": sibling}).approval is not None


def test_file_changed_between_approval_and_reading_is_not_read(messy):
    folder, _ = messy
    st, tb = _toolbox()
    tb.execute("survey_folders", {"folders": [folder]})
    req = tb.execute("scan_documents", {"from_set": "candidates_1", "kinds": ["document"]}).approval
    time.sleep(0.01)
    with open(os.path.join(folder, "resume.pdf"), "ab") as fh:
        fh.write(b"\n% appended after approval")
    out = tb.resume(req).output
    assert "changed after the user approved" in out and "resume.pdf" in out
    assert not st.is_read_granted(os.path.join(folder, "resume.pdf"))


# ───────────────────────────── P0-3 scoped cloud consent ─────────────────────────────

def test_document_text_needs_consent_per_document_even_after_task_wide_consent(tmp_path):
    for n, t in (("a.txt", UNSURE + " alpha"), ("b.txt", UNSURE + " beta")):
        (tmp_path / n).write_text(t)
    st, tb = _toolbox(DocumentAnalyst(judge=FakeJudge(local_rule), cloud_judge=FakeJudge(cloud_rule), mode="hybrid"))
    st.grant_folder(str(tmp_path))
    st.cloud_consent = True  # task-wide consent for classification excerpts
    req_a = tb.execute("read_document", {"path": str(tmp_path / "a.txt")}).approval
    assert req_a is not None and "just this one document" in req_a.question
    assert "alpha" in tb.resume(req_a).output
    req_b = tb.execute("read_document", {"path": str(tmp_path / "b.txt")}).approval
    assert req_b is not None  # consent for a.txt does not cover b.txt


def test_classification_consent_states_its_task_wide_scope(tmp_path):
    for n, t in (("cv.pdf", RESUME), ("note.pdf", UNSURE)):
        _write_pdf(str(tmp_path / n), t)
    st, tb = _toolbox(DocumentAnalyst(judge=FakeJudge(local_rule), cloud_judge=FakeJudge(cloud_rule), mode="hybrid"))
    req = tb.execute("scan_documents", {"folders": [str(tmp_path)]}).approval
    tb.resume(req)
    req = tb.execute("classify_documents", {"scan_set": "scan_1", "label": "resume", "description": "a CV",
                                            "positive_signals": ["education", "skills"]}).approval
    assert req is not None and "covers short excerpts for the rest of this task" in req.question


# ───────────────────────────── P0-4 strict goal verification ─────────────────────────────

def _run_with_checker(answer):
    planner = ScriptedPlanner([[("define_task", CERT_BRIEF)]] + [[("finish_task", {"summary": "Done."})]] * 6)
    fn = answer if callable(answer) else (lambda prompt: answer)
    tm = TaskManager(llm_factory=lambda: planner, notify=lambda _t: None, goal_checker_factory=lambda: GoalChecker(fn))
    tm.start_task("x")
    _wait(lambda: not tm.active)
    return tm, planner


@pytest.mark.parametrize("answer", [
    '{"achieved": "false"}', '{"achieved": "true"}', '{"achieved": 1}', "not json at all",
    '{"achieved": true, "unmet": "nothing"}', '{"verdict": "done"}',
])
def test_invalid_checker_answers_are_never_success(answer):
    tm, _ = _run_with_checker(answer)
    assert tm.state.status == "unverified" and "couldn't verify" in tm.state.final_report


def test_checker_outage_is_unverified():
    def down(prompt):
        raise TimeoutError("slow")
    tm, _ = _run_with_checker(down)
    assert tm.state.status == "unverified"


def test_negative_verdict_without_reasons_still_counts_as_not_achieved():
    tm, planner = _run_with_checker('{"achieved": false, "unmet": [], "next_steps": []}')
    assert "gave no reason" in planner.tool_results[1][0]["output"]
    assert tm.state.status == "partial"


def test_only_a_real_true_completes():
    tm, _ = _run_with_checker(approving_checker)
    assert tm.state.status == "done"


# ───────────────────────────── P0-5 cancellation priority ─────────────────────────────

def test_cancel_during_an_approval_cancels_the_task_not_just_the_step(messy):
    folder, _ = messy
    planner = ScriptedPlanner([[("define_task", CERT_BRIEF)], [("survey_folders", {"folders": [folder]})],
                               [("scan_documents", {"from_set": "candidates_1"})],
                               [("finish_task", {"summary": "x"})]])
    tm = _prod(planner)
    tm.start_task("sort certificates")
    _wait(lambda: tm.state.status == "awaiting_user")
    assert tm.route("cancel") == "Stopping now."
    _wait(lambda: not tm.active)
    assert tm.state.status == "cancelled" and len(planner.prompts) == 3


def test_cancel_during_verification_wins_over_success():
    holder = {}

    def checker(prompt):
        holder["tm"].engine.cancel()  # the user cancels while the goal check is running
        return '{"achieved": true, "unmet": [], "next_steps": [], "needs_user": ""}'
    planner = ScriptedPlanner([[("define_task", CERT_BRIEF)], [("finish_task", {"summary": "Done."})]])
    tm = TaskManager(llm_factory=lambda: planner, notify=lambda _t: None, goal_checker_factory=lambda: GoalChecker(checker))
    holder["tm"] = tm
    tm.start_task("x")
    _wait(lambda: not tm.active)
    assert tm.state.status == "cancelled"


# ───────────────────────────── P0-6 evidence-based recovery ─────────────────────────────

def _interrupted(tmp_path, dest_content: bytes):
    src = tmp_path / "cert.pdf"
    src.write_bytes(b"%PDF original certificate bytes")
    plan = fileops.plan_transfer("copy", [str(src)], str(tmp_path / "out"))
    rec = fileops.OperationRecord("crash-" + str(time.time_ns()), "copy", plan.destination, True, plan.items,
                                  time.time(), state="in_progress")
    item = rec.items[0]
    item.status, item.pre_digest = "in_progress", fileops.file_digest(str(src))
    fileops._save(rec)
    os.makedirs(plan.destination, exist_ok=True)
    with open(item.dest, "wb") as fh:  # what is on disk at the destination after the "crash"
        fh.write(dest_content)
    return rec


def test_unrelated_destination_file_is_never_treated_as_recovered(tmp_path):
    rec = _interrupted(tmp_path, b"someone else's file, different size")
    notes = fileops.recover_interrupted_operations()
    after = fileops.load_operation(rec.op_id)
    assert after.items[0].status == "uncertain" and any("couldn't be confirmed" in n for n in notes)
    ok, msg = fileops.undo_operation(rec.op_id)
    assert not ok and "left it" in msg and os.path.exists(after.items[0].dest)  # never deleted


def test_same_size_but_different_content_is_also_uncertain(tmp_path):
    rec = _interrupted(tmp_path, b"%PDF original certificate BYTES")  # same length, different bytes
    fileops.recover_interrupted_operations()
    assert fileops.load_operation(rec.op_id).items[0].status == "uncertain"


def test_true_copy_is_recovered_and_undoable(tmp_path):
    rec = _interrupted(tmp_path, b"%PDF original certificate bytes")
    fileops.recover_interrupted_operations()
    assert fileops.load_operation(rec.op_id).items[0].status == "done"
    assert fileops.undo_operation(rec.op_id)[0]


# ───────────────────────────── P1-7 survey exceptions ─────────────────────────────

def test_numbered_document_series_is_not_a_dataset(tmp_path):
    forms = tmp_path / "exam_forms"
    forms.mkdir()
    for i in range(150):
        _write_pdf_light(forms / f"exam_form_{i:03d}.pdf", f"EXAMINATION FORM {i}")
    res = survey([str(tmp_path)], (".pdf",), ["exam", "form"])
    assert len(res.candidates) == 150 and not any(c.kind == "dataset" for c in res.collections)


def _write_pdf_light(path, text):
    import pymupdf
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), text)
    d.save(str(path))
    d.close()


def test_plausible_outliers_inside_a_dataset_folder_are_kept(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(200):
        (frames / f"frame_{i:05d}.bmp").write_bytes(b"BM" + b"\x00" * 20000)
    _text_image(str(frames / "my_certificate.png"), "CERTIFICATE OF COMPLETION awarded to me")
    _write_pdf_light(frames / "award.pdf", "Award certificate")
    res = survey([str(tmp_path)], (".pdf", ".png", ".bmp"), ["certificate"])
    names = sorted(os.path.basename(c["path"]) for c in res.candidates)
    assert names == ["award.pdf", "my_certificate.png"]
    assert res.excluded["in a dataset"] == 200


def test_small_images_are_ranked_low_not_rejected(tmp_path):
    (tmp_path / "tiny_cert.png").write_bytes(b"\x89PNG" + b"\x00" * 3000)
    res = survey([str(tmp_path)], (".png",), ["cert"])
    assert len(res.candidates) == 1 and "very small" in res.candidates[0]["why"]


# ───────────────────────────── P1-8 one selection policy ─────────────────────────────

def _spy_scanner():
    read = []

    def spy(path, **kw):
        read.append(path)
        return extract_document(path)
    return DocumentScanner(extractor=spy), read


def test_direct_folder_scan_uses_the_survey_policy(messy):
    folder, _ = messy
    scanner, read = _spy_scanner()
    st = TaskState(goal="g")
    tb = TaskToolbox(st, scanner=scanner, analyst=DocumentAnalyst(mode="local"), require_brief=True)
    tb.execute("define_task", CERT_BRIEF)
    req = tb.execute("scan_documents", {"folders": [folder]}).approval
    assert "skip" in req.question
    tb.resume(req)
    assert read and not any("frames" in p or p.endswith((".dat", ".pth", ".js", ".exe")) for p in read)


def test_find_files_route_is_filtered_the_same_way(messy):
    folder, _ = messy
    scanner, read = _spy_scanner()
    st = TaskState(goal="g")
    tb = TaskToolbox(st, scanner=scanner, analyst=DocumentAnalyst(mode="local"), require_brief=True)
    tb.execute("define_task", CERT_BRIEF)
    st.grant_folder(folder)
    tb.execute("find_files", {"folders": [folder]})
    out = tb.execute("scan_documents", {"from_set": "files_1"}).output
    assert "Not queued under this task's selection policy" in out
    assert not any("frames" in p or "shards" in p for p in read)


# ───────────────────────────── P1-9 OCR coverage ─────────────────────────────

def test_scanned_pages_beyond_the_ocr_limit_mark_the_document_partial(tmp_path):
    import pymupdf
    src = pymupdf.open()
    for i in range(4):
        src.new_page().insert_textbox(pymupdf.Rect(50, 50, 500, 700), f"Scanned page {i} certificate text", fontsize=14)
    scanned = pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=90)
        scanned.new_page(width=page.rect.width, height=page.rect.height).insert_image(page.rect, stream=pix.tobytes("png"))
    path = str(tmp_path / "scan4.pdf")
    scanned.save(path)
    ex = extract_document(path, max_ocr_pages=3)
    assert ex.status == "ok" and not ex.complete


def test_ocr_failure_is_unreadable_not_empty(tmp_path, monkeypatch):
    import tanvi.tasks.extract as extract_mod
    img = str(tmp_path / "photo.png")
    _text_image(img, "CERTIFICATE")
    monkeypatch.setattr(extract_mod, "_ocr_image_bytes", lambda data: None)
    ex = extract_document(img)
    assert ex.status == "unreadable" and "OCR failed" in ex.reason


# ───────────────────────────── P1-10 warm-cache estimates ─────────────────────────────

def test_estimates_use_the_persistent_cache_and_measured_speed(messy, tmp_path):
    folder, _ = messy
    index = DocumentIndex(tmp_path / "idx.sqlite")
    scanner = DocumentScanner(index=index)
    st, tb = _toolbox()
    tb.scanner = scanner
    tb.execute("survey_folders", {"folders": [folder]})
    paths = [it["path"] for it in st.result_sets["candidates_1"].items]
    cold = tb._estimate(paths)
    scanner.scan([folder], paths=paths, include_images=True)  # an earlier task read them
    st2, tb2 = _toolbox()
    tb2.scanner = scanner
    warm = tb2._estimate(paths)
    assert cold > 5 and warm < 1  # unchanged files already read cost nothing
    index.set_meta("units_per_second", 100.0)
    assert tb2._estimate([os.path.join(folder, "resume.pdf") + "x"]) < 0.1  # calibrated speed is used
    index.close()


# ───────────────────────────── P1-11 transfer eligibility and rename display ─────────────────────────────

def test_raw_sets_cannot_be_moved_wholesale(messy):
    folder, _ = messy
    st, tb = _toolbox()
    tb.execute("survey_folders", {"folders": [folder]})
    out = tb.execute("move_files", {"set_id": "candidates_1", "destination": "sorted"})
    assert not out.ok and "not confirmed matches" in out.output
    req = tb.execute("scan_documents", {"from_set": "candidates_1", "kinds": ["document"]}).approval
    tb.resume(req)
    out2 = tb.execute("move_files", {"set_id": "scan_2", "destination": "sorted"})
    assert not out2.ok and "classify_documents" in out2.output
    tb.execute("classify_documents", {"scan_set": "scan_2", **CERT_CRIT})
    ok = tb.execute("move_files", {"set_id": "classify_3", "destination": "certificates"})
    assert ok.approval is not None and "Move 4 files" in ok.approval.question


def test_rename_approval_shows_old_and_new_names(tmp_path):
    (tmp_path / "scan001.pdf").write_text("x")
    st, tb = _toolbox()
    st.grant_folder(str(tmp_path))
    req = tb.execute("rename_files", {"renames": [f"{tmp_path / 'scan001.pdf'} => Certificate_Python"]}).approval
    assert "scan001.pdf to Certificate_Python.pdf" in req.question


# ───────────────────────────── found in the live run of this batch ─────────────────────────────

def test_per_operation_counts_are_valid_claims(tmp_path):
    for i in range(3):
        (tmp_path / f"c{i}.pdf").write_text(f"c{i}")
    st, tb = _toolbox()
    st.grant_folder(str(tmp_path))
    tb.resume(tb.execute("move_files", {"paths": [str(tmp_path / "c0.pdf"), str(tmp_path / "c1.pdf")], "destination": "out"}).approval)
    tb.resume(tb.execute("move_files", {"paths": [str(tmp_path / "c2.pdf")], "destination": "out"}).approval)
    assert not tb.unsupported_claims("I moved 2 certificates and 1 template into out.")
    assert not tb.unsupported_claims("I moved 3 files into out.")
    assert tb.unsupported_claims("I moved 5 files into out.")


def test_moving_an_uncertain_file_says_so_in_the_question(messy):
    folder, _ = messy
    st, tb = _toolbox()
    tb.execute("survey_folders", {"folders": [folder]})
    tb.resume(tb.execute("scan_documents", {"from_set": "candidates_1", "kinds": ["document"]}).approval)
    tb.execute("classify_documents", {"scan_set": "scan_2", **CERT_CRIT})
    cls = st.result_sets["classify_3"]
    tpl = next(it for it in cls.items if it["path"].endswith("certificate_template.pdf"))
    tpl["needs_review"], tpl["verdict"] = True, "possible"  # as Gemini judged it in the live run
    q = tb.execute("move_files", {"paths": [tpl["path"]], "destination": "certificates"}).approval.question
    assert "I'm NOT sure this is certificate" in q and "certificate_template.pdf" in q


def test_review_feedback_tells_the_planner_not_to_move_uncertain_files(messy):
    from tanvi.tasks.verify import deterministic_problems
    folder, _ = messy
    st, tb = _toolbox()
    from tanvi.tasks.state import ResultSet
    st.add_set(ResultSet("classify_1", "classification", "x", [], {"needs_review": 1, "label": "certificate"}))
    problems = deterministic_problems(st, tb, "I moved the certificates.")
    assert any("do NOT move or change them" in p for p in problems)
