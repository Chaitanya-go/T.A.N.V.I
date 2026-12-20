"""
tests/test_task_intelligence.py — "Understand the task, then work on it":
task brief before acting, metadata-only environment survey (datasets, models, code projects, programs
skipped; photo libraries kept but examined last), explicit file lists filtered by type, workload-aware
time estimates, yes-plus-question answers, TANVI explaining its own plan, reliable cancel, and the
goal-verification loop that keeps working until the goal is actually met.
Offline: scripted planners, fake judges, a synthetic messy Downloads folder.
"""

import json
import os
import re
import time

import pytest

from tanvi.tasks.analyst import DocumentAnalyst
from tanvi.tasks.benchmark import build_messy_downloads
from tanvi.tasks.brief import TaskBrief, forms_to_extensions
from tanvi.tasks.estimate import ThroughputEstimator, file_cost, format_duration, pre_estimate
from tanvi.tasks.manager import TaskManager
from tanvi.tasks.scanner import DocumentScanner
from tanvi.tasks.state import TaskState
from tanvi.tasks.survey import survey
from tanvi.tasks.tools import TaskToolbox
from tanvi.tasks.verify import GoalChecker
from tests.test_task_engine import approving_checker, approving_goal_checker, ScriptedPlanner, _wait


CERT_BRIEF = dict(
    objective="Put all of the user's certificates from Downloads into one folder named certificates",
    deliverable="every certificate in Downloads is inside Downloads/certificates; nothing else moved",
    target="certificates",
    likely_forms=["pdf", "word", "photo", "scan"],
    unlikely_forms=["video", "program", "model file", "dataset"],
    scope=["Downloads"],
    success_checks=["all certificates found are in the certificates folder", "no other files were moved"],
    strategy=["survey", "scan documents", "scan images", "classify", "move", "verify"],
)
CERT_CRIT = dict(label="certificate", description="a certificate of completion, award or participation",
                 positive_signals=["certificate", "certify", "completion", "successfully completed", "award"],
                 negative_signals=["template", "[name]"])


@pytest.fixture(scope="module")
def messy(tmp_path_factory):
    root = tmp_path_factory.mktemp("messy")
    folder = os.path.join(root, "Downloads")
    info = build_messy_downloads(folder)
    return folder, info


def cert_judge():
    def _call(prompt):
        out = []
        for doc_id, body in re.findall(r'<document id="([^"]+)"[^>]*>\n(.*?)\n</document>', prompt, re.DOTALL):
            low = body.lower()
            ok = "certif" in low and ("completed" in low or "completion" in low) and "[name]" not in low
            out.append({"id": doc_id, "verdict": "match" if ok else "no_match", "confidence": 0.95, "reason": "content"})
        return json.dumps({"results": out})
    _call.batch_size = 8
    _call.backend = "fake-local"
    return _call


# ───────────────────────────── brief ─────────────────────────────

def test_forms_map_to_readable_extensions_only():
    exts = forms_to_extensions(["pdf", "Word documents", "photo", "scan", ".heic", "video"])
    assert ".pdf" in exts and ".docx" in exts and ".jpg" in exts and ".png" in exts
    assert ".mp4" not in exts and ".heic" not in exts  # can't read: never queued


def test_explicitly_ruled_out_forms_are_removed():
    b = TaskBrief("find my receipts in Downloads", "x", "receipts", ["pdf", "image"], [".bmp"], success_checks=["y"])
    assert ".bmp" not in b.extensions() and ".png" in b.extensions()


def test_vague_brief_is_rejected():
    tb = TaskToolbox(TaskState(goal="g"), analyst=DocumentAnalyst(mode="local"))
    out = tb.execute("define_task", {"objective": "do it", "success_checks": []})
    assert not out.ok and "deliverable is missing" in out.output and "success_checks" in out.output


def test_nothing_runs_before_the_task_is_understood(tmp_path):
    tb = TaskToolbox(TaskState(goal="g"), analyst=DocumentAnalyst(mode="local"), require_brief=True)
    for name, args in (("scan_documents", {"folders": [str(tmp_path)]}), ("create_folder", {"path": str(tmp_path / "x")}),
                       ("open_app", {"param": "notepad"})):
        out = tb.execute(name, args)
        assert not out.ok and "define_task" in out.output
    assert not (tmp_path / "x").exists()
    assert tb.execute("define_task", CERT_BRIEF).ok
    assert tb.execute("survey_folders", {"folders": [str(tmp_path)]}).ok


# ───────────────────────────── survey ─────────────────────────────

def test_survey_skips_datasets_models_code_and_programs(messy):
    folder, info = messy
    b = TaskBrief(**CERT_BRIEF)
    res = survey([folder], b.extensions(), b.target_words())
    cand = {os.path.relpath(c["path"], folder) for c in res.candidates}
    assert info["certificates"] <= cand  # every certificate stays a candidate, including the camera-roll photo
    for c in cand:
        low = c.lower()
        assert not low.endswith((".exe", ".msi", ".zip", ".mp4", ".mp3", ".pth", ".dat", ".js"))
        assert not low.startswith(("train_data", "checkpoints"))
    # the only file kept from the code project is the name-matching outlier, ranked at the bottom
    assert [c for c in cand if c.lower().startswith("my_app")] == [os.path.join("my_app", "certificate_template.pdf")]
    tpl = next(c for c in res.candidates if c["path"].endswith("certificate_template.pdf"))
    top_docs = [c["rank"] for c in res.candidates if c["depth"] == 0 and c["kind"] == "document"]
    assert tpl["rank"] < min(top_docs) and "code project" in tpl["why"]
    kinds = {col.kind: col.excluded for col in res.collections}
    assert kinds == {"code project": True, "photo library": False, "model folder": True, "dataset": True}
    assert res.excluded["in a dataset"] == 500 and res.excluded["in a model folder"] == 5
    assert len(res.candidates) <= 46 and res.total_files == info["total"]  # ~600 files -> ~40 worth reading


def test_survey_ranks_named_matches_first_and_photo_library_last(messy):
    folder, _ = messy
    b = TaskBrief(**CERT_BRIEF)
    res = survey([folder], b.extensions(), b.target_words())
    names = [os.path.relpath(c["path"], folder) for c in res.candidates]
    assert names[0] == "Coursera_Python_Certificate.pdf"
    first_camera = next(i for i, n in enumerate(names) if n.startswith("Camera"))
    assert all(not n.startswith("Camera") for n in names[:first_camera]) and first_camera >= 9


def test_a_lone_bmp_scan_is_still_a_candidate(tmp_path):
    p = tmp_path / "scan.bmp"
    p.write_bytes(b"BM" + b"\x00" * 30000)
    b = TaskBrief(**CERT_BRIEF)
    res = survey([str(tmp_path)], b.extensions(), b.target_words())
    assert [os.path.basename(c["path"]) for c in res.candidates] == ["scan.bmp"]


def test_survey_tool_reports_reasons_and_estimate(messy):
    folder, _ = messy
    st = TaskState(goal="g")
    tb = TaskToolbox(st, analyst=DocumentAnalyst(mode="local"), require_brief=True)
    tb.execute("define_task", CERT_BRIEF)
    out = tb.execute("survey_folders", {"folders": [folder]}).output
    assert out.startswith("candidates_1:") and "dataset" in out and "EXCLUDED" in out and "photo library" in out
    assert "should take" in out and "Coursera_Python_Certificate.pdf" in out


def test_read_approval_uses_the_survey_and_grants_only_that_selection(messy):
    folder, _ = messy
    st = TaskState(goal="g")
    tb = TaskToolbox(st, analyst=DocumentAnalyst(mode="local"), require_brief=True)
    tb.execute("define_task", CERT_BRIEF)
    tb.execute("survey_folders", {"folders": [folder]})
    req = tb.execute("scan_documents", {"from_set": "candidates_1", "kinds": ["document"]}).approval
    assert req is not None
    assert re.search(r"May I read the 8 documents in .*Downloads that could be relevant", req.question)
    assert "skip 4 folders" in req.question and "It should take" in req.question and req.estimate_text


# ───────────────────────────── Phase 0 fixes ─────────────────────────────

def test_explicit_file_lists_are_filtered_by_type(messy):
    folder, _ = messy
    read = []

    def spy(path, **kw):
        read.append(path)
        from tanvi.tasks.extract import extract_document
        return extract_document(path)

    every = [os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs]
    rep = DocumentScanner(extractor=spy).scan([folder], paths=every)
    assert not any(p.lower().endswith((".exe", ".pth", ".dat", ".mp4", ".zip", ".js", ".json")) for p in read)
    assert len(rep.excluded) > 0 and all("not a document type" in why for _, why in rep.excluded)


def test_estimates_ignore_cache_hits_and_wait_for_real_work():
    est = ThroughputEstimator(total_units=100)
    for _ in range(50):
        est.done(0.0, was_cached=True)  # instant cache hits must not look like speed
    assert not est.stable and est.eta_seconds() == pytest.approx(100 / 6.0, rel=0.01)
    assert file_cost("a.png") > 10 * file_cost("a.txt")
    assert pre_estimate(["a.jpg"] * 10) > pre_estimate(["a.docx"] * 10)
    assert format_duration(170) == "about 3 minutes" and format_duration(8) == "a few seconds"


def test_state_never_reports_a_guess_as_a_time():
    st = TaskState(goal="g")
    st.set_progress("Reading documents", 122, 11696)
    assert "still measuring" in st.progress_text()
    st.set_progress("Reading documents", 300, 11696, eta=170)
    assert "about 3 minutes left" in st.progress_text()


@pytest.mark.parametrize("text", ["cancel", "Cancel it.", "I said cancel. Abort the task.", "stop the task", "please stop now"])
def test_cancel_phrasings(text):
    from tanvi.tasks.manager import _CANCEL_RE
    assert _CANCEL_RE.match(text)


def test_cancel_drops_queued_work_immediately(tmp_path):
    for i in range(60):
        (tmp_path / f"n{i}.txt").write_text("x")
    import threading
    cancel = threading.Event()
    seen = []

    def slow(path, **kw):
        seen.append(path)
        if len(seen) == 3:
            cancel.set()
        time.sleep(0.05)
        from tanvi.tasks.extract import extract_document
        return extract_document(path)

    t = time.monotonic()
    rep = DocumentScanner(workers=2, extractor=slow).scan([str(tmp_path)], cancel=cancel)
    assert time.monotonic() - t < 1.5 and len(seen) <= 6 and rep.cancelled and rep.accounted()


# ───────────────────────────── conversation ─────────────────────────────

def _brief_manager(planner, spoken, **kw):
    return TaskManager(llm_factory=lambda: planner, notify=spoken.append, scanner=DocumentScanner(),
                       analyst_factory=lambda: DocumentAnalyst(judge=cert_judge(), mode="local"),
                       **{"goal_checker_factory": approving_goal_checker, **kw})


def test_yes_and_how_long_approves_and_answers(messy):
    folder, _ = messy
    planner = ScriptedPlanner([
        [("define_task", CERT_BRIEF)], [("survey_folders", {"folders": [folder]})],
        [("scan_documents", {"from_set": "candidates_1", "kinds": ["document"]})],
        [("finish_task", {"summary": "Read the documents.", "blocked": True})]])
    spoken = []
    tm = _brief_manager(planner, spoken)
    tm.start_task("sort all my certificates into a folder named certificates in downloads")
    _wait(lambda: tm.state.status == "awaiting_user")
    reply = tm.route("Yes, and could you tell me how much time will it take you to read all of them?")
    assert reply.startswith("Okay, starting now.") and "should take" in reply
    _wait(lambda: not tm.active)
    assert any(s.set_id.startswith("scan") for s in tm.state.result_sets.values())


def test_tanvi_explains_its_own_plan(messy):
    folder, _ = messy
    import threading
    gate = threading.Event()
    planner = ScriptedPlanner([[("define_task", CERT_BRIEF)], [("survey_folders", {"folders": [folder]})]])
    real = planner.chat_stream

    def held(prompt, **kw):
        if len(planner.prompts) >= 2:
            gate.wait(5)
        return real(prompt, **kw)
    planner.chat_stream = held
    tm = _brief_manager(planner, [])
    tm.start_task("sort all my certificates into a folder named certificates in downloads")
    _wait(lambda: bool(tm.state.brief))
    answer = tm.route("So what exactly are you going to do?")
    assert "certificates" in answer and "pdf" in answer and "photo" in answer
    again = tm.start_task("sort my certificates into the certificates folder")
    assert "I'm still working on" not in again and "certificates" in again  # explains instead of a canned refusal
    gate.set()
    tm.engine.cancel()
    _wait(lambda: not tm.active)


# ───────────────────────────── goal-verification loop ─────────────────────────────

def test_goal_check_sends_the_planner_back_until_every_candidate_is_examined(messy, tmp_path):
    import shutil
    folder = str(tmp_path / "Downloads")
    shutil.copytree(messy[0], folder)
    truth = messy[1]["certificates"]
    dest = os.path.join(folder, "certificates")
    planner = ScriptedPlanner([
        [("define_task", CERT_BRIEF)],
        [("survey_folders", {"folders": [folder]})],
        [("scan_documents", {"from_set": "candidates_1", "kinds": ["document"]})],
        [("classify_documents", {"scan_set": "scan_2", **CERT_CRIT})],
        [("move_files", {"set_id": "classify_3", "destination": "certificates"})],
        # the planner tries to stop early, having skipped every image:
        [("finish_task", {"summary": "I moved 4 certificates into the certificates folder."})],
        # ...the goal check sends it back, so it does the images too:
        [("scan_documents", {"from_set": "candidates_1", "kinds": ["image"]})],
        [("classify_documents", {"scan_set": "scan_4", **CERT_CRIT})],
        [("move_files", {"set_id": "classify_5", "destination": "certificates"})],
        [("finish_task", {"summary": "I moved 7 certificates into the certificates folder: 4 documents and 3 photos."})],
    ])
    spoken = []
    tm = _brief_manager(planner, spoken)
    tm.start_task("sort all my certificates into one folder named certificates in downloads")
    for _ in range(4):  # read documents, move 4, read images (a separate, exact approval), move 3
        _wait(lambda: tm.state.status == "awaiting_user" or not tm.active, timeout=120)
        if not tm.active:
            break
        tm.route("yes")
        time.sleep(0.2)
    _wait(lambda: not tm.active, timeout=120)
    first_finish = planner.tool_results[5][0]["output"]
    assert first_finish.startswith("Not finished yet") and "never examined" in first_finish and "images" in first_finish
    assert tm.state.status == "done", tm.state.final_report
    moved = {os.path.join("Camera", f) if f.startswith("IMG_2025") else f for f in os.listdir(dest)}
    assert {os.path.basename(t) for t in truth} == set(os.listdir(dest))
    assert "certificate_template.pdf" not in os.listdir(dest)
    assert any(e["tool"] == "goal_check" and not e["ok"] for e in tm.state.log)
    assert any(e["tool"] == "goal_check" and e["ok"] for e in tm.state.log)


def test_checker_model_can_demand_more_and_rounds_are_bounded():
    calls = []

    def stubborn(prompt):
        calls.append(prompt)
        return json.dumps({"achieved": False, "unmet": ["the Spotify song is not playing"],
                           "next_steps": ["call spotify_play"], "needs_user": ""})
    planner = ScriptedPlanner([[("define_task", {**CERT_BRIEF, "objective": "Play Alphas on Spotify for the user"})]]
                              + [[("finish_task", {"summary": "It is playing."})]] * 6)
    tm = TaskManager(llm_factory=lambda: planner, notify=lambda _t: None, goal_checker_factory=lambda: GoalChecker(stubborn))
    tm.start_task("play Alphas on Spotify")
    _wait(lambda: not tm.active)
    assert len(calls) == 4  # 3 rounds back to work, then stop
    assert "Not finished yet" in planner.tool_results[1][0]["output"]
    assert "the Spotify song is not playing" in planner.tool_results[1][0]["output"]
    assert tm.state.status == "partial"
    assert tm.state.final_report.startswith("I couldn't confirm that this is done. Still missing: the Spotify song")
    assert "It is playing" not in tm.state.final_report


def test_checker_sees_evidence_not_just_the_claim():
    seen = {}

    def checker(prompt):
        seen["prompt"] = prompt
        return approving_checker(prompt)
    planner = ScriptedPlanner([[("define_task", CERT_BRIEF)], [("finish_task", {"summary": "Nothing needed doing."})]])
    tm = TaskManager(llm_factory=lambda: planner, notify=lambda _t: None, goal_checker_factory=lambda: GoalChecker(checker))
    tm.start_task("x")
    _wait(lambda: not tm.active)
    assert "EVIDENCE" in seen["prompt"] and "define_task" in seen["prompt"] and "success" in seen["prompt"]
    assert tm.state.status == "done"


def test_checker_outage_is_reported_as_unverified():
    def down(prompt):
        raise ConnectionError("offline")
    planner = ScriptedPlanner([[("define_task", CERT_BRIEF)], [("finish_task", {"summary": "Checked; nothing to move."})]])
    tm = TaskManager(llm_factory=lambda: planner, notify=lambda _t: None, goal_checker_factory=lambda: GoalChecker(down))
    tm.start_task("x")
    _wait(lambda: not tm.active)
    assert tm.state.status == "unverified"  # an outage is never reported as success
    # nothing was changed, so TANVI doesn't claim it "did the work"
    assert tm.state.final_report.startswith("I couldn't verify the result") and "didn't change anything" in tm.state.final_report
