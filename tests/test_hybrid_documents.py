"""
tests/test_hybrid_documents.py — Hybrid document intelligence: Local Only / Hybrid / Gemini modes,
consent before anything leaves the computer, minimal redacted excerpts, sensitive documents kept local,
offline operation, the decision cache, and "needs review" instead of guessing. Offline: fake judges.
"""

import json
import os
import re

import pytest

from tanvi.tasks.analyst import ClassificationCache, Criteria, DocInput, DocumentAnalyst, normalize_mode
from tanvi.tasks.manager import TaskManager
from tanvi.tasks.privacy import minimal_excerpt, redact, sensitivity_reasons
from tanvi.tasks.scanner import DocumentScanner
from tanvi.tasks.state import TaskState
from tanvi.tasks.tools import TaskToolbox
from tests.test_task_engine import ScriptedPlanner, _wait


# ───────────────────────────── helpers ─────────────────────────────

class FakeJudge:
    """Answers in the real JSON format with rule(text) -> (verdict, confidence); records every prompt."""

    def __init__(self, rule, backend="fake", fail=False):
        self.rule, self.prompts, self.fail = rule, [], fail
        self.backend, self.batch_size, self.excerpt_chars = backend, 5, 1200

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("offline")
        out = []
        for doc_id, body in re.findall(r'<document id="([^"]+)"[^>]*>\n(.*?)\n</document>', prompt, re.DOTALL):
            if "Fields:" in prompt:
                m = re.search(r"Amount Paid: Rs\. ([\d,.]+)", body)
                out.append({"id": doc_id, "found": bool(m), "values": {"amount": m.group(1) if m else None}})
            else:
                verdict, conf = self.rule(body)
                out.append({"id": doc_id, "verdict": verdict, "confidence": conf, "reason": "fake"})
        return json.dumps({"results": out})

    @property
    def calls(self):
        return len(self.prompts)


CV = Criteria("resume", "a personal CV", ["education", "experience", "skills", "projects"], ["dear hiring manager"])
RESUME = ("Priya Sharma\npriya.sharma@gmail.com | +91 9876543210\nEDUCATION B.Tech\nEXPERIENCE Intern at TCS\n"
          "SKILLS Python\nPROJECTS chatbot")
UNSURE = "A short note that mentions education and skills in passing."
COVER = "Dear Hiring Manager, I am applying. My resume is attached. I have experience in Python."
OTHER = "Grocery list: rice, milk, eggs."
BANK = "State Bank of India statement. Account number: 123456789012. IFSC: SBIN0001234. Education loan EMI, skills fee."


def _docs():
    return [DocInput("1", "a.pdf", RESUME, "k1"), DocInput("2", "b.pdf", UNSURE, "k2"),
            DocInput("3", "c.pdf", COVER, "k3"), DocInput("4", "d.pdf", OTHER, "k4"), DocInput("5", "e.pdf", BANK, "k5")]


def local_rule(text):
    t = text.lower()
    if "experience intern" in t:
        return "match", 0.92
    if "dear hiring manager" in t:
        return "no_match", 0.9
    return "possible", 0.5  # the local model is unsure


def cloud_rule(text):
    return ("no_match", 0.95) if "short note" in text.lower() else ("match", 0.9)


# ───────────────────────────── privacy ─────────────────────────────

def test_redaction_removes_contact_and_identity_numbers_but_keeps_amounts_and_dates():
    text = ("Mail priya.sharma@gmail.com or call +91 98765 43210. PAN ABCDE1234F, Aadhaar 1234 5678 9012, "
            "card 4111 1111 1111 1111, A/c 001234567890, UPI priya@okaxis, https://x.io/?t=1. "
            "Amount Paid: Rs. 48,000.00 on 15 January 2027")
    out, counts = redact(text)
    for secret in ("priya.sharma@gmail.com", "98765 43210", "ABCDE1234F", "1234 5678 9012", "4111", "001234567890", "priya@okaxis", "x.io"):
        assert secret not in out, secret
    assert "Rs. 48,000.00" in out and "15 January 2027" in out
    assert sum(counts.values()) >= 7


def test_sensitivity_needs_keyword_and_value_so_receipts_are_not_flagged():
    assert sensitivity_reasons("Unique Identification Authority of India. Aadhaar 1234 5678 9012")
    assert sensitivity_reasons(BANK) == ["bank or card details"]
    assert sensitivity_reasons("Patient name: X. Diagnosis: viral fever. Prescription: rest.")
    assert sensitivity_reasons("password: hunter2")
    assert sensitivity_reasons("PAYMENT RECEIPT Payment Successful Amount Paid: Rs. 500 UTR: 123456789012") == []
    assert sensitivity_reasons(RESUME) == []


def test_minimal_excerpt_sends_opening_plus_evidence_lines_only():
    text = "Title line\n" + "filler " * 400 + "\nEducation: B.Tech\n" + "more filler " * 400 + "\nSkills: Python\n"
    ex = minimal_excerpt(text, ["education", "skills"], limit=900)
    assert len(ex) <= 900 and ex.startswith("Title line") and "Education: B.Tech" in ex and "Skills: Python" in ex


def test_mode_names_and_aliases():
    assert normalize_mode("Local Only") == "local" and normalize_mode("cloud") == "gemini"
    assert normalize_mode("") == "hybrid" and normalize_mode("nonsense") == "hybrid"


# ───────────────────────────── analyst modes ─────────────────────────────

def test_local_only_mode_never_calls_gemini_and_marks_uncertain_for_review():
    local, cloud = FakeJudge(local_rule), FakeJudge(cloud_rule)
    a = DocumentAnalyst(judge=local, cloud_judge=cloud, mode="local")
    res = a.classify(CV, _docs())
    assert not a.cloud_available
    assert res["1"].verdict == "match" and not res["1"].needs_review
    assert res["2"].verdict == "possible" and res["2"].needs_review
    assert res["4"].stage == "screen"  # nothing resume-like: settled without any model
    a.escalate(CV, _docs(), res, ["2"])
    assert cloud.calls == 0 and "Gemini unavailable" in res["2"].reason


def test_hybrid_escalates_only_uncertain_non_sensitive_documents_with_redacted_minimal_excerpts():
    local, cloud = FakeJudge(local_rule), FakeJudge(cloud_rule)
    a = DocumentAnalyst(judge=local, cloud_judge=cloud, mode="hybrid")
    docs = _docs()
    res = a.classify(CV, docs)
    cands = a.escalation_candidates(res)
    assert cands["eligible"] == ["2"]  # confident local decisions are not re-checked
    assert cands["kept_local"] == ["5"]  # uncertain but sensitive (bank details): stays here
    assert cloud.calls == 0  # nothing is sent by classify() itself: consent comes first
    a.escalate(CV, docs, res, cands["eligible"])
    assert res["2"].stage == "cloud" and res["2"].verdict == "no_match" and not res["2"].needs_review
    sent = "\n".join(cloud.prompts)
    assert "short note" in sent.lower()
    for leaked in ("a.pdf", "b.pdf", "e.pdf", "priya.sharma@gmail.com", "123456789012", "Grocery", "State Bank"):
        assert leaked not in sent, leaked
    assert a.stats["sent_to_cloud"] == 1


def test_sensitive_documents_can_be_allowed_explicitly():
    a = DocumentAnalyst(judge=FakeJudge(local_rule), cloud_judge=FakeJudge(cloud_rule), mode="hybrid", allow_sensitive_cloud=True)
    res = a.classify(CV, _docs())
    assert "5" in a.escalation_candidates(res)["eligible"]


def test_gemini_mode_screens_locally_then_waits_for_consent():
    cloud = FakeJudge(cloud_rule)
    a = DocumentAnalyst(cloud_judge=cloud, mode="gemini")
    docs = _docs()
    res = a.classify(CV, docs)
    assert cloud.calls == 0
    assert res["4"].stage == "screen"
    pending = [k for k, j in res.items() if j.stage == "pending_cloud"]
    assert set(pending) == {"1", "2", "3", "5"} and all(res[k].needs_review for k in pending)
    a.escalate(CV, docs, res, a.escalation_candidates(res)["eligible"])
    assert res["1"].verdict == "match" and res["1"].stage == "cloud"
    assert res["5"].stage == "pending_cloud" and res["5"].needs_review  # sensitive: never sent


def test_offline_gemini_keeps_local_results_and_flags_review():
    cloud = FakeJudge(cloud_rule, fail=True)
    a = DocumentAnalyst(judge=FakeJudge(local_rule), cloud_judge=cloud, mode="hybrid")
    docs = [DocInput(str(i), f"{i}.pdf", UNSURE + f" #{i}") for i in range(12)]
    res = a.classify(CV, docs)
    a.escalate(CV, docs, res, a.escalation_candidates(res)["eligible"])
    assert cloud.calls == 2  # circuit breaker: stops after two failures instead of retrying every batch
    assert all(j.needs_review and "Gemini unavailable" in j.reason for j in res.values())
    assert not a.cloud_available


def test_offline_local_model_falls_back_to_signals_and_stops_calling():
    local = FakeJudge(local_rule, fail=True)
    a = DocumentAnalyst(judge=local, mode="local")
    local.batch_size = 1
    res = a.classify(CV, [DocInput(str(i), "x", RESUME) for i in range(6)])
    assert local.calls == 2
    assert all(j.stage == "fallback" and j.needs_review for j in res.values())


def test_decision_cache_skips_repeat_work_and_respects_changed_files(tmp_path):
    cache = ClassificationCache(tmp_path / "c.sqlite")
    local = FakeJudge(local_rule)
    docs = [DocInput("1", "a.pdf", RESUME, "doc-a|v1"), DocInput("2", "b.pdf", UNSURE, "doc-b|v1")]
    DocumentAnalyst(judge=local, mode="local", cache=cache).classify(CV, docs)
    first = local.calls
    a2 = DocumentAnalyst(judge=local, mode="local", cache=cache)
    res = a2.classify(CV, docs)
    assert res["1"].stage == "cache:local" and a2.stats["cache"] == 1
    assert res["2"].stage == "local"  # uncertain results are never cached, so they can be re-checked
    assert local.calls == first + 1
    changed = [DocInput("1", "a.pdf", RESUME, "doc-a|v2")]
    assert DocumentAnalyst(judge=local, mode="local", cache=cache).classify(CV, changed)["1"].stage == "local"
    other = Criteria("payment receipt", "proof of payment", ["amount paid"])
    assert DocumentAnalyst(judge=local, mode="local", cache=cache).classify(other, docs[:1])["1"].stage != "cache:local"


def test_unseen_category_in_hybrid_mode():
    crit = Criteria("cricket document", "anything about the sport of cricket", ["batsman", "wickets", "innings"])
    docs = [DocInput("1", "x", "The batsman scored a century and the bowler took wickets."), DocInput("2", "y", "Tax rules.")]
    a = DocumentAnalyst(judge=FakeJudge(lambda t: ("match", 0.9) if "batsman" in t else ("no_match", 0.9)), mode="hybrid")
    res = a.classify(crit, docs)
    assert res["1"].verdict == "match" and res["2"].verdict == "no_match"


# ───────────────────────────── consent inside a running task ─────────────────────────────

@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "Docs"
    d.mkdir()
    (d / "cv.txt").write_text(RESUME)
    (d / "note.txt").write_text(UNSURE)
    (d / "bank.txt").write_text(BANK)
    (d / "list.txt").write_text(OTHER)
    for i, amt in enumerate((100.5, 250.0)):
        (d / f"r{i}.txt").write_text(f"PAYMENT RECEIPT Payment Successful Amount Paid: Rs. {amt:,.2f} UTR: 12345678901{i}")
    return str(d)


def _approving_goal_checker():
    from tests.test_task_engine import approving_goal_checker

    return approving_goal_checker()


def _run(folder, steps, local, cloud, mode="hybrid"):
    planner = ScriptedPlanner(steps)
    spoken = []
    tm = TaskManager(llm_factory=lambda: planner, notify=spoken.append, scanner=DocumentScanner(),
                     analyst_factory=lambda: DocumentAnalyst(judge=local, cloud_judge=cloud, mode=mode), require_brief=False,
                     goal_checker_factory=_approving_goal_checker)
    return tm, planner, spoken


CRIT_ARGS = {"label": "resume", "description": "a personal CV", "positive_signals": CV.positive_signals,
             "negative_signals": CV.negative_signals}


def test_consent_is_asked_once_then_reused_for_the_task(folder):
    local, cloud = FakeJudge(local_rule), FakeJudge(cloud_rule)
    tm, planner, spoken = _run(folder, [
        [("scan_documents", {"folders": [folder]})],
        [("classify_documents", {"scan_set": "scan_1", **CRIT_ARGS})],
        [("classify_documents", {"scan_set": "scan_1", "label": "CV", "description": "a curriculum vitae",
                                 "positive_signals": ["education", "skills"]})],
        [("finish_task", {"summary": "done"})],
    ], local, cloud)
    tm.start_task("find my resumes")
    _wait(lambda: tm.state.status == "awaiting_user")
    tm.route("yes")  # read the folder
    _wait(lambda: tm.state.status == "awaiting_user" and "Gemini" in tm.state.pending_question)
    q = tm.state.pending_question
    assert q.startswith("I'm not sure about 1 of the") and "remove emails, phone numbers" in q and "1 other looks sensitive" in q
    assert cloud.calls == 0
    assert tm.route("yes, send them") == ""
    _wait(lambda: not tm.active)
    assert tm.state.cloud_consent and cloud.calls >= 1
    assert sum(1 for s in spoken if "Gemini" in s) == 1  # the second classification reused the consent
    out = planner.tool_results[1][0]["output"]
    assert "checked by Gemini with redacted excerpts" in out
    assert "bank" not in "\n".join(cloud.prompts).lower()


def test_declining_keeps_everything_local_and_flags_review(folder):
    local, cloud = FakeJudge(local_rule), FakeJudge(cloud_rule)
    tm, planner, spoken = _run(folder, [
        [("scan_documents", {"folders": [folder]})],
        [("classify_documents", {"scan_set": "scan_1", **CRIT_ARGS})],
        [("classify_documents", {"scan_set": "scan_1", "label": "CV", "description": "x", "positive_signals": ["skills"]})],
        [("finish_task", {"summary": "done"})],
    ], local, cloud)
    tm.start_task("find my resumes")
    _wait(lambda: tm.state.status == "awaiting_user")
    tm.route("yes")
    _wait(lambda: tm.state.status == "awaiting_user" and "Gemini" in tm.state.pending_question)
    assert tm.route("no, keep it local") == "Okay, I'll keep everything on this computer."
    _wait(lambda: not tm.active)
    assert cloud.calls == 0 and tm.state.cloud_declined
    out = planner.tool_results[1][0]["output"]
    assert "keep documents on this computer" in out and "[needs review]" in out
    assert sum(1 for s in spoken if "Gemini" in s) == 1  # never asked again


def test_local_only_task_never_asks_about_gemini(folder):
    local, cloud = FakeJudge(local_rule), FakeJudge(cloud_rule)
    tm, planner, spoken = _run(folder, [
        [("scan_documents", {"folders": [folder]})],
        [("classify_documents", {"scan_set": "scan_1", **CRIT_ARGS})],
        [("finish_task", {"summary": "done"})],
    ], local, cloud, mode="local")
    tm.start_task("find my resumes")
    _wait(lambda: tm.state.status == "awaiting_user")
    tm.route("yes")
    _wait(lambda: not tm.active)
    assert cloud.calls == 0 and not any("Gemini" in s for s in spoken)


def test_planner_never_sees_sensitive_content(folder):
    state = TaskState(goal="g")
    state.grant_folder(folder)
    tb = TaskToolbox(state, scanner=DocumentScanner(), analyst=DocumentAnalyst(judge=FakeJudge(local_rule), mode="local"))
    tb.execute("scan_documents", {"folders": [folder]})
    out = tb.execute("classify_documents", {"scan_set": "scan_1", **CRIT_ARGS}).output
    bank_line = next(l for l in out.splitlines() if "bank.txt" in l)
    assert "details kept on this computer" in bank_line and "SBIN" not in out and "123456789012" not in out
    refused = tb.execute("read_document", {"path": os.path.join(folder, "bank.txt")})
    assert not refused.ok and "stays on this computer" in refused.output and "SBIN" not in refused.output
    assert "priya.sharma@gmail.com" not in tb.execute("read_document", {"path": os.path.join(folder, "note.txt")}).output


def test_extraction_hides_sensitive_values_but_compute_still_totals(folder, tmp_path):
    (tmp_path / "Docs" / "salary.txt").write_text("Salary slip. Gross salary. Net pay. Amount Paid: Rs. 1,000.00")
    state = TaskState(goal="g")
    state.grant_folder(folder)
    # A local planner (llm.provider: ollama) may see ordinary values, but never sensitive documents' values
    tb = TaskToolbox(state, scanner=DocumentScanner(), analyst=DocumentAnalyst(judge=FakeJudge(local_rule), mode="local"),
                     planner_is_cloud=False)
    tb.execute("scan_documents", {"folders": [folder]})
    out = tb.execute("extract_information", {"from_set": "scan_1", "instruction": "amounts paid", "fields": ["amount: amount paid"]}).output
    assert "values kept on this computer" in out and "1,000.00" not in out
    assert "amount=100.50" in out
    total = tb.execute("compute", {"set_id": "extract_2", "field": "amount", "operation": "sum"}).output
    assert "1350.5" in total
