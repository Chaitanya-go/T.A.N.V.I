"""
tests/test_task_memory.py — Phase 5: persistent local intelligence.

Incremental indexing (content fingerprints, new/changed files), remembered verdicts and user corrections
across tasks, invalidation of outdated knowledge, and privacy (local only, no document text in memory,
corrections only from the user's own words).
"""

import json
import os
import re
import sqlite3
import time

import pytest

from tanvi.tasks.analyst import ClassificationCache, DocumentAnalyst
from tanvi.tasks.benchmark import _write_pdf
from tanvi.tasks.doc_index import DocumentIndex
from tanvi.tasks.extract import EXTRACTOR_VERSION, extract_document
from tanvi.tasks.manager import TaskManager
from tanvi.tasks.memory import TaskMemory, concept_key, quote_is_from_user, run_maintenance
from tanvi.tasks.scanner import DocumentScanner
from tanvi.tasks.state import TaskState
from tanvi.tasks.tools import TaskToolbox
from tests.test_task_engine import ScriptedPlanner, _wait
from tests.test_task_intelligence import CERT_BRIEF, CERT_CRIT

REAL = "Certificate of Completion. This certifies that Aarav Mehta has successfully completed the Python course."
WORKSHOP = "This is to certify that Aarav Mehta attended the Data Workshop on 3 March 2026."
TEMPLATE = "Certificate of Completion template. This certifies that [Name] has completed [Course]."
INVOICE = "Invoice 4471. Total amount due 500 rupees by 30 March."
SECRET_PHRASE = "Data Workshop on 3 March"


def counting_judge():
    """The local model stand-in: certificates of COMPLETION only. Counts every document it is asked about."""
    def _call(prompt):
        out = []
        for doc_id, body in re.findall(r'<document id="([^"]+)"[^>]*>\n(.*?)\n</document>', prompt, re.DOTALL):
            _call.judged += 1
            low = body.lower()
            ok = "certif" in low and ("completed" in low or "completion" in low) and "[name]" not in low
            out.append({"id": doc_id, "verdict": "match" if ok else "no_match", "confidence": 0.95, "reason": "content"})
        return json.dumps({"results": out})
    _call.judged = 0
    _call.batch_size = 8
    _call.backend = "fake-local"
    return _call


class Stores:
    """One computer's local stores, shared by every task (as in the running app)."""

    def __init__(self, root, memory=True):
        self.root = str(root)
        os.makedirs(self.root, exist_ok=True)
        self.index = DocumentIndex(os.path.join(self.root, "doc_index.sqlite"))
        self.cache = ClassificationCache(os.path.join(self.root, "classifications.sqlite"))
        self.memory = TaskMemory(os.path.join(self.root, "memory.sqlite")) if memory else None
        self.judge = counting_judge()
        self.spoken = []
        self.extracted = []

        def _extract(path):
            self.extracted.append(os.path.basename(path))
            return extract_document(path)
        self.scanner = DocumentScanner(index=self.index, extractor=_extract)

    def task(self, goal="put my certificates in a certificates folder"):
        st = TaskState(goal=goal)
        analyst = DocumentAnalyst(judge=self.judge, mode="local", cache=self.cache)
        tb = TaskToolbox(st, scanner=self.scanner, analyst=analyst, memory=self.memory, speak=self.spoken.append,
                         require_brief=True)
        assert tb.execute("define_task", CERT_BRIEF).ok
        return st, tb


def run(tb, name, args):
    out = tb.execute(name, args)
    if out.approval is not None:
        out = tb.resume(out.approval)
    return out


def set_id(text, prefix):
    return re.search(rf"\b({prefix}_\d+)\b", text).group(1)


def scan_and_classify(tb, folder, crit=None):
    scan = run(tb, "scan_documents", {"folders": [folder]})
    assert scan.ok, scan.output
    out = run(tb, "classify_documents", {"scan_set": set_id(scan.output, "scan"), **(crit or CERT_CRIT)})
    assert out.ok, out.output
    return out


def verdicts(st, cid):
    return {os.path.basename(it["path"]): it for it in st.result_sets[cid].items}


@pytest.fixture
def downloads(tmp_path):
    folder = tmp_path / "Downloads"
    folder.mkdir()
    for name, text in (("python_cert.pdf", REAL), ("workshop.pdf", WORKSHOP), ("cert_template.pdf", TEMPLATE),
                       ("invoice.pdf", INVOICE)):
        _write_pdf(str(folder / name), text)
    return str(folder)


@pytest.fixture
def stores(tmp_path):
    return Stores(tmp_path / "data")


# ───────────────────────────── building blocks ─────────────────────────────

@pytest.mark.parametrize("label,key", [("Certificates", "certificate"), ("certificate ", "certificate"),
                                       ("Activities", "activity"), ("class", "class"),
                                       ("Coursera certificates", "coursera certificate"), ("", "")])
def test_concept_key_ignores_wording_but_keeps_qualifiers(label, key):
    assert concept_key(label) == key


def test_corrections_must_quote_the_user():
    said = ["Put my certificates in one folder", "no, the workshop one isn’t a certificate"]
    assert quote_is_from_user("the workshop one isn't a certificate", said)
    assert quote_is_from_user("WORKSHOP ONE", said)
    assert not quote_is_from_user("workshop", said)  # one word proves nothing
    assert not quote_is_from_user("the template is a certificate", said)  # never said
    assert not quote_is_from_user("", said)


def test_user_facts_outrank_approvals(tmp_path):
    m = TaskMemory(tmp_path / "m.sqlite")
    assert m.learn("fp1", "certificate", False, "user", note="it isn't one")
    assert not m.learn("fp1", "Certificates", True, "approved")  # an approval never overrides the user
    f = m.facts_for(["fp1"], "certificates")["fp1"]
    assert (f.source, f.belongs) == ("user", False)
    assert m.learn("fp1", "certificate", True, "user")  # the user can change their mind
    assert m.facts_for(["fp1"], "certificate")["fp1"].belongs is True
    assert not m.learn("", "certificate", True, "user") and not m.learn("fp2", "", True, "user")
    assert not m.learn("fp2", "certificate", True, "guess")


# ───────────────────────────── incremental indexing ─────────────────────────────

def test_moved_renamed_and_copied_files_are_not_read_again(tmp_path, downloads, stores):
    first = stores.scanner.scan([downloads])
    assert first.counts()["readable"] == 4 and len(stores.extracted) == 4
    assert all(r.fingerprint for r in first.records)
    sub = os.path.join(downloads, "sorted")
    os.makedirs(sub)
    os.rename(os.path.join(downloads, "python_cert.pdf"), os.path.join(sub, "python_cert.pdf"))
    os.rename(os.path.join(downloads, "workshop.pdf"), os.path.join(downloads, "workshop_renamed.pdf"))
    import shutil
    shutil.copy2(os.path.join(downloads, "invoice.pdf"), os.path.join(sub, "invoice_copy.pdf"))
    stores.extracted.clear()
    again = stores.scanner.scan([downloads])
    assert again.counts()["readable"] == 5
    assert stores.extracted == [] and again.from_cache == 5  # recognised by content
    _write_pdf(os.path.join(downloads, "workshop_renamed.pdf"), WORKSHOP + " Updated with a new date.")
    stores.extracted.clear()
    stores.scanner.scan([downloads])
    assert stores.extracted == ["workshop_renamed.pdf"]  # changed content is always read again


def test_index_from_before_fingerprints_is_migrated(tmp_path, downloads):
    db = tmp_path / "old.sqlite"
    path = os.path.join(downloads, "invoice.pdf")
    st = os.stat(path)
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE docs (path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, version INTEGER,"
                " status TEXT, reason TEXT, pages INTEGER, method TEXT, text TEXT, extracted_at REAL)")
    con.execute("INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?)",
                (path, st.st_size, st.st_mtime_ns, EXTRACTOR_VERSION, "ok", "", 1, "native", INVOICE, time.time()))
    con.commit()
    con.close()
    index = DocumentIndex(db)
    calls = []
    scanner = DocumentScanner(index=index, extractor=lambda p: calls.append(p) or extract_document(p))
    rep = scanner.scan([downloads], paths=[path])
    assert calls == [] and rep.records[0].text == INVOICE and rep.records[0].fingerprint  # old text kept
    assert index.lookup(path, st.st_size, st.st_mtime_ns)[1] == rep.records[0].fingerprint


def test_survey_reports_what_is_new_or_changed(downloads, stores):
    st, tb = stores.task()
    first = run(tb, "survey_folders", {"folders": [downloads]})
    assert "First time I've looked" in first.output
    scan_and_classify(tb, downloads)
    _write_pdf(os.path.join(downloads, "new_award.pdf"), REAL.replace("Python", "Rust"))
    _write_pdf(os.path.join(downloads, "invoice.pdf"), INVOICE + " Paid in full.")
    st2, tb2 = stores.task()
    second = run(tb2, "survey_folders", {"folders": [downloads]})
    assert "1 new and 1 changed candidate files; 3 unchanged, 3 of which I've already read" in second.output, second.output
    assert "new_award.pdf" in second.output and "invoice.pdf" in second.output
    cand = {os.path.basename(it["path"]): it["since_last_time"] for it in st2.result_sets[set_id(second.output, "candidates")].items}
    assert cand["new_award.pdf"] == "new" and cand["invoice.pdf"] == "changed" and cand["workshop.pdf"] == "unchanged"


# ───────────────────────────── remembered verdicts ─────────────────────────────

def test_a_moved_file_keeps_its_verdict(tmp_path, downloads, stores):
    st, tb = stores.task()
    scan_and_classify(tb, downloads)
    judged_first = stores.judge.judged
    assert judged_first >= 3
    other = tmp_path / "Documents"
    other.mkdir()
    for name in os.listdir(downloads):
        os.rename(os.path.join(downloads, name), str(other / name))
    st2, tb2 = stores.task()
    out = scan_and_classify(tb2, str(other))
    assert stores.judge.judged == judged_first, "verdicts follow the content, not the path"
    v = verdicts(st2, set_id(out.output, "classify"))
    assert v["python_cert.pdf"]["verdict"] == "match" and v["workshop.pdf"]["verdict"] == "no_match"


def test_user_correction_applies_now_and_in_later_tasks(downloads, stores):
    st, tb = stores.task()
    out = scan_and_classify(tb, downloads)
    cid = set_id(out.output, "classify")
    assert verdicts(st, cid)["workshop.pdf"]["verdict"] == "no_match"

    # The planner cannot invent a correction: the words must be the user's
    fake = tb.execute("remember_correction", {"files": ["workshop.pdf"], "label": "certificate", "belongs": True,
                                              "user_words": "the workshop file is a certificate"})
    assert not fake.ok and "what the user actually said" in fake.output
    assert stores.memory.concepts() == []

    st.user_said.append("oh and the workshop one is a certificate too")
    ok = tb.execute("remember_correction", {"files": ["workshop.pdf"], "label": "certificate", "belongs": True,
                                            "user_words": "the workshop one is a certificate too"})
    assert ok.ok and "Remembered for future tasks" in ok.output, ok.output
    assert stores.spoken == ["Noted: from now on, workshop.pdf counts as certificate."]
    item = verdicts(st, cid)["workshop.pdf"]
    assert (item["verdict"], item["needs_review"], item["stage"]) == ("match", False, "user")
    assert st.result_sets[cid].meta["counts"]["match"] == 2

    # It is moved with the other confirmed match (after the usual approval of the exact list)
    move = tb.execute("move_files", {"destination": "certificates", "set_id": cid})
    assert "workshop.pdf" in move.approval.question and "python_cert.pdf" in move.approval.question

    # Tomorrow, different wording and signals: remembered, not re-judged
    before = stores.judge.judged
    st2, tb2 = stores.task("find every certificate I have in Downloads")
    out2 = scan_and_classify(tb2, downloads, dict(label="Certificates", description="any certificate the user earned",
                                                  positive_signals=["certificate", "certify", "attended"]))
    item2 = verdicts(st2, set_id(out2.output, "classify"))["workshop.pdf"]
    assert (item2["verdict"], item2["stage"], item2["needs_review"]) == ("match", "memory", False)
    assert "remembered: you told me on" in item2["reason"]
    assert "decided from memory" in out2.output
    # New criteria: python_cert.pdf and the template are judged again (2); workshop.pdf would be a third
    assert stores.judge.judged - before == 2


def test_correction_lapses_when_the_file_changes(downloads, stores):
    st, tb = stores.task()
    scan_and_classify(tb, downloads)
    st.user_said.append("the template is not a certificate")
    assert tb.execute("remember_correction", {"files": ["cert_template.pdf"], "label": "certificate", "belongs": False,
                                              "user_words": "the template is not a certificate"}).ok
    _write_pdf(os.path.join(downloads, "cert_template.pdf"),
               "Certificate of Completion. This certifies that Priya Shah has successfully completed Statistics.")
    st2, tb2 = stores.task()
    out = scan_and_classify(tb2, downloads)
    item = verdicts(st2, set_id(out.output, "classify"))["cert_template.pdf"]
    assert item["stage"] == "local" and item["verdict"] != "no_match"  # judged again by content, no longer "not one"
    assert "changed since the user last told me" in out.output and "cert_template.pdf" in out.output


def test_corrections_only_for_documents_read_in_this_task(downloads, stores):
    st, tb = stores.task()
    st.user_said.append("the workshop one is a certificate")
    out = tb.execute("remember_correction", {"files": ["workshop.pdf"], "label": "certificate", "belongs": True,
                                             "user_words": "the workshop one is a certificate"})
    assert not out.ok and "documents read in this task" in out.output


def test_approved_filings_are_remembered_but_uncertain_ones_are_not(tmp_path, downloads, stores):
    st, tb = stores.task()
    out = scan_and_classify(tb, downloads)
    cid = set_id(out.output, "classify")
    for it in st.result_sets[cid].items:  # make one match uncertain: it must not be learned
        if os.path.basename(it["path"]) == "invoice.pdf":
            it.update({"verdict": "possible", "needs_review": True})
    moved = run(tb, "move_files", {"destination": "certificates", "set_id": cid})
    assert moved.ok and "Moved 1 of 1" in moved.output, moved.output
    learned = stores.memory.concepts()
    assert learned == [("certificate", 0, 1)]

    # A new task elsewhere with the same content and different wording: decided from memory
    other = tmp_path / "Desktop"
    other.mkdir()
    import shutil
    shutil.copy2(os.path.join(downloads, "certificates", "python_cert.pdf"), str(other / "copy_of_cert.pdf"))
    st2, tb2 = stores.task()
    brief = tb2.execute("define_task", CERT_BRIEF)
    assert "I remember decisions about: 'certificate' (1 you approved filing)" in brief.output
    out2 = scan_and_classify(tb2, str(other), dict(CERT_CRIT, description="certificates, any kind"))
    item = verdicts(st2, set_id(out2.output, "classify"))["copy_of_cert.pdf"]
    assert item["stage"] == "memory" and "you approved filing this as certificate" in item["reason"]


def test_forgetting(downloads, stores):
    st, tb = stores.task()
    scan_and_classify(tb, downloads)
    st.user_said.append("the workshop one is a certificate")
    tb.execute("remember_correction", {"files": ["workshop.pdf"], "label": "certificate", "belongs": True,
                                       "user_words": "the workshop one is a certificate"})
    st2, tb2 = stores.task("forget what you learned about certificates")
    assert not tb2.execute("forget_memory", {"label": "certificate", "user_words": "please wipe it"}).ok
    assert not tb2.execute("forget_memory", {"label": "", "user_words": "forget what you learned"}).ok  # not "all"
    out = tb2.execute("forget_memory", {"label": "certificate", "user_words": "forget what you learned about certificates"})
    assert out.ok and "Forgot 1" in out.output
    assert stores.memory.concepts() == []


def test_memory_off_still_applies_corrections_to_this_task(tmp_path, downloads):
    s = Stores(tmp_path / "data", memory=False)
    st, tb = s.task()
    assert "First time" not in run(tb, "survey_folders", {"folders": [downloads]}).output
    out = scan_and_classify(tb, downloads)
    st.user_said.append("the workshop one is a certificate")
    res = tb.execute("remember_correction", {"files": ["workshop.pdf"], "label": "certificate", "belongs": True,
                                             "user_words": "the workshop one is a certificate"})
    assert res.ok and "this task only" in res.output and s.spoken == []
    assert verdicts(st, set_id(out.output, "classify"))["workshop.pdf"]["verdict"] == "match"
    assert not tb.execute("forget_memory", {"user_words": "forget everything"}).ok


# ───────────────────────────── invalidation ─────────────────────────────

def test_outdated_knowledge_is_pruned(tmp_path, downloads):
    m = TaskMemory(tmp_path / "m.sqlite")
    year_ago = time.time() - 400 * 86400
    m.learn("fpA", "certificate", True, "approved", now=year_ago)
    m.learn("fpB", "certificate", False, "user", now=year_ago)
    m.observe([(os.path.join(downloads, "x.pdf"), 1, 1)], now=year_ago)
    index = DocumentIndex(tmp_path / "i.sqlite")
    from tanvi.tasks.extract import Extraction
    gone = os.path.join(downloads, "deleted.pdf")
    index.put(gone, 1, 1, Extraction("ok", "old text"), "fpGone")
    index.put(os.path.join(downloads, "invoice.pdf"), 1, 1, Extraction("ok", INVOICE), "fpInv")
    with index._lock:
        index._conn.execute("UPDATE docs SET extracted_at = ?", (year_ago,))
        index._conn.execute("INSERT INTO docs (path, version, text, extracted_at) VALUES ('stale', ?, 't', ?)",
                            (EXTRACTOR_VERSION - 1, time.time()))
        index._conn.commit()
    cache = ClassificationCache(tmp_path / "c.sqlite")
    out = run_maintenance(m, index, cache)
    assert out["approved_facts"] == 1 and out["files"] == 1
    assert out["missing_files_text"] == 1 and out["outdated_text"] == 1
    assert m.facts_for(["fpB"], "certificate")  # the user's own words are kept until they ask to forget
    assert not m.facts_for(["fpA"], "certificate")
    assert index.get_by_fingerprint("fpInv") is not None and index.get_by_fingerprint("fpGone") is None
    assert run_maintenance(m, index, cache) == {}  # at most once a day


# ───────────────────────────── privacy ─────────────────────────────

def test_memory_holds_no_document_text_and_stays_local(downloads, stores):
    st, tb = stores.task()
    scan_and_classify(tb, downloads)
    st.user_said.append("the workshop one is a certificate")
    tb.execute("remember_correction", {"files": ["workshop.pdf"], "label": "certificate", "belongs": True,
                                       "user_words": "the workshop one is a certificate"})
    run(tb, "survey_folders", {"folders": [downloads]})
    stores.memory.close()
    raw = open(stores.memory.db_path, "rb").read()
    assert SECRET_PHRASE.encode() not in raw and b"Aarav" not in raw
    assert os.path.dirname(str(stores.memory.db_path)) == stores.root


def test_default_store_lives_in_the_git_ignored_task_folder():
    from tanvi.tasks.storage import task_data_dir

    m = TaskMemory()
    assert os.path.dirname(str(m.db_path)) == str(task_data_dir())
    m.close()


# ───────────────────────────── end to end: a correction inside a "no" ─────────────────────────────

def test_correction_given_while_declining_is_learned(downloads, tmp_path):
    s = Stores(tmp_path / "data")
    planner = ScriptedPlanner([
        [("define_task", CERT_BRIEF)],
        [("scan_documents", {"folders": [downloads]})],
        [("move_files", {"destination": "certificates", "paths": [os.path.join(downloads, "cert_template.pdf")]})],
        [("remember_correction", {"files": ["cert_template.pdf"], "label": "certificate", "belongs": False,
                                  "user_words": "the template isn't a certificate"})],
        [("finish_task", {"summary": "Left the template where it is.", "blocked": False})],
    ])
    spoken = []
    m = TaskManager(llm_factory=lambda: planner, notify=spoken.append, scanner=s.scanner, memory=s.memory,
                    analyst_factory=lambda: DocumentAnalyst(judge=s.judge, mode="local", cache=s.cache))
    m.start_task("put my certificates in a certificates folder")
    _wait(lambda: m.engine.pending is not None and m.engine.pending.kind == "read")
    m.route("yes")
    _wait(lambda: m.engine.pending is not None and m.engine.pending.kind == "transfer")
    m.route("no, the template isn't a certificate")
    _wait(lambda: not m.active)
    outputs = [r["output"] for batch in planner.tool_results for r in batch]
    assert any('Their exact words: "no, the template isn\'t a certificate"' in o for o in outputs)
    assert any(o.startswith("Recorded: cert_template.pdf is NOT certificate") for o in outputs), outputs
    assert s.memory.concepts() == [("certificate", 1, 0)]
    assert not os.path.exists(os.path.join(downloads, "certificates", "cert_template.pdf"))


# ───────────────────────────── Phase 5 review fixes ─────────────────────────────

def test_cloud_consent_not_bypassed_by_keep_local_plus_eta(downloads, tmp_path):
    from tanvi.tasks.confirm import yes_with_time_question

    assert not yes_with_time_question("Yes, keep it local, and how long will it take?")

    s = Stores(tmp_path / "data")
    cloud_calls = []

    def cloud(prompt):
        cloud_calls.append(prompt)
        return json.dumps({"results": []})

    def unsure_local(prompt):
        out = []
        for doc_id in re.findall(r'<document id="([^"]+)"', prompt):
            out.append({"id": doc_id, "verdict": "possible", "confidence": 0.5, "reason": "uncertain"})
        return json.dumps({"results": out})
    unsure_local.batch_size = 8
    unsure_local.backend = "fake-local"

    planner = ScriptedPlanner([
        [("define_task", CERT_BRIEF)],
        [("scan_documents", {"folders": [downloads]})],
        [("classify_documents", {"scan_set": "scan_1", **CERT_CRIT})],
        [("finish_task", {"summary": "Kept documents local; uncertain ones need your review.", "blocked": True})],
    ])
    m = TaskManager(
        llm_factory=lambda: planner,
        notify=lambda _t: None,
        scanner=s.scanner,
        analyst_factory=lambda: DocumentAnalyst(judge=unsure_local, cloud_judge=cloud, mode="hybrid"),
    )
    m.start_task("find my certificates")
    _wait(lambda: m.engine.pending is not None and m.engine.pending.kind == "read")
    m.route("yes")
    _wait(lambda: m.engine.pending is not None and m.engine.pending.kind == "cloud")
    reply = m.route("Yes, keep it local, and how long will it take?")
    assert "keep everything on this computer" in reply.lower()
    _wait(lambda: not m.active)
    assert cloud_calls == [] and m.state.cloud_declined and not m.state.cloud_consent


def test_cross_drive_undo_integrity_and_missing_fingerprint_fail_safe(downloads, tmp_path, monkeypatch):
    import shutil
    from tanvi.tasks import fileops

    src = os.path.join(downloads, "python_cert.pdf")
    before = fileops.file_digest(src)
    rec = fileops.execute_plan(fileops.plan_transfer("move", [src], str(tmp_path / "dest")))
    moved = rec.items[0].dest
    assert os.path.isfile(moved) and not os.path.exists(src)

    real_rename = os.rename
    real_copy2 = shutil.copy2

    def xdrive_rename(a, b):
        if os.path.abspath(a) == os.path.abspath(moved):
            err = OSError("different drive")
            err.winerror = 17
            raise err
        return real_rename(a, b)

    def corrupt_copy(a, b, *args, **kwargs):
        real_copy2(a, b, *args, **kwargs)
        data = bytearray(open(b, "rb").read())
        data[len(data) // 2] ^= 0xFF
        open(b, "wb").write(bytes(data))
        return b

    monkeypatch.setattr(fileops.os, "rename", xdrive_rename)
    monkeypatch.setattr(fileops.shutil, "copy2", corrupt_copy)
    ok, msg = fileops.undo_operation(rec.op_id)
    assert not ok and "intact file was kept" in msg
    assert os.path.isfile(moved) and fileops.file_digest(moved) == before
    assert not os.path.exists(src)
    assert fileops.load_operation(rec.op_id).undone is False

    # Missing fingerprint must fail safely without moving or deleting the source
    monkeypatch.setattr(fileops, "file_digest", lambda _p: "")
    plan = fileops.plan_transfer("move", [moved], str(tmp_path / "dest2"))
    rec2 = fileops.execute_plan(plan)
    assert rec2.items[0].status == "failed" and "unavailable" in rec2.items[0].reason
    assert os.path.isfile(moved) and not os.path.exists(rec2.items[0].dest)


def test_sort_goal_cannot_forge_correction_or_wipe_all_and_dry_run_blocks_memory(downloads, stores):
    st, tb = stores.task("Sort all my certificates")
    scan_and_classify(tb, downloads)
    stores.memory.learn("fp-med", "medical bill", True, "user", note="doctor receipt")

    bad_corr = tb.execute("remember_correction", {
        "files": ["invoice.pdf"], "label": "certificate", "belongs": True, "user_words": "all my certificates",
    })
    assert not bad_corr.ok and stores.memory.facts_for(["fp-med"], "medical bill")

    bad_forget = tb.execute("forget_memory", {"label": "", "user_words": "all my certificates"})
    assert not bad_forget.ok and stores.memory.facts_for(["fp-med"], "medical bill")

    # Even explicit forget-all with global wording is rejected if the user only asked to sort certificates
    st.user_said.append("forget all my certificates")
    bad_global = tb.execute("forget_memory", {"label": "", "user_words": "forget all my certificates"})
    assert not bad_global.ok and stores.memory.facts_for(["fp-med"], "medical bill")

    # Dry-run blocks both remembering and forgetting even with genuine user words
    dry_st = TaskState(goal="forget everything and mark workshop as certificate")
    dry_st.user_said.append("the workshop one is a certificate")
    dry_tb = TaskToolbox(dry_st, scanner=stores.scanner, analyst=DocumentAnalyst(judge=stores.judge, mode="local"),
                         memory=stores.memory, is_dry_run=lambda: True, require_brief=True)
    assert dry_tb.execute("define_task", CERT_BRIEF).ok
    scan_and_classify(dry_tb, downloads)
    dry_rem = dry_tb.execute("remember_correction", {
        "files": ["workshop.pdf"], "label": "certificate", "belongs": True,
        "user_words": "the workshop one is a certificate",
    })
    assert "Dry-run" in dry_rem.output
    assert stores.memory.facts_for(["fp-med"], "medical bill")
    assert all(f.fingerprint != dry_tb._fps.get(os.path.join(downloads, "workshop.pdf"))
               for f in stores.memory.facts_for(dry_tb._fps.values(), "certificate").values())
    dry_fgt = dry_tb.execute("forget_memory", {"label": "", "user_words": "forget everything"})
    assert "Dry-run" in dry_fgt.output
    assert stores.memory.facts_for(["fp-med"], "medical bill")


def test_unrelated_or_private_memory_labels_never_leak_to_cloud_planner(stores):
    stores.memory.learn("fp-med", "hiv medical lab report", True, "user")
    stores.memory.learn("fp-tax", "tax return", True, "approved")
    stores.memory.learn("fp-cert", "certificate", True, "approved")

    st = TaskState(goal="sort my certificates")
    tb = TaskToolbox(st, scanner=stores.scanner, analyst=DocumentAnalyst(judge=stores.judge, mode="local"),
                     memory=stores.memory, planner_is_cloud=True, require_brief=True)
    out = tb.execute("define_task", CERT_BRIEF)
    assert "'certificate'" in out.output
    assert "medical" not in out.output.lower() and "hiv" not in out.output.lower() and "tax" not in out.output.lower()


def test_same_size_same_mtime_replacement_invalidates_scan_classify_and_transfer(downloads, stores):
    target = os.path.join(downloads, "python_cert.pdf")
    _write_pdf(target, REAL + " " * 80)
    raw = open(target, "rb").read()
    size = len(raw)
    stat_before = os.stat(target)

    st, tb = stores.task()
    scan_res = run(tb, "scan_documents", {"folders": [downloads]})
    scan_id = set_id(scan_res.output, "scan")
    cls_res = run(tb, "classify_documents", {"scan_set": scan_id, **CERT_CRIT})
    cls_id = set_id(cls_res.output, "classify")
    assert verdicts(st, cls_id)["python_cert.pdf"]["verdict"] == "match"

    # Replace python_cert.pdf on disk with an invoice PDF of IDENTICAL byte size and IDENTICAL timestamp
    _write_pdf(target, INVOICE)
    cur_bytes = open(target, "rb").read()
    assert len(cur_bytes) < size
    cur_bytes = cur_bytes + b"\n" + b"%" * (size - len(cur_bytes) - 1)
    with open(target, "wb") as fh:
        fh.write(cur_bytes)
    os.utime(target, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
    assert os.path.getsize(target) == size and os.stat(target).st_mtime_ns == stat_before.st_mtime_ns

    # Cached index, transfer planning and fresh scan must all reject the replaced file
    assert stores.index.lookup(target, size, stat_before.st_mtime_ns) is None
    move_out = tb.execute("move_files", {"destination": "certificates", "set_id": cls_id})
    if move_out.approval is not None:
        assert "python_cert.pdf" not in move_out.approval.question
    else:
        assert "changed" in move_out.output or "No files" in move_out.output
    direct_move = tb.execute("move_files", {"destination": "certificates", "paths": [target]})
    assert not direct_move.ok and direct_move.approval is None and "changed" in direct_move.output

    st2, tb2 = stores.task()
    cls2 = scan_and_classify(tb2, downloads)
    assert verdicts(st2, set_id(cls2.output, "classify"))["python_cert.pdf"]["verdict"] == "no_match"


def test_narrow_constraints_prevent_blind_memory_reuse_and_learning_binds_to_source_set(downloads, stores):
    # 1. User marks workshop.pdf as a broad "certificate" in Task 1
    st1, tb1 = stores.task()
    scan_and_classify(tb1, downloads)
    st1.user_said.append("the workshop one is a certificate")
    assert tb1.execute("remember_correction", {
        "files": ["workshop.pdf"], "label": "certificate", "belongs": True,
        "user_words": "the workshop one is a certificate",
    }).ok

    # 2. Task 2 asks for Python completion certificates only: workshop.pdf must NOT be accepted from memory
    st2 = TaskState(goal="move only my Python completion certificates into certificates")
    tb2 = TaskToolbox(st2, scanner=stores.scanner, analyst=DocumentAnalyst(judge=stores.judge, mode="local", cache=stores.cache),
                      memory=stores.memory, require_brief=True)
    assert tb2.execute("define_task", {
        **CERT_BRIEF,
        "objective": "Move only Python completion certificates into certificates",
        "target": "Python completion certificates",
        "constraints": ["Only completion certificates for Python courses", "Exclude attendance workshops"],
    }).ok
    scan2 = run(tb2, "scan_documents", {"folders": [downloads]})
    cls2 = run(tb2, "classify_documents", {
        "scan_set": set_id(scan2.output, "scan"),
        "label": "certificate",
        "description": "Python course completion certificates only",
        "positive_signals": ["python", "completed", "completion"],
        "negative_signals": ["workshop", "attended"],
    })
    v2 = verdicts(st2, set_id(cls2.output, "classify"))
    assert v2["workshop.pdf"]["verdict"] == "no_match" and v2["workshop.pdf"]["stage"] != "memory"
    assert v2["python_cert.pdf"]["verdict"] == "match"

    # 3. Approving transfer of one classification set must store ONLY that classification's label
    st3, tb3 = stores.task("file my documents")
    s3 = run(tb3, "scan_documents", {"folders": [downloads]})
    scan3 = set_id(s3.output, "scan")
    c_receipt = run(tb3, "classify_documents", {
        "scan_set": scan3, "label": "billing document", "description": "invoices and bills",
        "positive_signals": ["invoice", "amount due"], "negative_signals": ["certificate"],
    })
    receipt_cid = set_id(c_receipt.output, "classify")
    for it in st3.result_sets[receipt_cid].items:
        if os.path.basename(it["path"]) == "invoice.pdf":
            it.update({"verdict": "match", "needs_review": False})
        else:
            it.update({"verdict": "no_match", "needs_review": False})
    c_other = run(tb3, "classify_documents", {
        "scan_set": scan3, "label": "tax document", "description": "tax filings",
        "positive_signals": ["tax"], "negative_signals": [],
    })
    other_cid = set_id(c_other.output, "classify")
    for it in st3.result_sets[other_cid].items:
        if os.path.basename(it["path"]) == "invoice.pdf":
            it.update({"verdict": "match", "needs_review": False})

    moved = run(tb3, "move_files", {"destination": "bills", "set_id": receipt_cid})
    assert moved.ok and "Moved 1 of 1" in moved.output
    learned = {lbl for lbl, _u, _a in stores.memory.concepts()}
    assert "billing document" in learned and "tax document" not in learned


@pytest.mark.parametrize("bad_answer", [
    # Duplicate criterion leaves second check unverified
    {"checks": [
        {"check": CERT_BRIEF["success_checks"][0], "met": True, "evidence": "moved 2 files"},
        {"check": CERT_BRIEF["success_checks"][0], "met": True, "evidence": "moved 2 files"},
    ], "achieved": True, "unmet": [], "next_steps": [], "needs_user": ""},
    # Unrelated check instead of actual second criterion
    {"checks": [
        {"check": CERT_BRIEF["success_checks"][0], "met": True, "evidence": "moved 2 files"},
        {"check": "weather forecast checked", "met": True, "evidence": "sunny"},
    ], "achieved": True, "unmet": [], "next_steps": [], "needs_user": ""},
    # Requests user clarification while claiming achieved=True
    {"checks": [
        {"check": CERT_BRIEF["success_checks"][0], "met": True, "evidence": "moved 2 files"},
        {"check": CERT_BRIEF["success_checks"][1], "met": True, "evidence": "journal shows 2"},
    ], "achieved": True, "unmet": [], "next_steps": [], "needs_user": "Should I include the workshop PDF?"},
])
def test_goal_verification_rejects_duplicate_unrelated_or_clarification_answers(bad_answer):
    from tanvi.tasks.verify import GoalChecker

    st = TaskState(goal="put my certificates in certificates")
    st.brief = dict(CERT_BRIEF)
    v = GoalChecker(lambda _p: json.dumps(bad_answer)).verify(st, None, "Done.")
    assert not v.achieved
