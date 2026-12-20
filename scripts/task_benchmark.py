"""
scripts/task_benchmark.py — Measures the task engine's document intelligence on a synthetic corpus.

Builds ~90 generated documents (nothing of yours is used), reads every one, then runs four unrelated
tasks with the same code: find resumes, find AI papers, find payment receipts, find exam forms.
For each it reports, separately:
  precision        of automatically confirmed matches (N/A when nothing was confirmed)
  confirmed recall share of true matches confirmed automatically
  candidate recall share of true matches surfaced at all (confirmed or flagged for review)
  review / automation rate, documents sent to Gemini, time
Then the full pipeline for totals: receipts DISCOVERED by classification -> extraction -> compute.

    python scripts/task_benchmark.py --mode local    # Local Only (Ollama), nothing leaves the computer
    python scripts/task_benchmark.py --mode hybrid   # local first, uncertain ones to Gemini (default)
    python scripts/task_benchmark.py --mode gemini   # Gemini judges every candidate
    python scripts/task_benchmark.py --mode signals  # no models at all
Consent is assumed here because only the synthetic documents are involved.
"""

import argparse
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from tanvi.tasks.analyst import DocInput, DocumentAnalyst, LocalEmbedder, aggregate, gemini_judge, ollama_judge  # noqa: E402
from tanvi.tasks.benchmark import BENCHMARK_TASKS, build_corpus, fmt, score  # noqa: E402
from tanvi.tasks.scanner import DocumentScanner  # noqa: E402


def _classify(analyst, criteria, docs):
    res = analyst.classify(criteria, docs)
    cands = analyst.escalation_candidates(res)
    if cands["eligible"] and analyst.cloud_available:
        analyst.escalate(criteria, docs, res, cands["eligible"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["signals", "local", "hybrid", "gemini"], default="hybrid")
    ap.add_argument("--local-model", default="qwen2.5:3b")
    ap.add_argument("--gemini-model", default="")
    ap.add_argument("--embeddings", action="store_true", help="Also use local FastEmbed similarity")
    args = ap.parse_args()

    local = ollama_judge(model=args.local_model) if args.mode in ("local", "hybrid") else None
    cloud = None
    if args.mode in ("hybrid", "gemini"):
        from tanvi.utils.config import load_config

        cfg = load_config()
        if not cfg.llm.api_key:
            sys.exit("No Gemini API key configured.")
        cloud = gemini_judge(cfg.llm.api_key, args.gemini_model or cfg.tasks.cloud_judge_model or cfg.llm.model)
    mode = "local" if args.mode == "signals" else args.mode

    def analyst():
        return DocumentAnalyst(judge=local, cloud_judge=cloud, mode=mode,
                               embedder=LocalEmbedder() if args.embeddings else None)

    work = tempfile.mkdtemp(prefix="tanvi_bench_")
    folder = os.path.join(work, "docs")
    corpus = build_corpus(folder)
    t0 = time.time()
    report = DocumentScanner().scan([folder])
    c = report.counts()
    print(f"\nCoverage: {c['eligible']} eligible -> {c['readable']} read, {c['empty']} empty, "
          f"{c['unreadable']} unreadable, {c['skipped']} skipped | every file accounted for: {report.accounted()} "
          f"| complete: {report.complete()} | {time.time() - t0:.1f}s")
    ok = [r for r in report.records if r.status == "ok"]
    docs = [DocInput(str(i), r.name, r.text, complete="+partial" not in r.method) for i, r in enumerate(ok)]
    names = {d.doc_id: d.name for d in docs}
    print(f"Mode: {args.mode}\n")
    print(f"{'task':<10} {'precision':>9} {'conf.rec':>8} {'cand.rec':>8} {'review':>7} {'auto':>6} {'Gemini':>7} {'time':>7}  errors")
    discovered = {}
    for task, spec in BENCHMARK_TASKS.items():
        a = analyst()
        t = time.time()
        res = _classify(a, spec["criteria"], docs)
        confirmed = {names[k] for k, j in res.items() if j.verdict == "match" and not j.needs_review}
        review = {names[k] for k, j in res.items() if j.needs_review}
        discovered[task] = confirmed
        s = score(confirmed, review, corpus.truth(task), total_docs=len(docs))
        errs = (["FP: " + ", ".join(s["false_positives"])] if s["false_positives"] else []) + \
               (["missed: " + ", ".join(s["missed"])] if s["missed"] else [])
        print(f"{task:<10} {fmt(s['precision']):>9} {fmt(s['confirmed_recall']):>8} {fmt(s['candidate_recall']):>8} "
              f"{fmt(s['review_rate']):>7} {fmt(s['automation_rate']):>6} {a.stats.get('sent_to_cloud', 0):>7} "
              f"{time.time() - t:>6.1f}s  {' | '.join(errs)}")

    # Full pipeline: receipts found by the classifier (not the answer key) -> extraction -> verified total
    a = analyst()
    t = time.time()
    pay = [d for d in docs if names[d.doc_id] in discovered["payment"]]
    fields = [{"name": "amount", "description": "the amount paid"}]
    ex = a.extract("total amount paid", fields, pay)
    cands = a.extraction_candidates(ex)
    if cands["eligible"] and a.cloud_available:
        a.escalate_extract("total amount paid", fields, pay, ex, cands["eligible"])
    verified = [r.values.get("amount") for r in ex.values() if r.found and not r.needs_review]
    unsure = sum(1 for r in ex.values() if r.needs_review)
    total = aggregate(verified, "sum")
    truth = round(sum(f.amount for f in corpus.files if f.category == "payment"), 2)
    result = total["result"]
    verdict = "N/A (nothing verified)" if result is None else ("EXACT" if result == truth else "NOT EXACT")
    print(f"\nPipeline total: {result} (truth {truth}) from {total['numbers_used']} verified receipts of "
          f"{len(pay)} discovered; {unsure} need review; {a.stats.get('sent_to_cloud', 0)} sent to Gemini; "
          f"{time.time() - t:.1f}s -> {verdict}")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
