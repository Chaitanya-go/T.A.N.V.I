"""
scripts/task_benchmark.py — Measures the task engine's document intelligence on a synthetic corpus.

Builds ~90 generated documents (nothing of yours is used), reads every one, then runs four unrelated
tasks with the same code: find resumes, find AI papers, find payment receipts (and total them),
find exam forms. Prints coverage, precision, recall, how many documents were sent to Gemini,
how many need review, and time per task.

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
from tanvi.tasks.benchmark import BENCHMARK_TASKS, build_corpus, score  # noqa: E402
from tanvi.tasks.scanner import DocumentScanner  # noqa: E402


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
    docs = [DocInput(str(i), r.name, r.text) for i, r in enumerate(ok)]
    names = {d.doc_id: d.name for d in docs}
    print(f"Mode: {args.mode}\n")
    print(f"{'task':<10} {'precision':>9} {'recall':>7} {'+possible':>10} {'to Gemini':>10} {'review':>7} {'time':>7}  errors")
    for task, spec in BENCHMARK_TASKS.items():
        analyst = DocumentAnalyst(judge=local, cloud_judge=cloud, mode=mode,
                                  embedder=LocalEmbedder() if args.embeddings else None)
        t = time.time()
        res = analyst.classify(spec["criteria"], docs)
        cands = analyst.escalation_candidates(res)
        if cands["eligible"] and analyst.cloud_available:
            analyst.escalate(spec["criteria"], docs, res, cands["eligible"])
        m = {names[k] for k, j in res.items() if j.verdict == "match" and not j.needs_review}
        p = {names[k] for k, j in res.items() if j.verdict == "possible" or (j.verdict == "match" and j.needs_review)}
        s = score(m, p, corpus.truth(task))
        review = sum(1 for j in res.values() if j.needs_review)
        errs = (["FP: " + ", ".join(s["false_positives"])] if s["false_positives"] else []) + \
               (["missed: " + ", ".join(s["missed"])] if s["missed"] else [])
        print(f"{task:<10} {s['precision']:>9.3f} {s['recall']:>7.3f} {s['recall_incl_possible']:>10.3f} "
              f"{analyst.stats.get('sent_to_cloud', 0):>10} {review:>7} {time.time() - t:>6.1f}s  {' | '.join(errs)}")
    pay = [d for d in docs if names[d.doc_id] in corpus.truth("payment")]
    analyst = DocumentAnalyst(judge=local, cloud_judge=cloud, mode=mode)
    t = time.time()
    fields = [{"name": "amount", "description": "the amount paid"}]
    ex = analyst.extract("total amount paid", fields, pay)
    cands = analyst.extraction_candidates(ex)
    if cands["eligible"] and analyst.cloud_available:
        analyst.escalate_extract("total amount paid", fields, pay, ex, cands["eligible"])
    total = aggregate([r.values.get("amount") for r in ex.values() if r.found], "sum")
    truth = round(sum(f.amount for f in corpus.files if f.category == "payment"), 2)
    print(f"\nExtraction: total paid = {total['result']} (truth {truth}) from {total['numbers_used']} receipts, "
          f"{analyst.stats.get('sent_to_cloud', 0)} sent to Gemini, in {time.time() - t:.1f}s -> "
          f"{'EXACT' if total['result'] == truth else 'NOT EXACT'}")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
