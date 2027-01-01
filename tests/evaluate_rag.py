import json
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from retriever import DocumentRetriever

load_dotenv(PROJECT_ROOT / ".env")

DATASET_PATH = PROJECT_ROOT / "tests" / "eval_dataset.json"
RESULTS_PATH = PROJECT_ROOT / "tests" / "eval_results.json"
PAPERS_DIR = PROJECT_ROOT / "papers"
TOP_K = 6

REFUSAL_PHRASES = (
    "could not find",
    "couldn't find",
    "not contain",
    "do not contain",
    "not enough information",
    "not mentioned",
    "no information",
)


def evaluate():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    pdf_paths = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {PAPERS_DIR}")

    print(f"Indexing {len(pdf_paths)} PDFs from {PAPERS_DIR.name}/...")
    t0 = time.perf_counter()
    retriever = DocumentRetriever(pdf_paths)
    index_time = time.perf_counter() - t0
    print(f"Indexed {len(retriever.chunks)} chunks in {index_time:.2f}s.\n")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        max_tokens=2048,
    )
    records = []
    answerable_hits = 0
    mrr_sum = 0.0
    kw_recall_sum = 0.0
    answerable_count = 0
    refusal_correct = 0
    refusal_count = 0

    for item in dataset:
        question = item["question"]

        # 1. Retrieval timing & scoring
        t_ret = time.perf_counter()
        results = retriever.retrieve(question, top_k=TOP_K)
        ret_ms = (time.perf_counter() - t_ret) * 1000

        # 2. LLM generation timing
        context = "\n\n".join(
            f"[Source: {r['source']}, Page: {r['page']}]\n{r['text']}"
            for r in results
        )
        prompt = f"""You are AskMyDoc, an assistant that answers questions about uploaded PDFs.
Use the retrieved passages as your primary and only evidence for claims about the uploaded documents.
- If the passages support the answer, answer clearly and cite the source filename and page.
- If the passages do not contain the answer, say that you could not find enough information in the uploaded documents.

Retrieved passages:
{context}

Question: {question}

Answer:"""

        t_llm = time.perf_counter()
        answer = llm.invoke(prompt).content.strip()
        llm_ms = (time.perf_counter() - t_llm) * 1000

        if item["should_refuse"]:
            refusal_count += 1
            refused = any(p in answer.lower() for p in REFUSAL_PHRASES)
            if refused:
                refusal_correct += 1
            records.append({
                "id": item["id"],
                "hit": None,
                "rr": None,
                "keyword_recall": None,
                "refused_correctly": refused,
                "retrieval_ms": round(ret_ms, 1),
                "llm_ms": round(llm_ms, 1),
                "answer_preview": answer[:180],
            })
            print(f"[{item['id']}] Refusal={'PASS' if refused else 'FAIL'} | ret={ret_ms:.0f}ms | llm={llm_ms:.0f}ms")
            continue

        answerable_count += 1
        expected_src = item["expected_source"]
        expected_pages = set(item["expected_pages"])

        first_rank = None
        for rank, r in enumerate(results, start=1):
            if r["source"] == expected_src and (not expected_pages or r["page"] in expected_pages):
                first_rank = rank
                break

        hit = first_rank is not None
        rr = (1.0 / first_rank) if first_rank else 0.0
        if hit:
            answerable_hits += 1
        mrr_sum += rr

        combined_answer = answer.lower()
        kws = item["expected_keywords"]
        kw_hits = sum(1 for kw in kws if kw.lower() in combined_answer)
        kw_recall = kw_hits / len(kws) if kws else 1.0
        kw_recall_sum += kw_recall

        records.append({
            "id": item["id"],
            "hit": hit,
            "first_rank": first_rank,
            "rr": round(rr, 4),
            "keyword_recall": round(kw_recall, 4),
            "retrieval_ms": round(ret_ms, 1),
            "llm_ms": round(llm_ms, 1),
            "top_sources": [f"{r['source']}:p{r['page']}" for r in results[:3]],
        })
        print(
            f"[{item['id']}] Hit@{TOP_K}={'PASS' if hit else 'FAIL'} (rank={first_rank}) "
            f"| KW={kw_recall:.0%} | ret={ret_ms:.0f}ms | llm={llm_ms:.0f}ms"
        )

    summary = {
        "index_time_s": round(index_time, 2),
        "num_chunks": len(retriever.chunks),
        "top_k": TOP_K,
        f"hit_rate_at_{TOP_K}": round(answerable_hits / answerable_count, 4),
        f"mrr_at_{TOP_K}": round(mrr_sum / answerable_count, 4),
        "avg_keyword_recall": round(kw_recall_sum / answerable_count, 4),
        "refusal_accuracy": round(refusal_correct / refusal_count, 4) if refusal_count else None,
        "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in records) / len(records), 1),
        "avg_llm_ms": round(sum(r["llm_ms"] for r in records) / len(records), 1),
        "details": records,
    }

    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n--- Summary ---")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
    print(f"\nSaved full results to {RESULTS_PATH}")


if __name__ == "__main__":
    evaluate()