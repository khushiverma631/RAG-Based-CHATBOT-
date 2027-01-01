# from pathlib import Path

# from sentence_transformers import SentenceTransformer
# import faiss
# import numpy as np

# from ingest import ingest_pdf, PDF_PATH


#         texts = [chunk["text"] for chunk in self.chunks]

#         print("Creating document embeddings...")
#         embeddings = self.model.encode(
#             texts,
#             convert_to_numpy=True,
#             show_progress_bar=True
#         )

#         embeddings = np.asarray(embeddings, dtype="float32")
#         faiss.normalize_L2(embeddings)

#         dimension = embeddings.shape[1]
#         self.index = faiss.IndexFlatIP(dimension)
#         self.index.add(embeddings)

#         print(f"Indexed {self.index.ntotal} chunks.")

#     def retrieve(self, question, top_k=5):
#         query_embedding = self.model.encode(
#             [question],
#             convert_to_numpy=True
#         )

#         query_embedding = np.asarray(
#             query_embedding, dtype="float32"
#         )
#         faiss.normalize_L2(query_embedding)

#         k = min(top_k, len(self.chunks))
#         scores, indices = self.index.search(query_embedding, k)

#         results = []

#         for idx, score in zip(indices[0], scores[0]):
#             if idx < 0:
#                 continue

#             chunk = self.chunks[int(idx)]

#             results.append({
#                 "text": chunk["text"],
#                 "page": chunk["page"],
#                 "chunk_index": chunk["chunk_index"],
#                 "source": chunk["source"],
#                 "score": float(score)
#             })

#         return results


# if __name__ == "__main__":
#     retriever = DocumentRetriever()

#     question = "How does VIN help an agent plan a path?"
#     results = retriever.retrieve(question)

#     print(f"\nQuestion: {question}")

#     for rank, result in enumerate(results, start=1):
#         print(f"\nResult {rank}")
#         print(f"Source: {result['source']}")
#         print(f"Page: {result['page']}")
#         print(f"Similarity: {result['score']:.4f}")
#         print(result["text"])





from collections import Counter
import math
from pathlib import Path
import re

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

from ingest import ingest_pdf, PDF_PATH


def tokenize(text):
    """Lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return re.findall(r"\w+", text.lower())


class BM25Index:
    """Lightweight CPU BM25 index for sparse keyword retrieval."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.tokenized_docs = [tokenize(t) for t in texts]
        self.num_docs = len(self.tokenized_docs)
        self.doc_freqs = [Counter(doc) for doc in self.tokenized_docs]
        self.doc_lengths = [len(doc) for doc in self.tokenized_docs]
        self.avgdl = sum(self.doc_lengths) / self.num_docs if self.num_docs else 1.0

        df = Counter()
        for freqs in self.doc_freqs:
            for term in freqs:
                df[term] += 1

        self.idf = {
            term: math.log((self.num_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query, top_k=10):
        query_terms = tokenize(query)
        if not query_terms or self.num_docs == 0:
            return []

        scores = []
        for idx, freqs in enumerate(self.doc_freqs):
            score = 0.0
            dl = self.doc_lengths[idx]
            for term in query_terms:
                if term not in freqs:
                    continue
                tf = freqs[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class DocumentRetriever:
    def __init__(self, pdf_paths=None, model=None):
        if pdf_paths is None:
            pdf_paths = [PDF_PATH]

        self.chunks = []

        print("Loading and processing PDFs...")

        for entry in pdf_paths:
            if isinstance(entry, dict):
                pdf_path = Path(entry["path"])
                source_name = entry.get("name") or pdf_path.name
            else:
                pdf_path = Path(entry)
                source_name = pdf_path.name

            if not pdf_path.is_file():
                raise FileNotFoundError(f"PDF not found: {pdf_path}")

            if pdf_path.suffix.lower() != ".pdf":
                raise ValueError(f"Not a PDF file: {pdf_path.name}")

            pdf_chunks = ingest_pdf(pdf_path, source_name=source_name)
            self.chunks.extend(pdf_chunks)

        if not self.chunks:
            raise ValueError("No text chunks found in the supplied PDFs.")

        print(f"Total chunks from all PDFs: {len(self.chunks)}")

        if model is None:
            print("Loading embedding model...")
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
        else:
            self.model = model

        texts = [chunk["text"] for chunk in self.chunks]

        print("Creating document embeddings...")
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(embeddings, dtype="float32")
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.bm25 = BM25Index(texts)

        print(f"Indexed {self.index.ntotal} chunks (FAISS + BM25).")

    def retrieve(self, question, top_k=5, rrf_k=60):
        candidate_k = min(max(top_k * 3, 15), len(self.chunks))

        # 1. Dense retrieval (FAISS)
        query_embedding = self.model.encode([question], convert_to_numpy=True)
        query_embedding = np.asarray(query_embedding, dtype="float32")
        faiss.normalize_L2(query_embedding)

        dense_scores, dense_indices = self.index.search(query_embedding, candidate_k)

        rrf_scores = {}
        dense_sim = {}

        for rank, (idx, score) in enumerate(zip(dense_indices[0], dense_scores[0]), start=1):
            if idx < 0:
                continue
            idx = int(idx)
            dense_sim[idx] = float(score)
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        # 2. Sparse retrieval (BM25)
        bm25_hits = self.bm25.search(question, top_k=candidate_k)
        for rank, (idx, _bm25_score) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        # 3. Fuse and return top_k
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        max_rrf = 2.0 / (rrf_k + 1)

        results = []
        for idx, fused_score in ranked:
            chunk = self.chunks[idx]
            results.append({
                "text": chunk["text"],
                "page": chunk["page"],
                "chunk_index": chunk["chunk_index"],
                "source": chunk["source"],
                "score": float(fused_score / max_rrf),
                "dense_score": dense_sim.get(idx, 0.0),
            })

        return results
