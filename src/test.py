import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import app

retriever = app.build_retriever(app.documents)

if retriever is None:
    print("No uploaded PDFs found.")
    raise SystemExit

print("\nTotal PDFs:", len(app.documents))
print("Total chunks:", len(retriever.chunks))

keywords = ["dpr", "bart"]

for keyword in keywords:
    print(f"\n========== {keyword.upper()} ==========")

    for chunk in retriever.chunks:
        text = chunk["text"].lower()

        if keyword in text:
            print("\n----------------------------")
            print("Source:", chunk["source"])
            print("Page:", chunk["page"])
            print("Chunk:", chunk["chunk_index"])
            print(chunk["text"][:1000])
            
