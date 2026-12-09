from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

from app.rag.document_loader import load_all_documents
from app.rag.chunking import section_chunks


ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = ROOT / "app" / "data" / "documents"
STORAGE_DIR = ROOT / "storage"


def select_latest_versions(documents):
    """Keep one latest version per doc_id, preferring current status on ties."""
    grouped = defaultdict(list)
    for doc in documents:
        grouped[doc.metadata["doc_id"]].append(doc)

    selected = []
    for doc_id, versions in grouped.items():
        versions.sort(
            key=lambda d: (
                d.metadata["date"],
                tuple(int(part) if part.isdigit() else part
                      for part in d.metadata["version"].split(".")),
                str(d.metadata.get("status", "")).lower() == "current",
            ),
            reverse=True,
        )
        selected.append(versions[0])
    return sorted(selected, key=lambda d: d.metadata["doc_id"])


def run_ingestion():
    all_documents = load_all_documents(DOCUMENTS_DIR)
    selected_documents = select_latest_versions(all_documents)

    chunks = []
    for document in selected_documents:
        chunks.extend(section_chunks(document))

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    chunks_path = STORAGE_DIR / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    report = {
        "source_files_found": len(all_documents),
        "documents_selected_after_versioning": len(selected_documents),
        "chunks_created": len(chunks),
        "selected_documents": [
            {
                "file": doc.path,
                "doc_id": doc.metadata["doc_id"],
                "title": doc.metadata["title"],
                "team": doc.metadata["team"],
                "version": doc.metadata["version"],
                "date": doc.metadata["date"].isoformat(),
            }
            for doc in selected_documents
        ],
        "answer_key_indexed": False,
    }
    (STORAGE_DIR / "ingestion_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    result = run_ingestion()
    print(json.dumps(result, indent=2))
