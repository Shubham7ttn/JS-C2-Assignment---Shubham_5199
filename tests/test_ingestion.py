from pathlib import Path

from app.rag.document_loader import load_all_documents
from app.rag.ingestion import DOCUMENTS_DIR, select_latest_versions
from app.rag.chunking import section_chunks


def test_all_12_source_documents_load():
    documents = load_all_documents(DOCUMENTS_DIR)
    assert len(documents) == 12


def test_latest_leave_policy_is_selected():
    documents = select_latest_versions(load_all_documents(DOCUMENTS_DIR))
    leave_docs = [d for d in documents if d.metadata["doc_id"] == "hr-leave-policy"]
    assert len(leave_docs) == 1
    assert leave_docs[0].metadata["version"] == "2.0"


def test_team_metadata_is_preserved():
    documents = load_all_documents(DOCUMENTS_DIR)
    assert {d.metadata["team"] for d in documents} == {"hr", "finance", "all"}


def test_handbook_is_split_into_subsections():
    documents = load_all_documents(DOCUMENTS_DIR)
    handbook = next(d for d in documents if d.metadata["doc_id"] == "all-employee-handbook")
    chunks = section_chunks(handbook)
    assert len(chunks) > 100
    assert any(c["metadata"]["heading_level"] == 3 for c in chunks)
    assert all(c["metadata"]["team"] == "all" for c in chunks)
