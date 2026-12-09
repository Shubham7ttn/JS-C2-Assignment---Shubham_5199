# Secure Knowledge Assistant

**C2 Level Assessment Project**  
**Developer:** Shubham 
**Employee ID:** 5199  
**Organization:** TO THE NEW

An AI-powered enterprise document assistant focused on secure document retrieval, team-based access control, accurate answers with citations, and MCP/API integration.

## Phase 1: Document ingestion

This starter currently implements:
- Markdown document loading and YAML front matter validation
- Extraction of title, doc_id, team, date, and version metadata
- Section-aware chunking using Markdown `##` and `###` headings
- Latest-version selection for documents sharing a `doc_id`
- JSONL chunk output and an ingestion report
- Initial automated tests

The 12 supplied Markdown knowledge-base documents are stored in `app/data/documents/`.

**Important:** The separate assessment answer-key PDF is intentionally not included in the indexed knowledge base.

## Windows setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.rag.ingestion
pytest -q
```

## Output

The ingestion command creates:
- `storage/chunks.jsonl`
- `storage/ingestion_report.json`

## Planned next phases

1. Embeddings, vector database, retrieval, and reranking
2. Server-side team access control and API-key authentication
3. LangGraph agent workflow and citations
4. MCP server with `search_knowledge`, `get_document_section`, and `list_sources`
5. FastAPI `POST /ask`, audit logging, and Docker Compose
6. Evaluation against the supplied assessment questions and security attacks

This repository is being developed incrementally for the C2 Level Assessment.
