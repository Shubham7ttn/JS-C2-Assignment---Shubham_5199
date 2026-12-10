# Secure Knowledge Assistant

**C2 Level Assessment Project**

An AI-powered enterprise knowledge assistant built with Retrieval-Augmented Generation (RAG), LangGraph, FastAPI, and the Model Context Protocol (MCP).

The system retrieves relevant knowledge-base content, generates answers with citations, and enforces team-based access control.

## Features

- Markdown document ingestion with YAML metadata validation.
- Section-aware chunking using Markdown headings.
- Latest-version selection for documents sharing a document ID.
- ChromaDB vector search combined with BM25 keyword retrieval.
- Reciprocal Rank Fusion for hybrid retrieval.
- Groq-powered answer generation with source citations.
- LangGraph workflow for input validation, answer generation, and response validation.
- FastAPI endpoint protected by team-specific API keys.
- MCP tools for searching knowledge, retrieving sections, and listing accessible sources.
- Team-based document access restrictions.
- Audit logging without storing API keys or retrieved document contents.
- Docker and Docker Compose deployment.

## Architecture

```mermaid
flowchart TD
    A[User / Client] --> B[FastAPI]
    B --> C[API Key Authentication]
    C --> D[Team Access Control]
    D --> E[LangGraph Workflow]
    E --> F[Hybrid Retrieval]
    F --> G[ChromaDB Vector Search]
    F --> H[BM25 Keyword Search]
    G --> I[Rank Fusion]
    H --> I
    I --> J[Authorized Context]
    J --> K[Groq LLM]
    K --> L[Citation Validation]
    L --> M[Answer and Sources]
    B --> N[Audit Logging]
    O[MCP Client] --> P[MCP Server]
    P --> D
    P --> F
