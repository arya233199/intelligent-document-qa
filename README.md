# Intelligent Document Question-Answering System

An end-to-end Retrieval-Augmented Generation (RAG) application that enables users to upload PDF documents, ask natural language questions and receive evidence-backed answers with source citations.

The system runs locally using open-source language models, reducing dependence on commercial LLM APIs.

## Key Features

- Multi-document PDF ingestion and management
- Semantic search using FAISS and Sentence Transformers
- BM25 keyword retrieval
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Local LLM inference using Ollama and Qwen2.5
- NLI-based factual claim verification
- Unsupported claim detection and answer repair
- Evidence-based citations with page references
- Prompt injection detection
- Relevance-based abstention
- Duplicate document detection using SHA-256
- REST API using FastAPI
- Interactive React and TypeScript frontend
- Response latency and token usage tracking

## System Architecture

```text
React + TypeScript Frontend
            |
        FastAPI
            |
     Security Guard
            |
    Document Retrieval
       /          \
 FAISS Search   BM25 Search
       \          /
  Reciprocal Rank Fusion
            |
   Cross-Encoder Reranking
            |
     Relevance Guard
            |
      Context Builder
            |
     Ollama / Qwen2.5
            |
   Claim Extraction & NLI
            |
    Verification & Repair
            |
    Answer with Citations
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python, TypeScript |
| Frontend | React, Vite |
| Backend | FastAPI, Uvicorn |
| Vector Search | FAISS |
| Embeddings | all-MiniLM-L6-v2 |
| Keyword Retrieval | BM25 |
| Reranking | MS MARCO MiniLM Cross-Encoder |
| Language Model | Qwen2.5:1.5B |
| Model Serving | Ollama |
| Verification | Natural Language Inference |
| PDF Processing | PyMuPDF |
| Version Control | Git |

## Getting Started

### Prerequisites

- Python 3.10
- Node.js compatible with the project's Vite version
- Git
- Ollama

### Backend Installation

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Start Ollama

```bash
ollama pull qwen2.5:1.5b
ollama serve
```

### Start the Backend

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

API documentation: http://127.0.0.1:8000/docs

### Start the Frontend

Open a separate terminal:

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Application: http://127.0.0.1:5173

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Application health |
| GET | /documents | List documents |
| POST | /documents/upload | Upload PDF |
| DELETE | /documents/{document_id} | Delete document |
| POST | /ask | Ask a question |

## Evaluation

An initial 12-question evaluation of the core RAG pipeline achieved:

- Overall accuracy: 75%
- Answerable question accuracy: 62.5%
- Unsupported question rejection: 100%

These results are based on a small development dataset and should not be interpreted as generalised production performance.

## Current Limitations

- Sensitivity to question phrasing
- Occasional incorrect abstentions
- Incomplete answers to ambiguous questions
- CPU-dependent inference latency
- Limited prompt injection detection
- No authentication or multi-user isolation
- Scanned PDFs requiring OCR are not supported

## Future Improvements

- Query normalisation and expansion
- Improved answer completeness
- Retrieval threshold calibration
- Docker deployment
- Authentication and access control
- Larger evaluation datasets

## Author

**Arya Milind Gothankar**

MSc Computer Science (Data Science)

Technological University Dublin, Ireland

## Project Status

Version 1.0.0 — Functional MVP

Developed as an independent AI engineering portfolio project demonstrating retrieval-augmented generation, local LLM inference, factual verification, security guardrails and full-stack application development.