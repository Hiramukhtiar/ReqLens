# Advanced RAG Document Intelligence System

An AI application that reads multiple PDFs, research papers, and books, then
answers questions with exact page references.

## Features

- Upload multiple documents at once
- RAG (Retrieval-Augmented Generation) — finds the right parts of the document first, then the AI answers from only those parts, so answers stay correct and verified
- Requirement checker — finds unclear wording, missing details, and missing sections in stakeholder requirements before design starts
- Downloadable PDF and Word report with issues, fixes, and AI review
- Hybrid search — keyword (TF-IDF) + semantic (embeddings in ChromaDB)
- Reranking of retrieved passages before answering
- Hallucination check — flags answer sentences not supported by the documents
- Page-level citations for every answer
- Selectable models: Google Gemini, OpenAI GPT, Anthropic Claude
- FastAPI backend with a clean web frontend
- Works without an API key (shows retrieved passages) and without ChromaDB
  (falls back to keyword search)

## Architecture

```
PDFs -> text extraction (pypdf) -> chunking -> hybrid index
       (TF-IDF + ChromaDB embeddings)
Question -> hybrid search -> reranking -> LLM (Gemini/GPT/Claude)
         -> answer + page citations + hallucination check
```

## Run it

```bash
git clone https://github.com/Hiramukhtiar/advanced-rag-document-intelligence.git
cd advanced-rag-document-intelligence
pip install -r requirements.txt
cp .env.example .env   # add one API key (Gemini is free)
uvicorn backend.app:app --reload
```

Open http://127.0.0.1:8000 in your browser.

## Tech stack

Python · FastAPI · ChromaDB (vector database) · scikit-learn ·
pypdf · Gemini / GPT / Claude APIs
