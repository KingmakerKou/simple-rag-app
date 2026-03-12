# Simple RAG App — LangChain + ChromaDB + HuggingFace

A minimal **Retrieval-Augmented Generation (RAG)** pipeline built with:
- **LangChain** — orchestration framework for LLM apps
- **ChromaDB** — local vector database for storing embeddings
- **HuggingFace Sentence Transformers** — free embedding model (no API key needed)
- **FLAN-T5** — lightweight local LLM for answer generation

## What is RAG?

RAG is an AI technique where relevant documents are **retrieved** from a knowledge base and passed as context to an LLM — grounding the model's answers in real data instead of relying purely on training memory.

```
Your Question
     ↓
[Embedding Model] → Query Vector
     ↓
[ChromaDB] → Top-K relevant chunks retrieved
     ↓
[LLM] → Answer generated using retrieved context
     ↓
Answer + Sources
```

## How to Run

```bash
# 1. Clone this repo
git clone https://github.com/KingmakerKou/simple-rag-app
cd simple-rag-app

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python rag_app.py
```

## What it does

1. Loads a `.txt` document
2. Splits it into overlapping chunks
3. Embeds each chunk using `sentence-transformers/all-MiniLM-L6-v2`
4. Stores embeddings in a local **ChromaDB** vector store
5. On query: retrieves top-3 relevant chunks + passes to LLM for answer generation

## Try with your own data

Just replace `sample_data.txt` with any text file — meeting notes, documentation, articles, etc.

## Tech Stack

| Component | Tool |
|---|---|
| LLM Framework | LangChain |
| Vector Store | ChromaDB |
| Embeddings | HuggingFace Sentence Transformers |
| LLM | Google FLAN-T5 (local, free) |
| Language | Python 3.9+ |
