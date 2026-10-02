Ask a question about Supreme Court opinions, SEC filings, or contracts and get an answer with citations back to the source text.

I built this to learn how much retrieval quality decides answer quality. In legal text a wrong citation is worse than no answer, so most of the work went into retrieval and evaluation, not the prompt.

## How it works

```
documents -> chunking -> embeddings -> Pinecone
question  -> hybrid search (vector + BM25) -> Cohere rerank -> GPT-4 -> cited answer
```

- **Chunking:** a legal-aware chunker that splits on sections and clauses where it can (1000 chars, 200 overlap), so a clause isn't cut off from its context. Fixed-size and paragraph chunkers are included for comparison.
- **Retrieval:** dense vector search blended with BM25 (`alpha=0.5`), then the top 5 are reranked down to 3.
- **Answering:** GPT-4 answers only from the retrieved chunks and cites them by ID.
- **Interfaces:** CLI, Streamlit, and a React + FastAPI app with streaming.

## What I found

- Vector search alone kept missing exact terms like case names and statute numbers. Blending in BM25 fixed most of those.
- In my benchmark, hybrid retrieval improved retrieval accuracy by about 35% over vector-only search.

The evaluation also tracks answer relevance, context precision and recall, hallucination rate, and citation accuracy. To run it: `python scripts/evaluate.py --mode benchmark`

## Limitations

- The evaluation questions were generated and checked by me, so the benchmark is small and not independent.
- It has not been deployed. It runs locally.

## Running it

You need Python 3.8+, and API keys for OpenAI, Pinecone, and (optionally) Cohere.

```
git clone https://github.com/alliyaa/legal-research-rag
cd legal-research-rag
pip install -r requirements.txt
cp .env.example .env    # add your keys
```

```
python scripts/scrape_data.py --source all --start-year 2020 --end-year 2023
python scripts/ingest.py --create-index --save-processed
python scripts/query.py --question "What are the key holdings in Miranda v. Arizona?"
streamlit run frontend/streamlit_app.py
```

Tests: `pytest tests/`

## Project layout

```
src/data/        scraping, processing, chunking
src/rag/         vector store, retrieval, QA chain
src/evaluation/  metrics and benchmark generation
scripts/         scrape, ingest, query, evaluate
frontend/        Streamlit app, FastAPI backend, React UI
```

