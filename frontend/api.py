from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import sys
from pathlib import Path
import asyncio
import json

sys.path.append(str(Path(__file__).parent.parent))

from src.pipeline import RAGPipeline
from src.config import PINECONE_INDEX_NAME

app = FastAPI(title="Legal Research API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = None


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    stream: bool = False


class CompareRequest(BaseModel):
    question: str
    doc_ids: List[str]
    top_k_per_doc: int = 3


class QueryResponse(BaseModel):
    answer: str
    question: str
    sources: List[dict]


@app.on_event("startup")
async def startup_event():
    global pipeline
    pipeline = RAGPipeline(index_name=PINECONE_INDEX_NAME)
    pipeline.setup_for_querying()
    print("RAG Pipeline initialized")


@app.get("/")
async def root():
    return {
        "message": "Legal Research API",
        "version": "1.0.0",
        "endpoints": {
            "query": "/query",
            "compare": "/compare",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "pipeline_initialized": pipeline is not None
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    if not pipeline:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")
    
    try:
        if request.stream:
            return StreamingResponse(
                stream_answer(request.question, request.top_k),
                media_type="text/event-stream"
            )
        else:
            result = pipeline.query(
                question=request.question,
                top_k=request.top_k
            )
            return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def stream_answer(question: str, top_k: int):
    try:
        retrieved_docs = pipeline.retriever.retrieve(query=question, top_k=top_k)
        
        context = pipeline.qa_chain._format_context(retrieved_docs)
        
        prompt_value = pipeline.qa_chain.qa_prompt.format_messages(
            context=context,
            question=question
        )
        
        for chunk in pipeline.qa_chain.llm.stream(prompt_value):
            if chunk.content:
                data = {
                    "type": "token",
                    "content": chunk.content
                }
                yield f"data: {json.dumps(data)}\n\n"
                await asyncio.sleep(0.01)
        
        sources = pipeline.qa_chain._format_sources(retrieved_docs)
        sources_data = {
            "type": "sources",
            "content": sources
        }
        yield f"data: {json.dumps(sources_data)}\n\n"
        
        yield "data: {\"type\": \"done\"}\n\n"
    
    except Exception as e:
        error_data = {
            "type": "error",
            "content": str(e)
        }
        yield f"data: {json.dumps(error_data)}\n\n"


@app.post("/compare")
async def compare_documents(request: CompareRequest):
    if not pipeline:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")
    
    try:
        result = pipeline.compare_documents(
            question=request.question,
            doc_ids=request.doc_ids,
            top_k_per_doc=request.top_k_per_doc
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    if not pipeline or not pipeline.vector_store:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")
    
    try:
        stats = pipeline.vector_store.get_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
