from pathlib import Path
import sys
from typing import List, Optional
import json

sys.path.append(str(Path(__file__).parent.parent))

from src.config import *
from src.data.processor import DocumentProcessor
from src.data.chunking import RecursiveChunker, LegalChunker, SemanticChunker
from src.rag.vector_store import VectorStoreManager, HybridSearch
from src.rag.retrieval import Retriever, CitationTracker
from src.rag.qa_chain import LegalQAChain, ConversationalQAChain


class RAGPipeline:
    def __init__(
        self,
        index_name: str = PINECONE_INDEX_NAME,
        chunking_strategy: str = "legal",
        use_hybrid_search: bool = True
    ):
        self.index_name = index_name
        self.chunking_strategy = chunking_strategy
        self.use_hybrid_search = use_hybrid_search
        
        self.processor = DocumentProcessor()
        self.chunker = self._get_chunker()
        self.vector_store = None
        self.retriever = None
        self.qa_chain = None
    
    def _get_chunker(self):
        if self.chunking_strategy == "legal":
            return LegalChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        elif self.chunking_strategy == "semantic":
            return SemanticChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        else:
            return RecursiveChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    
    def initialize_vector_store(self, create_new: bool = False):
        self.vector_store = VectorStoreManager(
            api_key=PINECONE_API_KEY,
            index_name=self.index_name,
            embedding_model=EMBEDDING_MODEL,
            dimension=EMBEDDING_DIMENSION
        )
        
        if create_new:
            self.vector_store.create_index()
        else:
            self.vector_store.connect_to_index()
        
        print(f"Vector store initialized: {self.index_name}")
    
    def process_documents(self, input_dir: Path) -> List:
        print(f"Processing documents from {input_dir}")
        documents = self.processor.process_directory(input_dir)
        print(f"Processed {len(documents)} documents")
        return documents
    
    def chunk_documents(self, documents: List) -> List:
        print(f"Chunking documents using {self.chunking_strategy} strategy")
        all_chunks = []
        
        for doc in documents:
            chunks = self.chunker.chunk(
                text=doc.content,
                metadata=doc.metadata,
                doc_id=doc.doc_id
            )
            all_chunks.extend(chunks)
        
        print(f"Created {len(all_chunks)} chunks")
        return all_chunks
    
    def index_chunks(self, chunks: List, namespace: str = ""):
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        print(f"Indexing {len(chunks)} chunks to Pinecone")
        self.vector_store.upsert_documents(chunks, namespace=namespace)
        print("Indexing complete")
    
    def setup_retriever(self):
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        self.retriever = Retriever(
            vector_store=self.vector_store,
            rerank=True,
            cohere_api_key=COHERE_API_KEY
        )
        
        print("Retriever initialized with reranking")
    
    def setup_qa_chain(self, streaming: bool = False):
        if not self.retriever:
            raise ValueError("Retriever not initialized")
        
        self.qa_chain = LegalQAChain(
            retriever=self.retriever,
            model=LLM_MODEL,
            temperature=TEMPERATURE,
            streaming=streaming
        )
        
        print("QA chain initialized")
    
    def ingest_documents(
        self,
        input_dir: Path,
        namespace: str = "",
        create_index: bool = False
    ):
        self.initialize_vector_store(create_new=create_index)
        
        documents = self.process_documents(input_dir)
        
        chunks = self.chunk_documents(documents)
        
        self.index_chunks(chunks, namespace=namespace)
        
        stats = self.vector_store.get_stats()
        print(f"Index stats: {stats}")
        
        return documents, chunks
    
    def setup_for_querying(self):
        if not self.vector_store:
            self.initialize_vector_store(create_new=False)
        
        self.setup_retriever()
        self.setup_qa_chain()
        
        print("Pipeline ready for querying")
    
    def query(self, question: str, top_k: int = RETRIEVAL_TOP_K) -> dict:
        if not self.qa_chain:
            raise ValueError("QA chain not initialized")
        
        return self.qa_chain.answer(question=question, top_k=top_k)
    
    def compare_documents(
        self,
        question: str,
        doc_ids: List[str],
        top_k_per_doc: int = 3
    ) -> dict:
        if not self.qa_chain:
            raise ValueError("QA chain not initialized")
        
        return self.qa_chain.compare_documents(
            question=question,
            doc_ids=doc_ids,
            top_k_per_doc=top_k_per_doc
        )


def run_full_pipeline(
    input_dir: Path,
    index_name: str,
    create_new_index: bool = True,
    chunking_strategy: str = "legal"
):
    pipeline = RAGPipeline(
        index_name=index_name,
        chunking_strategy=chunking_strategy
    )
    
    documents, chunks = pipeline.ingest_documents(
        input_dir=input_dir,
        create_index=create_new_index
    )
    
    pipeline.setup_for_querying()
    
    return pipeline


def save_processed_data(documents: List, chunks: List, output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    docs_file = output_dir / "documents.json"
    chunks_file = output_dir / "chunks.json"
    
    docs_data = [doc.to_dict() for doc in documents]
    with open(docs_file, 'w') as f:
        json.dump(docs_data, f, indent=2)
    
    chunks_data = [{
        'content': chunk.content,
        'metadata': chunk.metadata,
        'chunk_id': chunk.chunk_id,
        'doc_id': chunk.doc_id,
        'chunk_index': chunk.chunk_index
    } for chunk in chunks]
    
    with open(chunks_file, 'w') as f:
        json.dump(chunks_data, f, indent=2)
    
    print(f"Saved processed data to {output_dir}")


if __name__ == "__main__":
    input_directory = RAW_DATA_DIR
    
    pipeline = run_full_pipeline(
        input_dir=input_directory,
        index_name=PINECONE_INDEX_NAME,
        create_new_index=True,
        chunking_strategy="legal"
    )
    
    sample_question = "What are the key holdings in recent Supreme Court cases?"
    result = pipeline.query(sample_question)
    
    print(f"\nQuestion: {sample_question}")
    print(f"Answer: {result['answer']}")
    print(f"\nSources: {len(result['sources'])}")
