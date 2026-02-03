from typing import List, Dict, Optional, Tuple
import numpy as np
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
import time
from tqdm import tqdm
import json


class VectorStoreManager:
    def __init__(
        self,
        api_key: str,
        index_name: str,
        embedding_model: str = "text-embedding-3-large",
        dimension: int = 3072,
        metric: str = "cosine"
    ):
        self.pc = Pinecone(api_key=api_key)
        self.index_name = index_name
        self.dimension = dimension
        self.metric = metric
        
        if embedding_model.startswith("text-embedding"):
            self.embeddings = OpenAIEmbeddings(model=embedding_model)
        else:
            self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        
        self.index = None
    
    def create_index(self, cloud: str = "aws", region: str = "us-east-1"):
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        
        if self.index_name in existing_indexes:
            print(f"Index '{self.index_name}' already exists")
            self.index = self.pc.Index(self.index_name)
            return
        
        print(f"Creating index '{self.index_name}'...")
        self.pc.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric=self.metric,
            spec=ServerlessSpec(cloud=cloud, region=region)
        )
        
        while not self.pc.describe_index(self.index_name).status['ready']:
            time.sleep(1)
        
        self.index = self.pc.Index(self.index_name)
        print(f"Index '{self.index_name}' created successfully")
    
    def connect_to_index(self):
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            raise ValueError(f"Index '{self.index_name}' does not exist")
        
        self.index = self.pc.Index(self.index_name)
        print(f"Connected to index '{self.index_name}'")
    
    def embed_texts(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.embeddings.embed_documents(batch)
            embeddings.extend(batch_embeddings)
            time.sleep(0.1)
        
        return embeddings
    
    def upsert_documents(
        self,
        chunks: List,
        batch_size: int = 100,
        namespace: str = ""
    ):
        if not self.index:
            raise ValueError("Index not initialized. Call create_index() or connect_to_index() first")
        
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embed_texts(texts)
        
        vectors = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            vector = {
                'id': chunk.chunk_id,
                'values': embedding,
                'metadata': {
                    'text': chunk.content,
                    'doc_id': chunk.doc_id,
                    'chunk_index': chunk.chunk_index,
                    **chunk.metadata
                }
            }
            vectors.append(vector)
        
        for i in tqdm(range(0, len(vectors), batch_size), desc="Upserting to Pinecone"):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch, namespace=namespace)
            time.sleep(0.1)
        
        print(f"Upserted {len(vectors)} vectors to index '{self.index_name}'")
    
    def query(
        self,
        query_text: str,
        top_k: int = 5,
        namespace: str = "",
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        if not self.index:
            raise ValueError("Index not initialized")
        
        query_embedding = self.embeddings.embed_query(query_text)
        
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            namespace=namespace,
            filter=filter_dict
        )
        
        return results['matches']
    
    def delete_all(self, namespace: str = ""):
        if not self.index:
            raise ValueError("Index not initialized")
        
        self.index.delete(delete_all=True, namespace=namespace)
        print(f"Deleted all vectors from namespace '{namespace}'")
    
    def get_stats(self):
        if not self.index:
            raise ValueError("Index not initialized")
        
        return self.index.describe_index_stats()


class HybridSearch:
    def __init__(self, vector_store: VectorStoreManager, alpha: float = 0.5):
        self.vector_store = vector_store
        self.alpha = alpha
        self.bm25 = None
        self.documents = []
    
    def build_bm25_index(self, documents: List[str]):
        from rank_bm25 import BM25Okapi
        import nltk
        
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        self.documents = documents
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
    
    def keyword_search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        if not self.bm25:
            raise ValueError("BM25 index not built. Call build_bm25_index() first")
        
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = [(idx, scores[idx]) for idx in top_indices]
        
        return results
    
    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        namespace: str = ""
    ) -> List[Dict]:
        semantic_results = self.vector_store.query(
            query_text=query,
            top_k=top_k * 2,
            namespace=namespace
        )
        
        if not self.bm25:
            return semantic_results[:top_k]
        
        keyword_results = self.keyword_search(query, top_k=top_k * 2)
        
        combined_scores = {}
        
        for result in semantic_results:
            doc_id = result['id']
            semantic_score = result['score']
            combined_scores[doc_id] = self.alpha * semantic_score
        
        for idx, keyword_score in keyword_results:
            if idx < len(self.documents):
                doc_text = self.documents[idx]
                
                for result in semantic_results:
                    if result['metadata'].get('text', '') == doc_text:
                        doc_id = result['id']
                        if doc_id in combined_scores:
                            combined_scores[doc_id] += (1 - self.alpha) * keyword_score
                        else:
                            combined_scores[doc_id] = (1 - self.alpha) * keyword_score
        
        sorted_results = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        final_results = []
        for doc_id, score in sorted_results:
            for result in semantic_results:
                if result['id'] == doc_id:
                    result['score'] = score
                    final_results.append(result)
                    break
        
        return final_results
