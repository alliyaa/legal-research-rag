from typing import List, Dict, Optional
import cohere
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage


class Retriever:
    def __init__(
        self,
        vector_store,
        rerank: bool = True,
        rerank_model: str = "rerank-english-v3.0",
        cohere_api_key: Optional[str] = None
    ):
        self.vector_store = vector_store
        self.rerank = rerank
        
        if rerank and cohere_api_key:
            self.cohere_client = cohere.Client(cohere_api_key)
            self.rerank_model = rerank_model
        else:
            self.cohere_client = None
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        rerank_top_k: Optional[int] = None,
        namespace: str = "",
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        initial_k = top_k * 3 if self.rerank else top_k
        
        results = self.vector_store.query(
            query_text=query,
            top_k=initial_k,
            namespace=namespace,
            filter_dict=filter_dict
        )
        
        if self.rerank and self.cohere_client and len(results) > 1:
            rerank_k = rerank_top_k if rerank_top_k else top_k
            results = self._rerank_results(query, results, rerank_k)
        
        return results[:top_k]
    
    def _rerank_results(self, query: str, results: List[Dict], top_k: int) -> List[Dict]:
        documents = [r['metadata'].get('text', '') for r in results]
        
        try:
            rerank_response = self.cohere_client.rerank(
                model=self.rerank_model,
                query=query,
                documents=documents,
                top_n=top_k
            )
            
            reranked_results = []
            for result in rerank_response.results:
                original_result = results[result.index]
                original_result['rerank_score'] = result.relevance_score
                reranked_results.append(original_result)
            
            return reranked_results
        except Exception as e:
            print(f"Reranking failed: {e}. Returning original results.")
            return results
    
    def retrieve_with_context(
        self,
        query: str,
        top_k: int = 5,
        context_window: int = 1
    ) -> List[Dict]:
        results = self.retrieve(query, top_k=top_k)
        
        enriched_results = []
        for result in results:
            doc_id = result['metadata']['doc_id']
            chunk_index = result['metadata']['chunk_index']
            
            prev_chunks = []
            next_chunks = []
            
            for i in range(1, context_window + 1):
                prev_id = f"{doc_id}_chunk_{chunk_index - i}"
                next_id = f"{doc_id}_chunk_{chunk_index + i}"
                
                try:
                    prev_result = self.vector_store.index.fetch(ids=[prev_id])
                    if prev_id in prev_result['vectors']:
                        prev_chunks.append(prev_result['vectors'][prev_id]['metadata'].get('text', ''))
                except:
                    pass
                
                try:
                    next_result = self.vector_store.index.fetch(ids=[next_id])
                    if next_id in next_result['vectors']:
                        next_chunks.append(next_result['vectors'][next_id]['metadata'].get('text', ''))
                except:
                    pass
            
            prev_chunks.reverse()
            
            context = '\n\n'.join(
                prev_chunks +
                [result['metadata'].get('text', '')] +
                next_chunks
            )
            
            result['metadata']['context'] = context
            enriched_results.append(result)
        
        return enriched_results


class MultiDocumentRetriever:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
    
    def compare_documents(
        self,
        query: str,
        doc_ids: List[str],
        top_k_per_doc: int = 3
    ) -> Dict[str, List[Dict]]:
        results_by_doc = {}
        
        for doc_id in doc_ids:
            filter_dict = {'doc_id': doc_id}
            results = self.retriever.retrieve(
                query=query,
                top_k=top_k_per_doc,
                filter_dict=filter_dict
            )
            results_by_doc[doc_id] = results
        
        return results_by_doc
    
    def aggregate_results(
        self,
        query: str,
        doc_ids: Optional[List[str]] = None,
        top_k: int = 10
    ) -> List[Dict]:
        if doc_ids:
            all_results = []
            for doc_id in doc_ids:
                filter_dict = {'doc_id': doc_id}
                results = self.retriever.retrieve(
                    query=query,
                    top_k=top_k,
                    filter_dict=filter_dict
                )
                all_results.extend(results)
            
            all_results.sort(key=lambda x: x.get('score', 0), reverse=True)
            return all_results[:top_k]
        else:
            return self.retriever.retrieve(query=query, top_k=top_k)


class CitationTracker:
    def __init__(self):
        self.citations = []
    
    def add_citation(self, source: str, text: str, metadata: Dict):
        citation = {
            'source': source,
            'text': text,
            'metadata': metadata,
            'citation_id': len(self.citations)
        }
        self.citations.append(citation)
        return citation['citation_id']
    
    def get_citation(self, citation_id: int) -> Optional[Dict]:
        if 0 <= citation_id < len(self.citations):
            return self.citations[citation_id]
        return None
    
    def get_all_citations(self) -> List[Dict]:
        return self.citations
    
    def format_citations(self, style: str = "apa") -> List[str]:
        formatted = []
        
        for i, citation in enumerate(self.citations):
            metadata = citation['metadata']
            
            if style == "apa":
                title = metadata.get('title', 'Untitled')
                filename = metadata.get('filename', 'Unknown')
                date = metadata.get('processed_date', 'n.d.')
                formatted.append(f"[{i+1}] {title}. {filename}. Retrieved {date}")
            elif style == "mla":
                title = metadata.get('title', 'Untitled')
                formatted.append(f"[{i+1}] \"{title}.\"")
            else:
                formatted.append(f"[{i+1}] {citation['source']}")
        
        return formatted
    
    def clear(self):
        self.citations = []
