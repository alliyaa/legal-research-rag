from typing import List, Dict, Optional, Tuple
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
import re


class LegalQAChain:
    def __init__(
        self,
        retriever,
        model: str = "gpt-4-turbo-preview",
        temperature: float = 0.1,
        streaming: bool = False
    ):
        self.retriever = retriever
        self.model = model
        self.temperature = temperature
        
        callbacks = [StreamingStdOutCallbackHandler()] if streaming else None
        
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            streaming=streaming,
            callbacks=callbacks
        )
        
        self.qa_prompt = self._create_qa_prompt()
        self.comparison_prompt = self._create_comparison_prompt()
    
    def _create_qa_prompt(self) -> ChatPromptTemplate:
        system_template = """You are a legal research assistant with expertise in analyzing legal documents, case law, and legal precedents.

Your task is to answer questions based solely on the provided context from legal documents. Follow these guidelines:

1. Base your answer ONLY on the provided context
2. Include specific citations in your response using [Source X] format
3. If the context doesn't contain enough information to answer fully, state what's missing
4. Use precise legal terminology where appropriate
5. When referencing specific cases, statutes, or legal principles, cite them explicitly
6. Be objective and present facts without personal opinion
7. If multiple sources provide conflicting information, note this in your answer

Context from legal documents:
{context}

Question: {question}

Provide a comprehensive answer with citations."""

        return ChatPromptTemplate.from_messages([
            ("system", system_template)
        ])
    
    def _create_comparison_prompt(self) -> ChatPromptTemplate:
        system_template = """You are a legal research assistant specializing in comparative legal analysis.

Your task is to compare and contrast legal documents or provisions based on the provided contexts.

Guidelines:
1. Identify key similarities and differences
2. Cite specific passages from each document using [Source X] format
3. Organize your comparison clearly (e.g., point-by-point or side-by-side)
4. Highlight any conflicts or contradictions
5. Note unique provisions in each document
6. Provide objective analysis without bias

Document Contexts:
{contexts}

Comparison Request: {question}

Provide a detailed comparative analysis with citations."""

        return ChatPromptTemplate.from_messages([
            ("system", system_template)
        ])
    
    def answer(
        self,
        question: str,
        top_k: int = 5,
        return_sources: bool = True
    ) -> Dict:
        retrieved_docs = self.retriever.retrieve(query=question, top_k=top_k)
        
        context = self._format_context(retrieved_docs)
        
        prompt_value = self.qa_prompt.format_messages(
            context=context,
            question=question
        )
        
        response = self.llm.invoke(prompt_value)
        answer = response.content
        
        result = {
            'answer': answer,
            'question': question
        }
        
        if return_sources:
            result['sources'] = self._format_sources(retrieved_docs)
            result['raw_sources'] = retrieved_docs
        
        return result
    
    def compare_documents(
        self,
        question: str,
        doc_ids: List[str],
        top_k_per_doc: int = 3
    ) -> Dict:
        from .retrieval import MultiDocumentRetriever
        multi_retriever = MultiDocumentRetriever(self.retriever)
        
        results_by_doc = multi_retriever.compare_documents(
            query=question,
            doc_ids=doc_ids,
            top_k_per_doc=top_k_per_doc
        )
        
        contexts = []
        for doc_id, docs in results_by_doc.items():
            context = f"Document {doc_id}:\n"
            context += self._format_context(docs)
            contexts.append(context)
        
        combined_contexts = "\n\n".join(contexts)
        
        prompt_value = self.comparison_prompt.format_messages(
            contexts=combined_contexts,
            question=question
        )
        
        response = self.llm.invoke(prompt_value)
        answer = response.content
        
        return {
            'answer': answer,
            'question': question,
            'documents_compared': doc_ids,
            'sources_by_document': results_by_doc
        }
    
    def answer_with_citations(
        self,
        question: str,
        citation_tracker,
        top_k: int = 5
    ) -> Tuple[str, List[int]]:
        retrieved_docs = self.retriever.retrieve(query=question, top_k=top_k)
        
        citation_ids = []
        for doc in retrieved_docs:
            text = doc['metadata'].get('text', '')
            source = doc['metadata'].get('filename', 'Unknown')
            metadata = doc['metadata']
            
            citation_id = citation_tracker.add_citation(source, text, metadata)
            citation_ids.append(citation_id)
        
        context = self._format_context_with_citations(retrieved_docs, citation_ids)
        
        prompt_value = self.qa_prompt.format_messages(
            context=context,
            question=question
        )
        
        response = self.llm.invoke(prompt_value)
        answer = response.content
        
        return answer, citation_ids
    
    def _format_context(self, docs: List[Dict]) -> str:
        context_parts = []
        
        for i, doc in enumerate(docs, 1):
            text = doc['metadata'].get('text', '')
            filename = doc['metadata'].get('filename', 'Unknown')
            
            context_parts.append(f"[Source {i}] ({filename}):\n{text}")
        
        return "\n\n".join(context_parts)
    
    def _format_context_with_citations(
        self,
        docs: List[Dict],
        citation_ids: List[int]
    ) -> str:
        context_parts = []
        
        for i, (doc, citation_id) in enumerate(zip(docs, citation_ids), 1):
            text = doc['metadata'].get('text', '')
            filename = doc['metadata'].get('filename', 'Unknown')
            
            context_parts.append(
                f"[Source {i}] [Citation ID: {citation_id}] ({filename}):\n{text}"
            )
        
        return "\n\n".join(context_parts)
    
    def _format_sources(self, docs: List[Dict]) -> List[Dict]:
        sources = []
        
        for i, doc in enumerate(docs, 1):
            source = {
                'source_number': i,
                'filename': doc['metadata'].get('filename', 'Unknown'),
                'doc_id': doc['metadata'].get('doc_id', ''),
                'chunk_index': doc['metadata'].get('chunk_index', 0),
                'score': doc.get('score', 0),
                'text_preview': doc['metadata'].get('text', '')[:200] + '...'
            }
            sources.append(source)
        
        return sources
    
    def stream_answer(self, question: str, top_k: int = 5):
        retrieved_docs = self.retriever.retrieve(query=question, top_k=top_k)
        context = self._format_context(retrieved_docs)
        
        prompt_value = self.qa_prompt.format_messages(
            context=context,
            question=question
        )
        
        for chunk in self.llm.stream(prompt_value):
            yield chunk.content
    
    def extract_citations_from_answer(self, answer: str) -> List[int]:
        citation_pattern = r'\[Source (\d+)\]'
        citations = re.findall(citation_pattern, answer)
        return [int(c) for c in citations]


class ConversationalQAChain:
    def __init__(
        self,
        qa_chain: LegalQAChain,
        max_history: int = 5
    ):
        self.qa_chain = qa_chain
        self.max_history = max_history
        self.conversation_history = []
    
    def add_to_history(self, question: str, answer: str):
        self.conversation_history.append({
            'question': question,
            'answer': answer
        })
        
        if len(self.conversation_history) > self.max_history:
            self.conversation_history.pop(0)
    
    def get_history_context(self) -> str:
        if not self.conversation_history:
            return ""
        
        history_parts = []
        for i, exchange in enumerate(self.conversation_history, 1):
            history_parts.append(
                f"Q{i}: {exchange['question']}\nA{i}: {exchange['answer']}"
            )
        
        return "\n\n".join(history_parts)
    
    def answer(self, question: str, top_k: int = 5) -> Dict:
        history_context = self.get_history_context()
        
        if history_context:
            contextualized_question = f"""Previous conversation:
{history_context}

Current question: {question}"""
        else:
            contextualized_question = question
        
        result = self.qa_chain.answer(
            question=contextualized_question,
            top_k=top_k
        )
        
        self.add_to_history(question, result['answer'])
        
        return result
    
    def clear_history(self):
        self.conversation_history = []
