import pytest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.data.processor import DocumentProcessor
from src.data.chunking import RecursiveChunker, LegalChunker, SemanticChunker


class TestDocumentProcessor:
    def test_clean_text(self):
        processor = DocumentProcessor()
        
        text = "This  is   a    test.\n\n\n\nWith multiple    spaces."
        cleaned = processor.clean_text(text)
        
        assert "  " not in cleaned
        assert "\n\n\n" not in cleaned
    
    def test_generate_doc_id(self):
        processor = DocumentProcessor()
        
        filepath1 = Path("/path/to/file.pdf")
        filepath2 = Path("/path/to/file.pdf")
        filepath3 = Path("/different/path.pdf")
        
        id1 = processor.generate_doc_id(filepath1)
        id2 = processor.generate_doc_id(filepath2)
        id3 = processor.generate_doc_id(filepath3)
        
        assert id1 == id2
        assert id1 != id3
        assert len(id1) == 32


class TestChunking:
    def test_recursive_chunker(self):
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
        
        text = "This is a test. " * 50
        metadata = {"test": "value"}
        doc_id = "test_doc"
        
        chunks = chunker.chunk(text, metadata, doc_id)
        
        assert len(chunks) > 1
        assert all(chunk.doc_id == doc_id for chunk in chunks)
        assert all(chunk.chunk_index == i for i, chunk in enumerate(chunks))
    
    def test_legal_chunker(self):
        chunker = LegalChunker(chunk_size=200, chunk_overlap=50)
        
        text = """I. Introduction
This is the introduction section.

II. Main Content
This is the main content section with important information.

III. Conclusion
This is the conclusion section."""
        
        chunks = chunker.chunk(text, {}, "legal_doc")
        
        assert len(chunks) >= 1
        assert all(hasattr(chunk, 'content') for chunk in chunks)
    
    def test_semantic_chunker(self):
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=20)
        
        text = """First paragraph with some content.

Second paragraph with more content.

Third paragraph with additional information."""
        
        chunks = chunker.chunk(text, {}, "semantic_doc")
        
        assert len(chunks) >= 1


class TestRetrieval:
    @pytest.fixture
    def mock_vector_store(self):
        class MockVectorStore:
            def query(self, query_text, top_k, namespace="", filter_dict=None):
                return [
                    {
                        'id': f'chunk_{i}',
                        'score': 0.9 - (i * 0.1),
                        'metadata': {
                            'text': f'Sample text {i}',
                            'doc_id': 'doc1',
                            'chunk_index': i
                        }
                    }
                    for i in range(top_k)
                ]
        
        return MockVectorStore()
    
    def test_retrieval_basic(self, mock_vector_store):
        from src.rag.retrieval import Retriever
        
        retriever = Retriever(mock_vector_store, rerank=False)
        results = retriever.retrieve("test query", top_k=3)
        
        assert len(results) == 3
        assert all('score' in r for r in results)
        assert results[0]['score'] >= results[1]['score']


class TestEvaluation:
    def test_answer_relevance(self):
        from src.evaluation.metrics import AnswerRelevanceEvaluator
        
        evaluator = AnswerRelevanceEvaluator()
        
        question = "What is the capital of France?"
        answer = "Paris is the capital of France."
        
        result = evaluator.evaluate(question, answer)
        
        assert result.metric_name == "answer_relevance"
        assert 0 <= result.score <= 1
        assert 'similarity_score' in result.details
    
    def test_citation_accuracy(self):
        from src.evaluation.metrics import CitationAccuracyEvaluator
        
        evaluator = CitationAccuracyEvaluator()
        
        answer = "According to [Source 1], this is true. [Source 2] confirms this."
        sources = [
            {'source_number': 1, 'filename': 'doc1.pdf'},
            {'source_number': 2, 'filename': 'doc2.pdf'}
        ]
        
        result = evaluator.evaluate(answer, sources)
        
        assert result.metric_name == "citation_accuracy"
        assert result.score == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
