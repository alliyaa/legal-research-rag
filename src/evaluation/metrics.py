from typing import List, Dict, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
import json
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class EvaluationResult:
    metric_name: str
    score: float
    details: Dict
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self):
        return asdict(self)


class AnswerRelevanceEvaluator:
    def __init__(self, embeddings_model: str = "text-embedding-3-large"):
        self.embeddings = OpenAIEmbeddings(model=embeddings_model)
    
    def evaluate(self, question: str, answer: str) -> EvaluationResult:
        question_embedding = np.array(self.embeddings.embed_query(question)).reshape(1, -1)
        answer_embedding = np.array(self.embeddings.embed_query(answer)).reshape(1, -1)
        
        similarity = cosine_similarity(question_embedding, answer_embedding)[0][0]
        
        return EvaluationResult(
            metric_name="answer_relevance",
            score=float(similarity),
            details={
                'question': question,
                'answer_length': len(answer),
                'similarity_score': float(similarity)
            }
        )


class FaithfulnessEvaluator:
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.llm = ChatOpenAI(model=model, temperature=0)
    
    def evaluate(self, answer: str, context: str) -> EvaluationResult:
        prompt = f"""Given the following context and answer, evaluate if the answer is faithful to the context.
An answer is faithful if all claims in the answer can be verified from the context.

Context:
{context}

Answer:
{answer}

Evaluate the faithfulness on a scale of 0-1 where:
- 1.0 means completely faithful (all claims supported by context)
- 0.5 means partially faithful (some claims supported)
- 0.0 means not faithful (claims contradict or not in context)

Provide your evaluation as a JSON object with:
- "score": float between 0-1
- "reasoning": brief explanation
- "unsupported_claims": list of claims not supported by context

JSON:"""

        response = self.llm.invoke(prompt)
        
        try:
            result = json.loads(response.content)
            score = result.get('score', 0.5)
            reasoning = result.get('reasoning', '')
            unsupported = result.get('unsupported_claims', [])
        except:
            score = 0.5
            reasoning = "Failed to parse evaluation"
            unsupported = []
        
        return EvaluationResult(
            metric_name="faithfulness",
            score=float(score),
            details={
                'reasoning': reasoning,
                'unsupported_claims': unsupported,
                'answer_length': len(answer),
                'context_length': len(context)
            }
        )


class ContextPrecisionEvaluator:
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.llm = ChatOpenAI(model=model, temperature=0)
    
    def evaluate(self, question: str, retrieved_contexts: List[str]) -> EvaluationResult:
        relevant_count = 0
        relevance_scores = []
        
        for i, context in enumerate(retrieved_contexts):
            prompt = f"""Question: {question}

Retrieved Context: {context}

Is this context relevant for answering the question?
Answer with only "yes" or "no"."""

            response = self.llm.invoke(prompt)
            is_relevant = response.content.strip().lower() == "yes"
            
            if is_relevant:
                relevant_count += 1
                relevance_scores.append(1.0)
            else:
                relevance_scores.append(0.0)
        
        precision = relevant_count / len(retrieved_contexts) if retrieved_contexts else 0
        
        return EvaluationResult(
            metric_name="context_precision",
            score=precision,
            details={
                'relevant_contexts': relevant_count,
                'total_contexts': len(retrieved_contexts),
                'relevance_scores': relevance_scores
            }
        )


class ContextRecallEvaluator:
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.llm = ChatOpenAI(model=model, temperature=0)
    
    def evaluate(self, ground_truth: str, retrieved_contexts: List[str]) -> EvaluationResult:
        combined_context = "\n\n".join(retrieved_contexts)
        
        prompt = f"""Ground Truth Answer: {ground_truth}

Retrieved Contexts: {combined_context}

What percentage of information in the ground truth can be found in the retrieved contexts?
Provide a score between 0-1 where:
- 1.0 means all information is present
- 0.5 means half is present
- 0.0 means none is present

Respond with only a number between 0-1."""

        response = self.llm.invoke(prompt)
        
        try:
            score = float(response.content.strip())
            score = max(0.0, min(1.0, score))
        except:
            score = 0.5
        
        return EvaluationResult(
            metric_name="context_recall",
            score=score,
            details={
                'ground_truth_length': len(ground_truth),
                'num_contexts': len(retrieved_contexts),
                'combined_context_length': len(combined_context)
            }
        )


class HallucinationDetector:
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.llm = ChatOpenAI(model=model, temperature=0)
    
    def detect(self, answer: str, context: str) -> EvaluationResult:
        prompt = f"""Context: {context}

Answer: {answer}

Identify any hallucinations in the answer. A hallucination is information that:
1. Is not present in the context
2. Cannot be reasonably inferred from the context
3. Contradicts the context

Provide your analysis as JSON with:
- "has_hallucination": boolean
- "hallucination_score": float 0-1 (0=no hallucination, 1=severe hallucination)
- "hallucinated_statements": list of specific hallucinated statements
- "explanation": brief explanation

JSON:"""

        response = self.llm.invoke(prompt)
        
        try:
            result = json.loads(response.content)
            has_hallucination = result.get('has_hallucination', False)
            score = result.get('hallucination_score', 0.0)
            statements = result.get('hallucinated_statements', [])
            explanation = result.get('explanation', '')
        except:
            has_hallucination = False
            score = 0.0
            statements = []
            explanation = "Failed to parse detection"
        
        return EvaluationResult(
            metric_name="hallucination_detection",
            score=1.0 - float(score),
            details={
                'has_hallucination': has_hallucination,
                'hallucination_score': float(score),
                'hallucinated_statements': statements,
                'explanation': explanation
            }
        )


class CitationAccuracyEvaluator:
    def __init__(self):
        pass
    
    def evaluate(self, answer: str, sources: List[Dict]) -> EvaluationResult:
        import re
        
        citation_pattern = r'\[Source (\d+)\]'
        citations = re.findall(citation_pattern, answer)
        
        unique_citations = set(int(c) for c in citations)
        total_citations = len(citations)
        
        valid_citations = sum(1 for c in unique_citations if 1 <= c <= len(sources))
        
        accuracy = valid_citations / len(unique_citations) if unique_citations else 0
        coverage = len(unique_citations) / len(sources) if sources else 0
        
        return EvaluationResult(
            metric_name="citation_accuracy",
            score=accuracy,
            details={
                'total_citations': total_citations,
                'unique_citations': len(unique_citations),
                'valid_citations': valid_citations,
                'source_coverage': coverage,
                'total_sources': len(sources)
            }
        )


class RAGEvaluator:
    def __init__(self):
        self.answer_relevance = AnswerRelevanceEvaluator()
        self.faithfulness = FaithfulnessEvaluator()
        self.context_precision = ContextPrecisionEvaluator()
        self.context_recall = ContextRecallEvaluator()
        self.hallucination = HallucinationDetector()
        self.citation_accuracy = CitationAccuracyEvaluator()
    
    def evaluate_full(
        self,
        question: str,
        answer: str,
        retrieved_contexts: List[str],
        sources: List[Dict],
        ground_truth: Optional[str] = None
    ) -> Dict[str, EvaluationResult]:
        results = {}
        
        combined_context = "\n\n".join(retrieved_contexts)
        
        results['answer_relevance'] = self.answer_relevance.evaluate(question, answer)
        results['faithfulness'] = self.faithfulness.evaluate(answer, combined_context)
        results['context_precision'] = self.context_precision.evaluate(question, retrieved_contexts)
        results['hallucination'] = self.hallucination.detect(answer, combined_context)
        results['citation_accuracy'] = self.citation_accuracy.evaluate(answer, sources)
        
        if ground_truth:
            results['context_recall'] = self.context_recall.evaluate(ground_truth, retrieved_contexts)
        
        return results
    
    def aggregate_scores(self, results: Dict[str, EvaluationResult]) -> Dict:
        scores = {name: result.score for name, result in results.items()}
        
        avg_score = np.mean(list(scores.values()))
        
        return {
            'individual_scores': scores,
            'average_score': avg_score,
            'timestamp': datetime.now().isoformat()
        }
    
    def save_results(self, results: Dict, filepath: str):
        serializable_results = {
            name: result.to_dict() for name, result in results.items()
        }
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Evaluation results saved to {filepath}")
