from typing import List, Dict, Optional
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from langchain_openai import ChatOpenAI
import random


@dataclass
class BenchmarkQuestion:
    question: str
    ground_truth: str
    doc_ids: List[str]
    category: str
    difficulty: str
    metadata: Dict
    
    def to_dict(self):
        return asdict(self)


class BenchmarkCreator:
    def __init__(self, model: str = "gpt-4-turbo-preview"):
        self.llm = ChatOpenAI(model=model, temperature=0.7)
    
    def generate_questions_from_document(
        self,
        document_text: str,
        doc_id: str,
        num_questions: int = 5,
        categories: Optional[List[str]] = None
    ) -> List[BenchmarkQuestion]:
        if categories is None:
            categories = ["factual", "analytical", "comparative"]
        
        questions = []
        
        for category in categories:
            prompt = self._create_question_generation_prompt(
                document_text,
                category,
                num_questions // len(categories)
            )
            
            response = self.llm.invoke(prompt)
            
            try:
                generated = json.loads(response.content)
                
                for item in generated.get('questions', []):
                    questions.append(BenchmarkQuestion(
                        question=item['question'],
                        ground_truth=item['answer'],
                        doc_ids=[doc_id],
                        category=category,
                        difficulty=item.get('difficulty', 'medium'),
                        metadata={
                            'source_doc': doc_id,
                            'generated': True
                        }
                    ))
            except:
                continue
        
        return questions
    
    def _create_question_generation_prompt(
        self,
        document_text: str,
        category: str,
        num_questions: int
    ) -> str:
        prompt = f"""Based on the following legal document, generate {num_questions} {category} questions with answers.

Document:
{document_text[:3000]}

Generate questions that:
- For "factual": ask about specific facts, dates, parties, or provisions
- For "analytical": require interpretation or analysis of legal principles
- For "comparative": involve comparing different sections or concepts

Provide your response as JSON:
{{
  "questions": [
    {{
      "question": "question text",
      "answer": "detailed answer",
      "difficulty": "easy/medium/hard"
    }}
  ]
}}

JSON:"""
        
        return prompt
    
    def create_multi_document_questions(
        self,
        documents: Dict[str, str],
        num_questions: int = 10
    ) -> List[BenchmarkQuestion]:
        doc_ids = list(documents.keys())
        questions = []
        
        for _ in range(num_questions):
            selected_docs = random.sample(doc_ids, min(2, len(doc_ids)))
            
            doc_texts = [documents[doc_id][:1500] for doc_id in selected_docs]
            combined_text = "\n\n---\n\n".join(doc_texts)
            
            prompt = f"""Compare the following legal documents and generate a comparative question with answer.

Documents:
{combined_text}

Generate a question that requires comparing these documents. Provide as JSON:
{{
  "question": "comparative question",
  "answer": "detailed comparative answer",
  "difficulty": "easy/medium/hard"
}}

JSON:"""
            
            try:
                response = self.llm.invoke(prompt)
                result = json.loads(response.content)
                
                questions.append(BenchmarkQuestion(
                    question=result['question'],
                    ground_truth=result['answer'],
                    doc_ids=selected_docs,
                    category='comparative',
                    difficulty=result.get('difficulty', 'medium'),
                    metadata={
                        'source_docs': selected_docs,
                        'generated': True
                    }
                ))
            except:
                continue
        
        return questions
    
    def save_benchmark(self, questions: List[BenchmarkQuestion], filepath: Path):
        data = {
            'questions': [q.to_dict() for q in questions],
            'num_questions': len(questions),
            'categories': list(set(q.category for q in questions))
        }
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Saved benchmark with {len(questions)} questions to {filepath}")
    
    def load_benchmark(self, filepath: Path) -> List[BenchmarkQuestion]:
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        questions = [
            BenchmarkQuestion(**q) for q in data['questions']
        ]
        
        return questions


class BenchmarkRunner:
    def __init__(self, qa_chain, evaluator):
        self.qa_chain = qa_chain
        self.evaluator = evaluator
    
    def run_benchmark(
        self,
        benchmark_questions: List[BenchmarkQuestion],
        top_k: int = 5
    ) -> List[Dict]:
        results = []
        
        for i, bench_q in enumerate(benchmark_questions):
            print(f"Running question {i+1}/{len(benchmark_questions)}")
            
            qa_result = self.qa_chain.answer(
                question=bench_q.question,
                top_k=top_k,
                return_sources=True
            )
            
            retrieved_contexts = [
                source['text_preview'] for source in qa_result.get('sources', [])
            ]
            
            eval_results = self.evaluator.evaluate_full(
                question=bench_q.question,
                answer=qa_result['answer'],
                retrieved_contexts=retrieved_contexts,
                sources=qa_result.get('sources', []),
                ground_truth=bench_q.ground_truth
            )
            
            result = {
                'question': bench_q.question,
                'category': bench_q.category,
                'difficulty': bench_q.difficulty,
                'generated_answer': qa_result['answer'],
                'ground_truth': bench_q.ground_truth,
                'evaluation_scores': {
                    name: eval_result.score
                    for name, eval_result in eval_results.items()
                },
                'num_sources_retrieved': len(qa_result.get('sources', []))
            }
            
            results.append(result)
        
        return results
    
    def analyze_results(self, results: List[Dict]) -> Dict:
        import pandas as pd
        
        df = pd.DataFrame(results)
        
        score_columns = []
        for col in df.columns:
            if col == 'evaluation_scores':
                eval_scores = pd.json_normalize(df['evaluation_scores'])
                df = pd.concat([df, eval_scores], axis=1)
                score_columns.extend(eval_scores.columns)
        
        analysis = {
            'overall': {},
            'by_category': {},
            'by_difficulty': {}
        }
        
        for score_col in score_columns:
            if score_col in df.columns:
                analysis['overall'][score_col] = {
                    'mean': float(df[score_col].mean()),
                    'std': float(df[score_col].std()),
                    'min': float(df[score_col].min()),
                    'max': float(df[score_col].max())
                }
        
        if 'category' in df.columns:
            for category in df['category'].unique():
                category_df = df[df['category'] == category]
                analysis['by_category'][category] = {}
                
                for score_col in score_columns:
                    if score_col in category_df.columns:
                        analysis['by_category'][category][score_col] = float(
                            category_df[score_col].mean()
                        )
        
        if 'difficulty' in df.columns:
            for difficulty in df['difficulty'].unique():
                difficulty_df = df[df['difficulty'] == difficulty]
                analysis['by_difficulty'][difficulty] = {}
                
                for score_col in score_columns:
                    if score_col in difficulty_df.columns:
                        analysis['by_difficulty'][difficulty][score_col] = float(
                            difficulty_df[score_col].mean()
                        )
        
        return analysis
    
    def save_results(self, results: List[Dict], analysis: Dict, filepath: Path):
        output = {
            'results': results,
            'analysis': analysis,
            'num_questions': len(results)
        }
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"Saved benchmark results to {filepath}")
