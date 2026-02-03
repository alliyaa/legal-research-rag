import sys
from pathlib import Path
import argparse
import json

sys.path.append(str(Path(__file__).parent.parent))

from src.pipeline import RAGPipeline
from src.evaluation.metrics import RAGEvaluator
from src.evaluation.benchmark import BenchmarkCreator, BenchmarkRunner
from src.config import PINECONE_INDEX_NAME, PROCESSED_DATA_DIR


def run_single_evaluation(pipeline: RAGPipeline, question: str, ground_truth: str = None):
    evaluator = RAGEvaluator()
    
    print(f"Question: {question}")
    print("\nGenerating answer...")
    
    result = pipeline.query(question, top_k=5)
    
    print(f"\nAnswer: {result['answer'][:200]}...")
    print(f"\nRetrieved {len(result['sources'])} sources")
    
    print("\nEvaluating answer quality...")
    
    retrieved_contexts = [
        source['text_preview'] for source in result.get('sources', [])
    ]
    
    eval_results = evaluator.evaluate_full(
        question=question,
        answer=result['answer'],
        retrieved_contexts=retrieved_contexts,
        sources=result.get('sources', []),
        ground_truth=ground_truth
    )
    
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    
    for metric_name, eval_result in eval_results.items():
        print(f"\n{metric_name.upper()}")
        print(f"Score: {eval_result.score:.4f}")
        
        if eval_result.details:
            print("Details:")
            for key, value in eval_result.details.items():
                if isinstance(value, (int, float, str)):
                    print(f"  {key}: {value}")
    
    aggregate = evaluator.aggregate_scores(eval_results)
    print("\n" + "-" * 80)
    print(f"AVERAGE SCORE: {aggregate['average_score']:.4f}")
    print("-" * 80)
    
    return eval_results


def run_benchmark_evaluation(pipeline: RAGPipeline, benchmark_file: Path):
    evaluator = RAGEvaluator()
    
    print(f"Loading benchmark from {benchmark_file}")
    
    creator = BenchmarkCreator()
    questions = creator.load_benchmark(benchmark_file)
    
    print(f"Loaded {len(questions)} benchmark questions")
    
    runner = BenchmarkRunner(
        qa_chain=pipeline.qa_chain,
        evaluator=evaluator
    )
    
    print("\nRunning benchmark evaluation...")
    results = runner.run_benchmark(questions, top_k=5)
    
    print("\nAnalyzing results...")
    analysis = runner.analyze_results(results)
    
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)
    
    print("\nOVERALL PERFORMANCE:")
    for metric, stats in analysis['overall'].items():
        print(f"\n{metric}:")
        print(f"  Mean: {stats['mean']:.4f}")
        print(f"  Std:  {stats['std']:.4f}")
        print(f"  Min:  {stats['min']:.4f}")
        print(f"  Max:  {stats['max']:.4f}")
    
    if analysis['by_category']:
        print("\n" + "-" * 80)
        print("PERFORMANCE BY CATEGORY:")
        for category, metrics in analysis['by_category'].items():
            print(f"\n{category.upper()}:")
            for metric, score in metrics.items():
                print(f"  {metric}: {score:.4f}")
    
    if analysis['by_difficulty']:
        print("\n" + "-" * 80)
        print("PERFORMANCE BY DIFFICULTY:")
        for difficulty, metrics in analysis['by_difficulty'].items():
            print(f"\n{difficulty.upper()}:")
            for metric, score in metrics.items():
                print(f"  {metric}: {score:.4f}")
    
    output_file = PROCESSED_DATA_DIR / "benchmark_results.json"
    runner.save_results(results, analysis, output_file)
    print(f"\nResults saved to {output_file}")
    
    return results, analysis


def create_benchmark_dataset(pipeline: RAGPipeline, num_questions: int):
    creator = BenchmarkCreator()
    
    print("Loading processed documents...")
    docs_file = PROCESSED_DATA_DIR / "documents.json"
    
    if not docs_file.exists():
        print(f"Documents file not found: {docs_file}")
        print("Please run ingestion first: python scripts/ingest.py --save-processed")
        return
    
    with open(docs_file, 'r') as f:
        docs_data = json.load(f)
    
    print(f"Loaded {len(docs_data)} documents")
    
    print("\nGenerating benchmark questions...")
    
    all_questions = []
    
    for i, doc in enumerate(docs_data[:min(10, len(docs_data))]):
        print(f"Processing document {i+1}/{min(10, len(docs_data))}")
        
        questions = creator.generate_questions_from_document(
            document_text=doc['content'],
            doc_id=doc['doc_id'],
            num_questions=num_questions // 10
        )
        
        all_questions.extend(questions)
    
    print(f"\nGenerated {len(all_questions)} questions")
    
    output_file = PROCESSED_DATA_DIR / "benchmark.json"
    creator.save_benchmark(all_questions, output_file)
    
    print(f"Benchmark saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG system performance")
    parser.add_argument(
        "--mode",
        choices=["single", "benchmark", "create-benchmark"],
        default="single",
        help="Evaluation mode"
    )
    parser.add_argument(
        "--index-name",
        type=str,
        default=PINECONE_INDEX_NAME,
        help="Pinecone index name"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Question for single evaluation"
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        help="Ground truth answer for single evaluation"
    )
    parser.add_argument(
        "--benchmark-file",
        type=Path,
        default=PROCESSED_DATA_DIR / "benchmark.json",
        help="Path to benchmark file"
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=50,
        help="Number of questions to generate for benchmark"
    )
    
    args = parser.parse_args()
    
    print("Initializing RAG pipeline...")
    pipeline = RAGPipeline(index_name=args.index_name)
    pipeline.setup_for_querying()
    print("Pipeline ready!\n")
    
    if args.mode == "single":
        if not args.question:
            print("Please provide a question with --question")
            return
        
        run_single_evaluation(pipeline, args.question, args.ground_truth)
    
    elif args.mode == "benchmark":
        if not args.benchmark_file.exists():
            print(f"Benchmark file not found: {args.benchmark_file}")
            print("Create one with: python scripts/evaluate.py --mode create-benchmark")
            return
        
        run_benchmark_evaluation(pipeline, args.benchmark_file)
    
    elif args.mode == "create-benchmark":
        create_benchmark_dataset(pipeline, args.num_questions)


if __name__ == "__main__":
    main()
