import sys
from pathlib import Path
import argparse

sys.path.append(str(Path(__file__).parent.parent))

from src.pipeline import RAGPipeline
from src.config import PINECONE_INDEX_NAME, RETRIEVAL_TOP_K


def interactive_mode(pipeline: RAGPipeline):
    print("\n" + "=" * 80)
    print("LEGAL RESEARCH ASSISTANT - INTERACTIVE MODE")
    print("=" * 80)
    print("Type 'exit' to quit, 'compare' to compare documents")
    print("=" * 80 + "\n")
    
    while True:
        try:
            question = input("\nYour question: ").strip()
            
            if not question:
                continue
            
            if question.lower() == 'exit':
                print("Goodbye!")
                break
            
            if question.lower() == 'compare':
                print("\nDocument Comparison Mode")
                doc_ids_input = input("Enter document IDs (comma-separated): ").strip()
                doc_ids = [d.strip() for d in doc_ids_input.split(',') if d.strip()]
                
                if len(doc_ids) < 2:
                    print("Please provide at least 2 document IDs")
                    continue
                
                comparison_question = input("Comparison question: ").strip()
                
                if not comparison_question:
                    print("Please provide a comparison question")
                    continue
                
                print("\nAnalyzing documents...")
                result = pipeline.compare_documents(
                    question=comparison_question,
                    doc_ids=doc_ids,
                    top_k_per_doc=3
                )
                
                print("\n" + "=" * 80)
                print("COMPARISON ANALYSIS")
                print("=" * 80)
                print(result['answer'])
                
                print("\n" + "-" * 80)
                print("SOURCES BY DOCUMENT")
                print("-" * 80)
                
                for doc_id, sources in result['sources_by_document'].items():
                    print(f"\nDocument: {doc_id}")
                    for i, source in enumerate(sources, 1):
                        print(f"  Source {i}: {source['metadata'].get('filename', 'Unknown')}")
                        print(f"  Score: {source.get('score', 0):.4f}")
                
                continue
            
            print("\nSearching legal documents...")
            result = pipeline.query(question, top_k=RETRIEVAL_TOP_K)
            
            print("\n" + "=" * 80)
            print("ANSWER")
            print("=" * 80)
            print(result['answer'])
            
            print("\n" + "-" * 80)
            print("SOURCES")
            print("-" * 80)
            
            for source in result.get('sources', []):
                print(f"\n[Source {source['source_number']}]")
                print(f"File: {source['filename']}")
                print(f"Document ID: {source['doc_id']}")
                print(f"Chunk: {source['chunk_index']}")
                print(f"Relevance Score: {source['score']:.4f}")
                if 'rerank_score' in source:
                    print(f"Rerank Score: {source['rerank_score']:.4f}")
                print(f"Preview: {source['text_preview'][:200]}...")
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


def single_query_mode(pipeline: RAGPipeline, question: str, top_k: int):
    print("\nSearching legal documents...")
    result = pipeline.query(question, top_k=top_k)
    
    print("\n" + "=" * 80)
    print("QUESTION")
    print("=" * 80)
    print(question)
    
    print("\n" + "=" * 80)
    print("ANSWER")
    print("=" * 80)
    print(result['answer'])
    
    print("\n" + "-" * 80)
    print(f"SOURCES ({len(result.get('sources', []))} retrieved)")
    print("-" * 80)
    
    for source in result.get('sources', []):
        print(f"\n[Source {source['source_number']}]")
        print(f"File: {source['filename']}")
        print(f"Document ID: {source['doc_id']}")
        print(f"Chunk: {source['chunk_index']}")
        print(f"Score: {source['score']:.4f}")
        print(f"Preview: {source['text_preview'][:150]}...")


def main():
    parser = argparse.ArgumentParser(description="Query the legal research system")
    parser.add_argument(
        "--index-name",
        type=str,
        default=PINECONE_INDEX_NAME,
        help="Pinecone index name"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Question to ask (if not provided, enters interactive mode)"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=RETRIEVAL_TOP_K,
        help="Number of documents to retrieve"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enter interactive mode"
    )
    
    args = parser.parse_args()
    
    print("Initializing RAG pipeline...")
    pipeline = RAGPipeline(index_name=args.index_name)
    pipeline.setup_for_querying()
    print("Pipeline ready!\n")
    
    if args.interactive or not args.question:
        interactive_mode(pipeline)
    else:
        single_query_mode(pipeline, args.question, args.top_k)


if __name__ == "__main__":
    main()
