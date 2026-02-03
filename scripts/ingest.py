import sys
from pathlib import Path
import argparse

sys.path.append(str(Path(__file__).parent.parent))

from src.pipeline import RAGPipeline, save_processed_data
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, PINECONE_INDEX_NAME


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into RAG system")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Input directory containing documents"
    )
    parser.add_argument(
        "--index-name",
        type=str,
        default=PINECONE_INDEX_NAME,
        help="Pinecone index name"
    )
    parser.add_argument(
        "--chunking-strategy",
        choices=["legal", "semantic", "recursive"],
        default="legal",
        help="Chunking strategy to use"
    )
    parser.add_argument(
        "--create-index",
        action="store_true",
        help="Create new Pinecone index"
    )
    parser.add_argument(
        "--save-processed",
        action="store_true",
        help="Save processed documents and chunks to disk"
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("LEGAL RESEARCH RAG - DOCUMENT INGESTION")
    print("=" * 80)
    print(f"Input directory: {args.input_dir}")
    print(f"Index name: {args.index_name}")
    print(f"Chunking strategy: {args.chunking_strategy}")
    print(f"Create new index: {args.create_index}")
    print("=" * 80)
    
    pipeline = RAGPipeline(
        index_name=args.index_name,
        chunking_strategy=args.chunking_strategy
    )
    
    print("\n[1/4] Initializing vector store...")
    pipeline.initialize_vector_store(create_new=args.create_index)
    
    print("\n[2/4] Processing documents...")
    documents = pipeline.process_documents(args.input_dir)
    
    if not documents:
        print("No documents found. Please add documents to the input directory.")
        return
    
    print(f"Processed {len(documents)} documents")
    
    print("\n[3/4] Chunking documents...")
    chunks = pipeline.chunk_documents(documents)
    print(f"Created {len(chunks)} chunks")
    
    print("\n[4/4] Indexing chunks to Pinecone...")
    pipeline.index_chunks(chunks)
    
    if args.save_processed:
        print("\nSaving processed data...")
        save_processed_data(documents, chunks, PROCESSED_DATA_DIR)
    
    print("\n" + "=" * 80)
    print("INGESTION COMPLETE")
    print("=" * 80)
    
    stats = pipeline.vector_store.get_stats()
    print(f"Total vectors in index: {stats.get('total_vector_count', 0)}")
    print(f"Index dimension: {stats.get('dimension', 0)}")
    
    print("\nYou can now run queries using:")
    print("  python scripts/query.py")
    print("\nOr start the web interface:")
    print("  streamlit run frontend/streamlit_app.py")
    print("  python frontend/api.py")


if __name__ == "__main__":
    main()
