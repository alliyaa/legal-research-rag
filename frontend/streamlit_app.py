import streamlit as st
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.pipeline import RAGPipeline
from src.rag.retrieval import CitationTracker
from src.evaluation.metrics import RAGEvaluator
import json

st.set_page_config(
    page_title="Legal Research Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def initialize_pipeline(index_name: str):
    pipeline = RAGPipeline(index_name=index_name)
    pipeline.setup_for_querying()
    return pipeline


@st.cache_resource
def get_evaluator():
    return RAGEvaluator()


def highlight_citations(text: str, sources: list) -> str:
    import re
    
    for i, source in enumerate(sources, 1):
        pattern = f"\\[Source {i}\\]"
        replacement = f'<span style="background-color: #fff3cd; padding: 2px 4px; border-radius: 3px;">[Source {i}]</span>'
        text = re.sub(pattern, replacement, text)
    
    return text


def display_source(source: dict, index: int):
    with st.expander(f"📄 Source {index}: {source['filename']}", expanded=False):
        st.write(f"**Document ID:** {source['doc_id']}")
        st.write(f"**Chunk:** {source['chunk_index']}")
        st.write(f"**Relevance Score:** {source['score']:.4f}")
        
        if 'rerank_score' in source:
            st.write(f"**Rerank Score:** {source['rerank_score']:.4f}")
        
        st.markdown("**Text Preview:**")
        st.info(source['text_preview'])


def main():
    st.title("⚖️ Legal Research Assistant")
    st.markdown("*RAG-Powered Case Law and Legal Document Search*")
    
    st.sidebar.title("Settings")
    
    index_name = st.sidebar.text_input(
        "Pinecone Index Name",
        value="legal-research",
        help="Name of your Pinecone index"
    )
    
    top_k = st.sidebar.slider(
        "Number of Sources",
        min_value=1,
        max_value=10,
        value=5,
        help="Number of document chunks to retrieve"
    )
    
    show_evaluation = st.sidebar.checkbox(
        "Show Evaluation Metrics",
        value=False,
        help="Display answer quality metrics"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "This system uses Retrieval-Augmented Generation (RAG) to search "
        "legal documents and provide cited answers to your questions."
    )
    
    try:
        pipeline = initialize_pipeline(index_name)
        
        tab1, tab2, tab3 = st.tabs(["💬 Ask Questions", "📊 Compare Documents", "📈 Analytics"])
        
        with tab1:
            st.header("Ask Legal Questions")
            
            question = st.text_area(
                "Enter your question:",
                height=100,
                placeholder="e.g., What are the key holdings in Miranda v. Arizona?"
            )
            
            col1, col2 = st.columns([1, 5])
            with col1:
                ask_button = st.button("🔍 Search", type="primary")
            with col2:
                clear_button = st.button("🗑️ Clear")
            
            if clear_button:
                st.session_state.clear()
                st.rerun()
            
            if ask_button and question:
                with st.spinner("Searching legal documents..."):
                    result = pipeline.query(question, top_k=top_k)
                
                st.markdown("### Answer")
                
                answer_html = highlight_citations(
                    result['answer'],
                    result.get('sources', [])
                )
                st.markdown(answer_html, unsafe_allow_html=True)
                
                st.markdown("---")
                st.markdown("### Sources")
                
                for i, source in enumerate(result.get('sources', []), 1):
                    display_source(source, i)
                
                if show_evaluation:
                    st.markdown("---")
                    st.markdown("### Evaluation Metrics")
                    
                    with st.spinner("Evaluating answer quality..."):
                        evaluator = get_evaluator()
                        
                        retrieved_contexts = [
                            s['text_preview'] for s in result.get('sources', [])
                        ]
                        
                        eval_results = evaluator.evaluate_full(
                            question=question,
                            answer=result['answer'],
                            retrieved_contexts=retrieved_contexts,
                            sources=result.get('sources', [])
                        )
                        
                        cols = st.columns(4)
                        
                        metrics = [
                            ('Answer Relevance', 'answer_relevance'),
                            ('Faithfulness', 'faithfulness'),
                            ('Citation Accuracy', 'citation_accuracy'),
                            ('Hallucination Check', 'hallucination')
                        ]
                        
                        for col, (name, key) in zip(cols, metrics):
                            if key in eval_results:
                                score = eval_results[key].score
                                col.metric(name, f"{score:.2%}")
                
                st.session_state['last_result'] = result
        
        with tab2:
            st.header("Compare Documents")
            
            st.info("Enter document IDs to compare (one per line)")
            
            doc_ids_text = st.text_area(
                "Document IDs:",
                height=100,
                placeholder="doc_id_1\ndoc_id_2"
            )
            
            comparison_question = st.text_area(
                "Comparison question:",
                height=100,
                placeholder="e.g., Compare the patent claims in these cases"
            )
            
            if st.button("📊 Compare", type="primary"):
                doc_ids = [d.strip() for d in doc_ids_text.split('\n') if d.strip()]
                
                if len(doc_ids) < 2:
                    st.error("Please provide at least 2 document IDs")
                elif not comparison_question:
                    st.error("Please enter a comparison question")
                else:
                    with st.spinner("Comparing documents..."):
                        result = pipeline.compare_documents(
                            question=comparison_question,
                            doc_ids=doc_ids,
                            top_k_per_doc=3
                        )
                    
                    st.markdown("### Comparison Analysis")
                    st.markdown(result['answer'])
                    
                    st.markdown("---")
                    st.markdown("### Sources by Document")
                    
                    for doc_id, sources in result['sources_by_document'].items():
                        st.markdown(f"#### Document: {doc_id}")
                        for i, source in enumerate(sources, 1):
                            display_source(source, i)
        
        with tab3:
            st.header("System Analytics")
            
            if 'vector_store' in dir(pipeline) and pipeline.vector_store:
                stats = pipeline.vector_store.get_stats()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Total Vectors", stats.get('total_vector_count', 0))
                
                with col2:
                    st.metric("Dimensions", stats.get('dimension', 0))
                
                if 'namespaces' in stats:
                    st.markdown("### Namespaces")
                    st.json(stats['namespaces'])
            
            if 'last_result' in st.session_state:
                st.markdown("### Last Query Statistics")
                result = st.session_state['last_result']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Sources Retrieved", len(result.get('sources', [])))
                
                with col2:
                    if result.get('sources'):
                        avg_score = sum(s['score'] for s in result['sources']) / len(result['sources'])
                        st.metric("Average Relevance", f"{avg_score:.4f}")
    
    except Exception as e:
        st.error(f"Error initializing system: {str(e)}")
        st.info("Please ensure your Pinecone index exists and API keys are configured in .env file")


if __name__ == "__main__":
    main()
