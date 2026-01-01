import streamlit as st
import os
import sys
import pandas as pd
# Add root to path so we can import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config.settings import settings
from src.embeddings.gemma_client import GemmaEmbeddingClient
from src.storage.mongo_store import MongoVectorStore
from src.ingestion.loader import DocumentLoader
from src.ingestion.chunker import DocumentChunker
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.bm25_search import BM25Retriever
from src.generation.generator import RAGGenerator
from src.evaluation.evaluator import RAGEvaluator

# Page setup
st.set_page_config(page_title="RAG Evaluation Pipeline", layout="wide")

# Sidebar - Configuration
st.sidebar.title("Configuration")
k_retrieval = st.sidebar.slider("Number of docs to retrieve (k)", 1, 20, 5)
chunk_size = st.sidebar.number_input("Chunk Size", value=512)
chunk_overlap = st.sidebar.number_input("Chunk Overlap", value=50)

# Initialize components (Cached)
@st.cache_resource
def get_components():
    # Embeddings
    embedding_client = GemmaEmbeddingClient()
    
    # Store
    vector_store = MongoVectorStore()
    
    # Ingestion utils
    loader = None # Initialized on demand
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    # Retriever
    # Note: BM25 requires documents to be indexed in memory if using local version.
    # For demo, we might need to load docs globally or just use vector store if empty.
    # In a real app, BM25 index would be built/loaded.
    bm25 = BM25Retriever() 
    # TODO: Load docs into BM25 if available or needed for demo
    
    hybrid_retriever = HybridRetriever(vector_store, embedding_client, bm25)
    
    # Generator
    generator = RAGGenerator(hybrid_retriever)
    
    # Evaluator
    evaluator = RAGEvaluator(generator)
    
    return embedding_client, vector_store, chunker, hybrid_retriever, generator, evaluator

embedding_client, vector_store, chunker, hybrid_retriever, generator, evaluator = get_components()

# Main Interface
st.title("RAG Pipeline with Evaluation")

tab1, tab2, tab3 = st.tabs(["Chat & Query", "Document Ingestion", "Evaluation & Metrics"])

with tab1:
    st.header("Ask a Question")
    query = st.text_input("Enter your query:")
    
    if st.button("Generate Answer") and query:
        with st.spinner("Generating..."):
            result = generator.generate_answer(query)
            
            st.markdown("### Answer")
            st.write(result["answer"])
            
            st.markdown("### Retrieved Contexts")
            for i, context in enumerate(result["contexts"]):
                with st.expander(f"Source {i+1} ({result['sources'][i]})"):
                    st.write(context)

with tab2:
    st.header("Ingest Documents")
    uploaded_files = st.file_uploader("Upload .txt or .md files", accept_multiple_files=True)
    
    if st.button("Ingest Uploaded"):
        if uploaded_files:
             with st.spinner(f"Ingesting {len(uploaded_files)} files..."):
                 raw_docs = []
                 for file in uploaded_files:
                     try:
                         # Read content
                         content = file.read().decode("utf-8")
                         raw_docs.append({
                             "text": content,
                             "metadata": {"source": file.name}
                         })
                     except Exception as e:
                         st.error(f"Error reading {file.name}: {e}")
                 
                 if raw_docs:
                     # Chunk
                     st.text("Chunking documents...")
                     chunked_docs = chunker.chunk_documents(raw_docs)
                     st.info(f"Created {len(chunked_docs)} chunks.")
                     
                     # Embed
                     st.text("Embedding chunks (this may take a moment)...")
                     texts = [doc["text"] for doc in chunked_docs]
                     # Titles optional, defaulting to None to avoid complexity/errors
                     embeddings = embedding_client.embed_documents(texts)
                     
                     # Assign embeddings
                     for doc, emb in zip(chunked_docs, embeddings):
                         doc["embedding"] = emb
                         
                     # Store
                     st.text("Storing in MongoDB...")
                     vector_store.add_documents(chunked_docs)
                     
                     st.success(f"Successfully ingested {len(chunked_docs)} chunks from {len(raw_docs)} files!")
        else:
            st.warning("Please upload files.")

with tab3:
    st.header("Evaluation")
    
    st.subheader("Run Evaluation on Sample Dataset")
    # Sample data editor
    sample_data = [
        {"question": "What is RAG?", "ground_truth": "Retrieval Augmented Generation...", "relevant_doc_ids": []},
        {"question": "How does vector search work?", "ground_truth": "It uses embeddings...", "relevant_doc_ids": []}
    ]
    df = st.data_editor(pd.DataFrame(sample_data), num_rows="dynamic")
    
    if st.button("Run Evaluation"):
        dataset = df.to_dict('records')
        with st.spinner("Running evaluation..."):
            metrics = evaluator.evaluate_pipeline(dataset)
            st.success("Evaluation Complete!")
            st.json(metrics)
