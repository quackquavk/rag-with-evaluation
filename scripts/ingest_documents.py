import os
import sys
# Add root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ingestion.loader import DocumentLoader
from src.ingestion.chunker import DocumentChunker
from src.embeddings.gemma_client import GemmaEmbeddingClient
from src.storage.mongo_store import MongoVectorStore
from config.settings import settings
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    data_dir = "data/sample_docs"
    
    # 1. Load
    logger.info(f"Loading documents from {data_dir}...")
    loader = DocumentLoader(data_dir)
    raw_docs = loader.load()
    
    if not raw_docs:
        logger.warning("No documents found. Exiting.")
        return

    # 2. Chunk
    logger.info("Chunking documents...")
    chunker = DocumentChunker()
    chunked_docs = chunker.chunk_documents(raw_docs)
    logger.info(f"Generated {len(chunked_docs)} chunks.")

    # 3. Embed
    logger.info("Embedding documents...")
    client = GemmaEmbeddingClient()
    
    # Batch embedding (simple loop for demo, real separate batching logic inside client or here)
    texts = [doc["text"] for doc in chunked_docs]
    titles = [doc["metadata"].get("title") for doc in chunked_docs]
    
    # Assuming client handles batching or we do it here. 
    # Let's trust our client helper or do simple batching here to be safe.
    batch_size = 50
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        batch_titles = titles[i:i+batch_size]
        logger.info(f"Embedding batch {i//batch_size + 1}...")
        batch_embeddings = client.embed_documents(batch_texts, titles=batch_titles)
        embeddings.extend(batch_embeddings)
        
    # Attach embeddings
    for doc, emb in zip(chunked_docs, embeddings):
        doc["embedding"] = emb
        
    # 4. Store
    logger.info("Storing in MongoDB...")
    store = MongoVectorStore()
    store.add_documents(chunked_docs)
    logger.info("Ingestion complete.")

if __name__ == "__main__":
    main()
