from typing import List, Dict, Any, Optional
from src.storage.mongo_store import MongoVectorStore
from src.embeddings.gemma_client import GemmaEmbeddingClient
from src.retrieval.bm25_search import BM25Retriever # Optional fallback
import logging

logger = logging.getLogger(__name__)

class HybridRetriever:
    """
    Combines Vector Search and Keyword Search (BM25).
    """
    
    def __init__(
        self, 
        vector_store: MongoVectorStore, 
        embedding_client: GemmaEmbeddingClient,
        bm25_retriever: BM25Retriever = None
    ):
        self.vector_store = vector_store
        self.embedding_client = embedding_client
        self.bm25_retriever = bm25_retriever
        
    def _rrf_fusion(
        self, 
        list1: List[Dict[str, Any]], 
        list2: List[Dict[str, Any]], 
        k: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion.
        Items in the list inputs are expected to have some unique identifier, 
        e.g., '_id' (from Mongo) or 'text' hash.
        """
        rrf_map = {}
        
        # Helper to process a list
        def process_list(doc_list):
            for rank, doc in enumerate(doc_list):
                # Use _id if available, else use text content as key (less reliable)
                doc_id = str(doc.get("_id", hash(doc.get("text", ""))))
                if doc_id not in rrf_map:
                    rrf_map[doc_id] = {"doc": doc, "score": 0.0}
                
                rrf_map[doc_id]["score"] += 1.0 / (k + rank + 1)
                
        process_list(list1)
        process_list(list2)
        
        # Sort by score desc
        sorted_results = sorted(rrf_map.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in sorted_results]

    def search(
        self, 
        query: str, 
        k: int = 5,
        target_k: int = 10 # Retrieve more for fusion
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search.
        """
        # 1. Vector Search
        query_vec = self.embedding_client.embed_query(query)
        vector_results = self.vector_store.vector_search(query_vec, k=target_k)
        
        # 2. Keyword Search
        # Try Atlas Search first
        try:
            keyword_results = self.vector_store.keyword_search(query, k=target_k)
            # If Atlas Search returns empty (maybe no index?), fallback to BM25 if provided
            if not keyword_results and self.bm25_retriever:
                keyword_results = self.bm25_retriever.search(query, k=target_k)
        except Exception as e:
            logger.warning(f"Keyword search failed: {e}. Falling back to BM25 if available.")
            keyword_results = []
            if self.bm25_retriever:
                keyword_results = self.bm25_retriever.search(query, k=target_k)
                
        # 3. Fusion
        if not keyword_results:
            return vector_results[:k]
            
        fused_results = self._rrf_fusion(vector_results, keyword_results)
        return fused_results[:k]
