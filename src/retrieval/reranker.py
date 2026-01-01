from typing import List, Dict, Any
from config.settings import settings
# import cohere

class Reranker:
    """
    Reranks documents using Cohere.
    """
    
    def __init__(self, api_key: str = settings.COHERE_API_KEY):
        self.api_key = api_key
        if api_key:
            import cohere
            self.client = cohere.Client(api_key)
        else:
            self.client = None
            
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
        if not self.client or not documents:
            return documents[:top_n]
            
        texts = [doc.get("text", "") for doc in documents]
        try:
            results = self.client.rerank(
                query=query,
                documents=texts,
                top_n=top_n,
                model='rerank-english-v2.0'
            )
            
            # Reconstruct list based on results
            reranked_docs = []
            for hit in results.results:
                original_doc = documents[hit.index]
                # Add score
                original_doc["rerank_score"] = hit.relevance_score
                reranked_docs.append(original_doc)
                
            return reranked_docs
        except Exception as e:
            # Fallback
            return documents[:top_n]
