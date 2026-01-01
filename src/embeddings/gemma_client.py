import requests
from typing import List, Optional, Union, Dict, Any
import time
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from src.utils.logger import setup_logger
from config.settings import settings

logger = setup_logger(__name__)

class GemmaEmbeddingClient:
    """
    Client for interacting with the self-hosted EmbeddingGemma server.
    """
    
    def __init__(self, base_url: str = settings.GEMMA_SERVICE_URL, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.endpoint = f"{self.base_url}/embed"
        self.timeout = timeout
        
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type(requests.RequestException)
    )
    def _make_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Helper to make HTTP API requests with retry logic."""
        try:
            response = requests.post(self.endpoint, json=payload, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            logger.error(f"Error calling EmbeddingGemma: {e}")
            raise

    def embed_query(self, text: str, dimension: int = settings.GEMMA_EMBEDDING_DIMENSION) -> List[float]:
        """
        Embed a single search query.
        """
        payload = {
            "text": text,
            "normalize": True,
            "dimension": dimension,
            "embedding_type": "query"
        }
        
        response = self._make_request(payload)
        return response["embeddings"][0]

    def embed_documents(
        self, 
        texts: List[str], 
        titles: Optional[List[str]] = None, 
        dimension: int = settings.GEMMA_EMBEDDING_DIMENSION
    ) -> List[List[float]]:
        """
        Embed a list of documents.
        """
        if not texts:
            return []
            
        # Optional: Implement explicit batching here if the server has limits,
        # but requirements say "Batch processing capability" is on server.
        # We'll send as is, maybe adding chunking if lists are massive.
        
        # Prepare payload
        final_texts = texts
        if titles:
            if len(titles) != len(texts):
                raise ValueError("Number of titles must match number of texts")
            
            # Server likely doesn't support list of titles in 'title' field (422 error).
            # We manually format it as per model details: "title: {title} | text: {document_text}"
            final_texts = []
            for text, title in zip(texts, titles):
                if title:
                    final_texts.append(f"title: {title} | text: {text}")
                else:
                    final_texts.append(text)
        
        payload = {
            "text": final_texts,
            "normalize": True,
            "dimension": dimension,
            "embedding_type": "document"
        }
        # Do not send 'title' field to avoid 422 with lists
            
        response = self._make_request(payload)
        return response["embeddings"]
