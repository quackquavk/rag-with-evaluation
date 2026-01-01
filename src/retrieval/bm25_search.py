from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
import string

class BM25Retriever:
    """
    Local BM25 implementation using rank_bm25.
    Useful for smaller datasets or when Atlas Search is not available/sufficient.
    Note: For large production systems, this should be replaced by an external search engine (Elasticsearch/Atlas Search).
    """
    
    def __init__(self, documents: List[Dict[str, Any]] = None):
        """
        Initialize with documents to index.
        documents: List of dicts with 'text' field.
        """
        self.corpus = []
        self.bm25 = None
        self.doc_map = {} # Map index to original document
        
        if documents:
            self.index_documents(documents)
            
    def _tokenize(self, text: str) -> List[str]:
        # Simple tokenization: lower case and remove punctuation
        text = text.lower()
        return text.translate(str.maketrans("", "", string.punctuation)).split()
    
    def index_documents(self, documents: List[Dict[str, Any]]):
        self.corpus = documents
        tokenized_corpus = [self._tokenize(doc["text"]) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.doc_map = {i: doc for i, doc in enumerate(documents)}
        
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        if not self.bm25:
            return []
            
        tokenized_query = self._tokenize(query)
        # get_top_n returns the actual docs, but we might want scores.
        # Let's use get_scores for flexibility if needed, but get_top_n is easier.
        top_docs = self.bm25.get_top_n(tokenized_query, self.corpus, n=k)
        
        # We need to return them in a standard format.
        # Since rank_bm25 doesn't return scores easily with get_top_n, 
        # let's just return the docs. If hybrid needs scores, we'd need to change this.
        # RRF only needs rank.
        
        return top_docs
