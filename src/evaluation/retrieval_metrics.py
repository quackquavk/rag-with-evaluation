from typing import List, Dict, Any, Set

class RetrievalMetrics:
    """
    Calculates standard IR metrics: Precision@k, Recall@k, MRR.
    Expects ground truth to be a list of relevant doc IDs/contents.
    """
    
    @staticmethod
    def precision_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
        if k == 0: return 0.0
        retrieved_k = retrieved_ids[:k]
        relevant_retrieved = sum(1 for doc_id in retrieved_k if doc_id in relevant_ids)
        return relevant_retrieved / k
        
    @staticmethod
    def recall_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
        if not relevant_ids: return 0.0
        retrieved_k = retrieved_ids[:k]
        relevant_retrieved = sum(1 for doc_id in retrieved_k if doc_id in relevant_ids)
        return relevant_retrieved / len(relevant_ids)
        
    @staticmethod
    def mrr(retrieved_ids: List[str], relevant_ids: Set[str]) -> float:
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_ids:
                return 1.0 / (i + 1)
        return 0.0
