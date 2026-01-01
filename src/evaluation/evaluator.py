from typing import List, Dict, Any
from src.evaluation.retrieval_metrics import RetrievalMetrics
from src.evaluation.generation_metrics import GenerationMetrics
from src.generation.generator import RAGGenerator
import logging

logger = logging.getLogger(__name__)

class RAGEvaluator:
    """
    Orchestrates the evaluation process.
    """
    
    def __init__(self, generator: RAGGenerator):
        self.generator = generator
        self.gen_metrics = GenerationMetrics()
        
    def evaluate_pipeline(
        self, 
        test_dataset: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Run evaluation on a dataset.
        Dataset expected format: [{'question': '...', 'ground_truth': '...', 'relevant_doc_ids': [...]}]
        """
        questions = []
        answers = []
        contexts = []
        ground_truths = []
        
        # Retrieval stats
        total_mrr = 0
        total_precision = 0
        total_recall = 0
        count = 0
        
        for item in test_dataset:
            q = item['question']
            true_ids = set(item.get('relevant_doc_ids') or [])
            true_answer = item.get('ground_truth', '')
            
            # Run pipeline
            result = self.generator.generate_answer(q)
            
            # Store for generation eval
            questions.append(q)
            answers.append(result['answer'])
            contexts.append(result['contexts'])
            ground_truths.append(true_answer) 
            
            # Retrieval Eval (if we have doc IDs)
            retrieved_docs = result.get('docs', [])
            # Assuming docs have 'doc_id' in metadata or similar unique ID
            retrieved_ids = [d.get('metadata', {}).get('doc_id') for d in retrieved_docs]
            
            if true_ids:
                total_precision += RetrievalMetrics.precision_at_k(retrieved_ids, true_ids, k=len(retrieved_ids))
                total_recall += RetrievalMetrics.recall_at_k(retrieved_ids, true_ids, k=len(retrieved_ids))
                total_mrr += RetrievalMetrics.mrr(retrieved_ids, true_ids)
                count += 1
                
        # RAGAS eval
        ragas_results = self.gen_metrics.evaluate_batch(questions, answers, contexts, ground_truths)
        
        metrics = {
            "retrieval_precision": total_precision / count if count else 0,
            "retrieval_recall": total_recall / count if count else 0,
            "retrieval_mrr": total_mrr / count if count else 0,
            "ragas_metrics": ragas_results
        }
        
        return metrics
