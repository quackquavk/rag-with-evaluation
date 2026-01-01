from typing import List, Dict, Any
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)

class GenerationMetrics:
    """
    Wrapper around RAGAS for generation evaluation.
    """
    
    def evaluate_batch(
        self, 
        questions: List[str], 
        answers: List[str], 
        contexts: List[List[str]], 
        ground_truths: List[List[str]]
    ) -> Dict[str, float]:
        """
        Run RAGAS evaluation on a batch.
        """
        # Robustness: Ensure ground_truths are strings, not lists of strings (RAGAS 0.2+ change)
        formatted_ground_truths = []
        for gt in ground_truths:
            if isinstance(gt, list):
                # Take the first element if it's a list
                formatted_ground_truths.append(gt[0] if gt else "")
            else:
                formatted_ground_truths.append(str(gt))

        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": formatted_ground_truths
        }
        
        dataset = Dataset.from_dict(data)
        
        # Ensure OPENAI_API_KEY is in os.environ for RAGAS
        import os
        from config.settings import settings
        if settings.OPENAI_API_KEY:
            os.environ["OPENAI_API_KEY"] = settings.OPENAI_API_KEY
        
        # Configure RAGAS to use Anthropic if available (and skip OpenAI default issues)
        from langchain_anthropic import ChatAnthropic
        from langchain_core.embeddings import Embeddings
        from src.embeddings.gemma_client import GemmaEmbeddingClient
        
        # Wrapping Gemma for RAGAS
        class LangChainGemmaWrapper(Embeddings):
            def __init__(self):
                self.client = GemmaEmbeddingClient()
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                # Ragas might send empty list
                if not texts: return []
                return self.client.embed_documents(texts)
            def embed_query(self, text: str) -> List[float]:
                return self.client.embed_query(text)

        if settings.LLM_PROVIDER == "anthropic" and settings.ANTHROPIC_API_KEY:
            llm = ChatAnthropic(
                model=settings.LLM_MODEL,
                anthropic_api_key=settings.ANTHROPIC_API_KEY,
                temperature=0,
                base_url=settings.ANTHROPIC_BASE_URL # Force use of the property-defined URL
            )
            embeddings = LangChainGemmaWrapper()
            
            # Context precision/recall/faithfulness need LLM
            context_precision.llm = llm
            context_recall.llm = llm
            faithfulness.llm = llm
            answer_relevancy.llm = llm
            
            # Answer relevancy needs Embeddings
            answer_relevancy.embeddings = embeddings
        
        try:
            results = evaluate(
                dataset=dataset,
                metrics=[
                    context_precision,
                    context_recall,
                    faithfulness,
                    answer_relevancy,
                ],
                raise_exceptions=False 
            )
            return results
        except Exception as e:
            # Check for common OpenAI error
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"RAGAS evaluation failed: {e}")
            if "api_key" in str(e).lower():
                logger.warning("RAGAS requires an OpenAI API key by default. Evaluation skipped.")
            
            # Return empty or dummy metrics
            return {
                "context_precision": 0.0,
                "context_recall": 0.0,
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "error": str(e)
            }
        
        return results
