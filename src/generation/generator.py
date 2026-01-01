from typing import List, Dict, Any, Optional
from openai import OpenAI
import anthropic
from config.settings import settings
from src.retrieval.hybrid import HybridRetriever
import logging

logger = logging.getLogger(__name__)

class RAGGenerator:
    """
    Generates answers using retrieved context and LLM (OpenAI or Anthropic).
    """
    
    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self.provider = settings.LLM_PROVIDER.lower()
        self.model = settings.LLM_MODEL
        
        # Auto-detect provider if default is OpenAI but no key provided, and Anthropic key exists
        if self.provider == "openai" and not settings.OPENAI_API_KEY and settings.ANTHROPIC_API_KEY:
            logger.info("OpenAI key missing but Anthropic key found. Switching provider to Anthropic.")
            self.provider = "anthropic"
            if self.model == "gpt-4":
                self.model = "claude-3-opus-20240229"

        if self.provider == "anthropic":
            if not settings.ANTHROPIC_API_KEY:
                raise ValueError("ANTHROPIC_API_KEY is required for Anthropic provider.")
            
            self.client = anthropic.Anthropic(
                api_key=settings.ANTHROPIC_API_KEY,
                base_url=settings.ANTHROPIC_BASE_URL
            )
            
            if self.model == "gpt-4": # Default fallback if user didn't change model
                self.model = "claude-3-haiku-20240307"
        else:
            # Default to OpenAI
            if not settings.OPENAI_API_KEY:
                 logger.warning("OPENAI_API_KEY not found. OpenAI calls will fail.")
                 self.client = None # Don't init to avoid immediate crash
            else:
                 self.client = OpenAI(api_key=settings.OPENAI_API_KEY)

    def _format_context(self, docs: List[Dict[str, Any]]) -> str:
        context_parts = []
        for i, doc in enumerate(docs):
            source = doc.get("metadata", {}).get("source", "Unknown")
            text = doc.get("text", "")
            context_parts.append(f"Source {i+1} ({source}):\n{text}")
        return "\n\n".join(context_parts)

    def generate_answer(self, query: str) -> Dict[str, Any]:
        """
        End-to-end RAG flow: Retrieve -> Generate.
        """
        docs = self.retriever.search(query, k=5)
        context_str = self._format_context(docs)
        
        system_prompt = (
            "You are a helpful assistant. Use the following pieces of retrieved context to answer the user's question. "
            "If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.\n\n"
            f"Context:\n{context_str}"
        )
        
        try:
            if self.provider == "anthropic":
                print(f"DEBUG: Calling Anthropic API at: {self.client.base_url}")
                logger.info(f"Calling Anthropic API at: {self.client.base_url}")
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=1000,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": query}
                    ],
                    temperature=0.1
                )
                answer = response.content[0].text
            else:
                # OpenAI
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query}
                    ],
                    temperature=0.1
                )
                answer = response.choices[0].message.content
            
            return {
                "answer": answer,
                "contexts": [doc.get("text") for doc in docs],
                "sources": [doc.get("metadata", {}).get("source") for doc in docs],
                "docs": docs
            }
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return {
                "answer": "I apologize, but I encountered an error while generating the answer.",
                "contexts": [],
                "error": str(e)
            }
