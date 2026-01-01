from typing import List
from openai import OpenAI
import anthropic
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class QueryExpander:
    """
    Expands a user query into multiple related queries using GPT-4 or Claude.
    """
    
    def __init__(self):
        self.provider = settings.LLM_PROVIDER.lower()
        self.model = settings.LLM_MODEL
        
        if self.provider == "anthropic":
             if not settings.ANTHROPIC_API_KEY:
                raise ValueError("ANTHROPIC_API_KEY is required.")
             self.client = anthropic.Anthropic(
                 api_key=settings.ANTHROPIC_API_KEY,
                 base_url=settings.ANTHROPIC_BASE_URL
             )
             if self.model == "gpt-4":
                 self.model = "claude-3-haiku-20240307"
        else:
            self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
            self.model = "gpt-4" # Default for expander usually robust model
        
    def expand_query(self, query: str, num_queries: int = 3) -> List[str]:
        """
        Generate variations of the query.
        """
        system_prompt = (
            "You are a helpful assistant that generates multiple search queries based on a single input query. "
            "Generate {num_queries} variations of the input query that might help retrievel relevant documents. "
            "Return only the queries, one per line."
        )
        
        try:
             # Format system prompt with actual number
            formatted_sys_prompt = system_prompt.format(num_queries=num_queries)
            
            if self.provider == "anthropic":
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=500,
                    system=formatted_sys_prompt,
                    messages=[
                        {"role": "user", "content": query}
                    ],
                    temperature=0.7
                )
                content = response.content[0].text
            else:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": formatted_sys_prompt},
                        {"role": "user", "content": query}
                    ],
                    temperature=0.7
                )
                content = response.choices[0].message.content
            
            queries = [q.strip() for q in content.split('\n') if q.strip()]
            queries.append(query) # Always include original
            
            # Deduplicate
            return list(set(queries))
            
        except Exception as e:
            logger.error(f"Query expansion failed: {e}")
            return [query]
