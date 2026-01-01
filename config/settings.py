import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # MongoDB
    MONGO_URI: str
    MONGO_DB_NAME: str = "rag_db"
    MONGO_COLLECTION_NAME: str = "documents"
    
    # Embedding Service
    GEMMA_SERVICE_URL: str = os.getenv("GEMMA_SERVICE_URL")
    GEMMA_EMBEDDING_DIMENSION: int = 768
    
    # LLM
    OPENAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    # ANTHROPIC_BASE_URL: str | None = "https://api.anthropic.com" # Commented out to prevent .env override
    
    @property
    def ANTHROPIC_BASE_URL(self) -> str:
        return "https://api.anthropic.com"
    LLM_PROVIDER: str = "anthropic" # "openai" or "anthropic"
    LLM_MODEL: str = "claude-3-haiku-20240307" # Updated to valid model from API list
    
    # Reranker
    COHERE_API_KEY: str | None = None
    
    # App
    LOG_LEVEL: str = "INFO"
    
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
