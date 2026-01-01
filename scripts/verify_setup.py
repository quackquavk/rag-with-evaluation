import sys
import os

# Add root to python path to allow importing src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

print("Verifying imports...")
try:
    from src.embeddings.gemma_client import GemmaEmbeddingClient
    from src.storage.mongo_store import MongoVectorStore
    from src.ingestion.loader import DocumentLoader
    from src.retrieval.hybrid import HybridRetriever
    from src.generation.generator import RAGGenerator
    from src.evaluation.evaluator import RAGEvaluator
    print("✅ All modules imported successfully.")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

print("\nChecking environment...")
if os.path.exists(".env"):
    print("✅ .env file exists.")
else:
    print("⚠️ .env file missing (expected for fresh clone, use .env.example).")

print("\nReady to run!")
