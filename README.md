# RAG Pipeline with Evaluation

This project implements a Retrieval-Augmented Generation (RAG) pipeline with comprehensive evaluation capabilities, using MongoDB Atlas and EmbeddingGemma.

## Architecture

- **Embeddings**: Self-hosted `google/embeddinggemma-300m` via [EmbeddingGemma Server](http://localhost:8000).
- **Vector Storage**: MongoDB Atlas with Vector Search.
- **Retrieval**: Hybrid Search (Vector + BM25) + Reranking (Cohere).
- **Generation**: OpenAI GPT-4.
- **Evaluation**: RAGAS (Faithfulness, Answer Relevancy) + IR Metrics (Precision, Recall).
- **UI**: Streamlit.

## Setup

1. **Environment Variables**:
   Copy `.env.example` to `.env` and fill in your credentials.

   ```bash
   cp .env.example .env
   ```

   Required:
   - `OPENAI_API_KEY`: For RAG generation (if using OpenAI).
   - `GEMMA_SERVICE_URL`: URL of your running EmbeddingGemma server.
   - `ANTHROPIC_API_KEY`: For RAG generation (if using Anthropic).
   - `LLM_PROVIDER`: Set to `openai` or `anthropic`.
   - `LLM_MODEL`: Model name (e.g. `gpt-4` or `claude-3-opus-20240229`).

2. **Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **MongoDB Atlas Setup**:
   - Ensure your cluster supports Vector Search (M10+ recommended, but free tier acts differently).
   - Create a Vector Search Index on the `rag_db.documents` collection. See `scripts/setup_mongo_index.py` for details.

## Usage

### Ingestion

Place your `.txt` or `.md` files in `data/sample_docs/` and run:

```bash
python scripts/ingest_documents.py
```

### Running the UI

Start the Streamlit dashboard:

```bash
streamlit run ui/streamlit_app.py
```

### Evaluation

You can run evaluation directly from the UI or create a script using `RAGEvaluator`.

## Project Structure

- `src/embeddings`: Gemma client.
- `src/storage`: MongoDB operations.
- `src/retrieval`: Hybrid search logic.
- `src/generation`: LLM integration.
- `src/evaluation`: Metrics and RAGAS wrapper.
