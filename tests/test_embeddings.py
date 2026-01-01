import pytest
from unittest.mock import MagicMock, patch
from src.embeddings.gemma_client import GemmaEmbeddingClient

@pytest.fixture
def mock_settings():
    with patch("src.embeddings.gemma_client.settings") as settings:
        settings.GEMMA_SERVICE_URL = "http://mock-service"
        settings.GEMMA_EMBEDDING_DIMENSION = 768
        yield settings

@patch("src.embeddings.gemma_client.requests.post")
def test_embed_query(mock_post, mock_settings):
    # Setup mock response
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "embeddings": [[0.1, 0.2, 0.3]], 
        "model": "gemma", 
        "count": 1
    }
    mock_post.return_value = mock_response

    client = GemmaEmbeddingClient()
    embedding = client.embed_query("test query")

    assert len(embedding) == 3
    assert embedding == [0.1, 0.2, 0.3]
    mock_post.assert_called_once()
    
    # Check payload
    args, kwargs = mock_post.call_args
    assert kwargs['json']['embedding_type'] == 'query'
    assert kwargs['json']['text'] == 'test query'

@patch("src.embeddings.gemma_client.requests.post")
def test_embed_documents(mock_post, mock_settings):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "embeddings": [[0.1], [0.2]], 
        "count": 2
    }
    mock_post.return_value = mock_response

    client = GemmaEmbeddingClient()
    embeddings = client.embed_documents(["doc1", "doc2"], titles=["Title1", "Title2"])

    assert len(embeddings) == 2
    assert kwargs['json']['embedding_type'] == 'document'
    # Note: validation of titles in payload
