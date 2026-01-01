from typing import List, Dict, Any, Optional
from pymongo import MongoClient
import time
from config.settings import settings
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class MongoVectorStore:
    """
    MongoDB Atlas Vector Store implementation.
    Exceptions are allowed to bubble up for the caller to handle or fail gracefully.
    """
    
    def __init__(self, connection_string: str = settings.MONGO_URI):
        self.client = MongoClient(connection_string)
        self.db = self.client[settings.MONGO_DB_NAME]
        self.collection = self.db[settings.MONGO_COLLECTION_NAME]
        
    def add_documents(self, documents: List[Dict[str, Any]], batch_size: int = 100):
        """
        Add documents to the collection in batches.
        Each document must have 'embedding' field for vector search.
        """
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            try:
                self.collection.insert_many(batch)
                logger.info(f"Inserted batch of {len(batch)} documents")
            except Exception as e:
                logger.error(f"Error inserting document batch: {e}")
                raise

    def vector_search(
        self, 
        query_vector: List[float], 
        k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
        index_name: str = "vector_index",
        path: str = "embedding",
        num_candidates: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Perform vector search using MongoDB Atlas Vector Search ($vectorSearch).
        """
        pipeline = [
            {
                "$vectorSearch": {
                    "index": index_name,
                    "path": path,
                    "queryVector": query_vector,
                    "numCandidates": num_candidates,
                    "limit": k,
                    # "filter": filter_dict # Only works if filter fields are indexed
                }
            }
        ]
        
        # If a pre-filter is needed and supported by the index, add it inside $vectorSearch.
        # Note: 'filter' inside $vectorSearch is the most efficient way for Atlas.
        if filter_dict:
            pipeline[0]["$vectorSearch"]["filter"] = filter_dict

        pipeline.append({
            "$project": {
                "embedding": 0, # Exclude heavy vector data
                "score": {"$meta": "vectorSearchScore"},
                "_id": 0 # Exclude ID if not needed, or keep it. Let's keep fields generally.
            }
        })
        
        # Re-include fields we actually want (implicitly all except excluded ones)
        
        results = list(self.collection.aggregate(pipeline))
        return results

    def keyword_search(
        self,
        query: str,
        k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Perform text search using Atlas Search ($search).
        Requires an Atlas Search index named 'default' (or specified).
        This is a 'production-ready' sparse retrieval.
        """
        pipeline = [
            {
                "$search": {
                    "index": "default",
                    "text": {
                        "query": query,
                        "path": {"wildcard": "*"} # Search all indexed fields
                    }
                }
            },
            {
                "$limit": k
            },
            {
                "$project": {
                     "embedding": 0,
                     "score": {"$meta": "searchScore"}
                }
            }
        ]
        return list(self.collection.aggregate(pipeline))

    def create_vector_index(self, index_name: str = "vector_index", dimension: int = 768):
        """
        Helper to print instruction or attempt to create index. 
        Note: Atlas Search indexes are often managed via UI or Admin API, 
        standard pymongo might not support creating search indexes easily depending on version/rights.
        """
        # Providing instructions as creating search index via driver can be complex/limited
        logger.info(f"Ensure an Atlas Vector Search index '{index_name}' exists with dimension {dimension}.")
        # Definition example:
        # {
        #   "fields": [
        #     {
        #       "type": "vector",
        #       "path": "embedding",
        #       "numDimensions": 768,
        #       "similarity": "cosine"
        #     },
        #     {
        #       "type": "filter",
        #       "path": "metadata.source"
        #     }
        #   ]
        # }
