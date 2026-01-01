import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.storage.mongo_store import MongoVectorStore

def main():
    print("Setting up MongoDB Indexes...")
    store = MongoVectorStore()
    
    # Create Vector Search Index
    # Note: As mentioned in source, this is often a manual step or Admin API.
    # We print the instructions.
    print("\n--- ACTION REQUIRED ---")
    store.create_vector_index()
    print("Please go to MongoDB Atlas UI -> Search -> Create Search Index -> JSON Editor")
    print("Use the configuration matching `src/storage/mongo_store.py`.")
    
    # Create standard index if needed (e.g. for metadata)
    # store.collection.create_index("metadata.source")
    print("\nAttempting to create standard indexes for metadata...")
    try:
        store.collection.create_index("metadata.doc_id")
        print("Created index on metadata.doc_id")
    except Exception as e:
        print(f"Could not create standard index: {e}")

if __name__ == "__main__":
    main()
