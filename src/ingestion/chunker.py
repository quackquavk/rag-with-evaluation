from typing import List, Dict, Any, Union
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter

class DocumentChunker:
    """
    Handles document chunking using various strategies.
    Defaults to RecursiveCharacterTextSplitter.
    """
    
    def __init__(
        self, 
        chunk_size: int = 512, 
        chunk_overlap: int = 50,
        separators: List[str] = ["\n\n", "\n", " ", ""]
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
        )

    def chunk_text(self, text: str) -> List[str]:
        """Split simple text into chunks."""
        return self.splitter.split_text(text)
    
    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Split a list of document dictionaries. 
        Each input doc should have 'text' and 'metadata'.
        Returns list of chunks with preserved/updated metadata.
        """
        chunked_docs = []
        for doc in documents:
            text = doc.get("text", "")
            metadata = doc.get("metadata", {}).copy()
            
            chunks = self.chunk_text(text)
            
            for i, chunk in enumerate(chunks):
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_index"] = i
                chunk_metadata["chunk_id"] = f"{metadata.get('doc_id', 'unknown')}_{i}"
                
                chunked_docs.append({
                    "text": chunk,
                    "metadata": chunk_metadata,
                    # We might want to keep the original title in the text for embedding context if needed
                })
        return chunked_docs
