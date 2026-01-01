import os
from typing import List, Dict, Any
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class DocumentLoader:
    """
    Loads documents from a directory. Supports .txt and .md for now.
    """
    
    def __init__(self, directory_path: str):
        self.directory_path = Path(directory_path)
        
    def load(self) -> List[Dict[str, Any]]:
        """
        Load all supported files from the directory.
        Returns a list of dicts: {'text': str, 'metadata': dict}
        """
        documents = []
        if not self.directory_path.exists():
            logger.warning(f"Directory {self.directory_path} does not exist.")
            return []
            
        for file_path in self.directory_path.rglob("*"):
            if file_path.is_file():
                if file_path.suffix.lower() in ['.txt', '.md', '.markdown']:
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            text = f.read()
                            
                        # Basic metadata
                        metadata = {
                            "source": str(file_path),
                            "filename": file_path.name,
                            "extension": file_path.suffix,
                            "doc_id": file_path.stem
                        }
                        
                        documents.append({
                            "text": text,
                            "metadata": metadata
                        })
                    except Exception as e:
                        logger.error(f"Error loading file {file_path}: {e}")
                        
        logger.info(f"Loaded {len(documents)} documents from {self.directory_path}")
        return documents
