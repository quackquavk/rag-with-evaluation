from typing import Dict, Any
import datetime

class MetadataExtractor:
    """
    Extracts additional metadata from text content.
    For this project, we implement basic title extraction.
    """
    
    def extract_metadata(self, text: str, existing_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enrich existing metadata with extracted fields.
        """
        metadata = existing_metadata.copy()
        
        # 1. Try to extract title from first line if not present
        if "title" not in metadata:
            lines = text.strip().split('\n')
            if lines:
                potential_title = lines[0].strip().lstrip("# ").strip()
                if len(potential_title) < 100: # Heuristic
                    metadata["title"] = potential_title
        
        # 2. Add ingestion timestamp
        metadata["ingested_at"] = datetime.datetime.utcnow().isoformat()
        
        return metadata
