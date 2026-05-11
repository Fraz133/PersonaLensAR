import json
import logging
import os
from qdrant_client import QdrantClient
from dotenv import load_dotenv

# Standalone update script that doesn't depend on pydantic or server_config
# to avoid Python 3.14 compatibility issues.

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("update_db")

def main():
    load_dotenv()
    
    # Use configuration from .env or defaults
    local_path = os.getenv("QDRANT_LOCAL_PATH", "./data/qdrant_storage")
    collection_name = os.getenv("QDRANT_COLLECTION", "university_faces")
    
    log.info(f"Connecting to Qdrant at: {local_path}")
    try:
        client = QdrantClient(path=local_path)
    except Exception as e:
        log.error(f"Could not connect to Qdrant: {e}")
        return
    
    try:
        with open('enriched_people.json', 'r', encoding='utf-8') as f:
            people = json.load(f)
    except FileNotFoundError:
        log.error("enriched_people.json not found in current directory.")
        return
    except json.JSONDecodeError:
        log.error("Failed to parse enriched_people.json. Check file format.")
        return
        
    log.info(f"Loaded {len(people)} records from JSON.")
    
    success_count = 0
    for person in people:
        person_id = person.pop('person_id', None)
        if not person_id:
            log.warning("Skipping a record with no person_id")
            continue
            
        try:
            # Update the payload directly in Qdrant
            client.set_payload(
                collection_name=collection_name,
                payload=person,
                points=[person_id],
            )
            success_count += 1
            log.info(f"Updated payload for: {person.get('name', person_id)}")
        except Exception as e:
            log.error(f"Failed to update {person_id}: {e}")
            
    log.info(f"Successfully updated {success_count}/{len(people)} records.")

if __name__ == '__main__':
    main()
