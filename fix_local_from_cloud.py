import os
import shutil
import logging
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("reverse_migration")

def repair_local_from_cloud():
    load_dotenv()
    
    # --- 1. CONFIGURATION ---
    CLOUD_URL = os.getenv("QDRANT_CLOUD_URL")
    CLOUD_API_KEY = os.getenv("QDRANT_CLOUD_API_KEY")
    LOCAL_PATH = os.path.abspath(os.getenv("QDRANT_LOCAL_PATH", "./data/qdrant_storage"))
    COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "university_faces")
    
    # --- 2. WIPE CORRUPTED LOCAL DATABASE ---
    log.info(f"Wiping corrupted local database at: {LOCAL_PATH}")
    if os.path.exists(LOCAL_PATH):
        try:
            # We must use ignore_errors because sometimes Windows locks the files
            shutil.rmtree(LOCAL_PATH, ignore_errors=True)
        except Exception as e:
            log.warning(f"Could not completely wipe directory, but proceeding: {e}")
            
    # Create fresh empty directory
    os.makedirs(LOCAL_PATH, exist_ok=True)

    # --- 3. CONNECT TO BOTH ---
    log.info("Connecting to Cloud...")
    cloud_client = QdrantClient(url=CLOUD_URL, api_key=CLOUD_API_KEY)
    
    log.info("Creating fresh Local Qdrant...")
    local_client = QdrantClient(path=LOCAL_PATH)

    # --- 4. FETCH FROM CLOUD ---
    log.info(f"Downloading faces from Cloud collection: '{COLLECTION_NAME}'")
    points = []
    offset = None
    while True:
        response, offset = cloud_client.scroll(
            collection_name=COLLECTION_NAME,
            with_vectors=True,
            with_payload=True,
            limit=100,
            offset=offset
        )
        points.extend(response)
        if offset is None:
            break
            
    log.info(f"Downloaded {len(points)} students from Cloud.")
    if not points:
        log.error("Cloud is empty! Aborting.")
        return

    # --- 5. REBUILD LOCAL ---
    log.info(f"Rebuilding local collection: '{COLLECTION_NAME}'")
    local_client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=512, distance=Distance.COSINE),
    )

    # Convert Records (from scroll) to PointStructs (for upsert)
    points_to_upsert = [
        PointStruct(
            id=p.id,
            vector=p.vector,
            payload=p.payload
        ) for p in points
    ]

    log.info(f"Injecting {len(points_to_upsert)} students into fresh local database...")
    local_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points_to_upsert
    )
    
    # Verify
    count = local_client.count(COLLECTION_NAME).count
    log.info(f"✓ Local database fixed! It now has exactly {count} students.")

if __name__ == "__main__":
    repair_local_from_cloud()
