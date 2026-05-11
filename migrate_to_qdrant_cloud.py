import os
import logging
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from dotenv import load_dotenv

# Migration script to move local data to Qdrant Cloud
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("migration")

def migrate():
    load_dotenv()
    
    # --- 1. CONFIGURATION ---
    # LOCAL
    LOCAL_PATH = os.getenv("QDRANT_LOCAL_PATH", "./data/qdrant_storage")
    COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "university_faces")
    
    # CLOUD (Provide these via .env or replace here)
    CLOUD_URL = os.getenv("QDRANT_CLOUD_URL")
    CLOUD_API_KEY = os.getenv("QDRANT_CLOUD_API_KEY")
    
    if not CLOUD_URL or not CLOUD_API_KEY:
        log.error("Missing QDRANT_CLOUD_URL or QDRANT_CLOUD_API_KEY in .env")
        print("\nPlease set these in your .env file:")
        print("QDRANT_CLOUD_URL=https://your-cluster-url.qdrant.io")
        print("QDRANT_CLOUD_API_KEY=your-api-key")
        return

    # --- 2. CONNECT ---
    # Use absolute path to avoid Windows pathing issues
    abs_local_path = os.path.abspath(LOCAL_PATH)
    log.info(f"Connecting to local Qdrant at: {abs_local_path}")
    local_client = QdrantClient(path=abs_local_path)
    
    log.info(f"Connecting to Qdrant Cloud at: {CLOUD_URL}")
    cloud_client = QdrantClient(url=CLOUD_URL, api_key=CLOUD_API_KEY)

    # --- 3. FETCH LOCAL DATA ---
    log.info(f"Scrolling points from local collection: {COLLECTION_NAME}")
    points = []
    offset = None
    while True:
        response, offset = local_client.scroll(
            collection_name=COLLECTION_NAME,
            with_vectors=True,
            with_payload=True,
            limit=100,
            offset=offset
        )
        points.extend(response)
        if offset is None:
            break
            
    log.info(f"Found {len(points)} points to migrate.")
    if not points:
        log.warning("No data found to migrate.")
        return

    # --- 4. PREPARE CLOUD COLLECTION ---
    log.info(f"Ensuring collection '{COLLECTION_NAME}' exists on Cloud...")
    existing = [c.name for c in cloud_client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        # Recreate with same config (InsightFace buffalo_l uses 512 dimensions)
        cloud_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=512, distance=Distance.COSINE),
        )
        log.info("Created new collection on Cloud.")
    else:
        log.info("Collection already exists on Cloud.")

    # --- 5. UPSERT TO CLOUD ---
    log.info(f"Uploading {len(points)} points to Cloud...")
    
    # Convert Records (from scroll) to PointStructs (for upsert)
    points_to_upsert = [
        PointStruct(
            id=p.id,
            vector=p.vector,
            payload=p.payload
        ) for p in points
    ]

    cloud_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points_to_upsert
    )
    
    log.info("✓ Migration Complete!")

if __name__ == "__main__":
    migrate()
