from qdrant_client import QdrantClient
import os

path = os.path.abspath("./data/qdrant_storage")
print(f"Checking path: {path}")

try:
    client = QdrantClient(path=path)
    collections = client.get_collections().collections
    print("\n--- COLLECTIONS FOUND ---")
    if not collections:
        print("NONE FOUND! The database appears empty to the client.")
    for c in collections:
        print(f" - {c.name}")
    print("-------------------------\n")
    
    # Check if we can see points in any collection
    for c in collections:
        count = client.count(c.name).count
        print(f"Collection '{c.name}' has {count} points.")

except Exception as e:
    print(f"ERROR: {e}")
