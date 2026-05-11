from qdrant_client import QdrantClient
import os
import shutil

path = os.path.abspath("./data/qdrant_storage")
print(f"Repairing database at: {path}")

# 1. Connect and create a dummy collection to force a healthy meta.json
client = QdrantClient(path=path)
client.recreate_collection(
    collection_name="repair_dummy",
    vectors_config={"size": 512, "distance": "Cosine"}
)
print("Generated healthy meta.json via dummy collection.")

# 2. Check if university_faces is now visible
collections = [c.name for c in client.get_collections().collections]
print(f"Visible collections: {collections}")

if "university_faces" in collections:
    print("SUCCESS: university_faces is back!")
else:
    print("Still not visible. Attempting manual link...")
    # This is the deeper fix if the above doesn't work
    import json
    meta_path = os.path.join(path, "meta.json")
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    
    if "university_faces" not in meta["collections"]:
        meta["collections"]["university_faces"] = {}
        with open(meta_path, 'w') as f:
            json.dump(meta, f)
        print("Manually linked university_faces in meta.json.")

client.close()
