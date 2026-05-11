import os
import json
import shutil
from qdrant_client import QdrantClient

base_path = os.path.abspath("./data/qdrant_storage")
temp_path = os.path.abspath("./data/temp_storage")

# 1. Create a 100% clean, fresh Qdrant environment in a new folder
print("Creating a perfectly clean temporary database...")
client = QdrantClient(path=temp_path)
client.recreate_collection(
    collection_name="university_faces",
    vectors_config={"size": 512, "distance": "Cosine"}
)

# 2. Grab the perfect config.json
clean_config_path = os.path.join(temp_path, "collection", "university_faces", "config.json")
with open(clean_config_path, 'r') as f:
    perfect_config = json.load(f)

# 3. Inject it into the corrupted database
corrupted_config_path = os.path.join(base_path, "collection", "university_faces", "config.json")
# Make sure the corrupted folder isn't named something else
if not os.path.exists(os.path.dirname(corrupted_config_path)):
    os.rename(os.path.join(base_path, "collection", "university_faces_hidden"), os.path.dirname(corrupted_config_path))

with open(corrupted_config_path, 'w') as f:
    json.dump(perfect_config, f)
print("Injected perfect config.json.")

# 4. Clean up the temp path
client.close()
shutil.rmtree(temp_path)

print("\nAll done! Run check_db.py again.")
