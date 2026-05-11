from qdrant_client import QdrantClient

client = QdrantClient(path="./data/qdrant_storage")
points, _ = client.scroll(collection_name="university_faces", with_payload=True, limit=100)

for p in points:
    name = p.payload.get("name", "")
    if "usama" in name.lower():
        print(f"Found {name}!")
        print(f"LinkedIn URL: {p.payload.get('linkedin_url')}")
        print(f"GitHub URL: {p.payload.get('github_url')}")
