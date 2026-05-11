from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv

load_dotenv()
url = os.getenv("QDRANT_CLOUD_URL")
api_key = os.getenv("QDRANT_CLOUD_API_KEY")

print(f"Connecting to Cloud: {url}")
client = QdrantClient(url=url, api_key=api_key)

try:
    count = client.count("university_faces").count
    print(f"SUCCESS! Your cloud database ALREADY HAS {count} students!")
except Exception as e:
    print(f"Error: {e}")
