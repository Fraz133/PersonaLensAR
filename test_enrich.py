import asyncio
from crawl_client import enrich
from config.settings import APIFY_API_TOKEN, GEMINI_API_KEY
import logging

logging.basicConfig(level=logging.INFO)

async def test():
    print(f"Apify Token: {APIFY_API_TOKEN[:5]}...")
    print(f"Gemini Token: {GEMINI_API_KEY[:5]}...")
    print("Starting enrich...")
    result = await enrich(
        linkedin_url="https://www.linkedin.com/in/muhammad-usama-naeem-245666362",
        request_id="test-123",
        name="Muhammad Usama Naeem"
    )
    print("Enrich result:")
    print(result)

if __name__ == "__main__":
    asyncio.run(test())
