import requests
import json
import os
from dotenv import load_dotenv

# Try to load .env, otherwise use fallback
try:
    load_dotenv()
except:
    pass

APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN")

def test_apify():
    if not APIFY_API_TOKEN:
        print("Error: APIFY_API_TOKEN not found in .env file.")
        return
    print(f"Using Apify Token: {APIFY_API_TOKEN[:5]}...")
    url = "https://www.linkedin.com/in/muhammad-usama-naeem-245666362"
    print(f"Scraping: {url}")
    
    actor_id_url = "harvestapi~linkedin-profile-scraper"
    api_url = f"https://api.apify.com/v2/acts/{actor_id_url}/run-sync-get-dataset-items"
    
    payload = {"urls": [url]}
    
    try:
        response = requests.post(
            api_url,
            json=payload,
            params={"token": APIFY_API_TOKEN},
            timeout=180
        )
        print(f"Status Code: {response.status_code}")
        
        if response.status_code in [200, 201]:
            data = response.json()
            if not data:
                print("Empty list returned from Apify. (Profile not found or blocked)")
            else:
                profile = data[0]
                print(f"Success! Name: {profile.get('fullName', profile.get('name'))}")
                print(f"Headline: {profile.get('headline')}")
                print("Summary:")
                print(profile.get("summary", "No summary found")[:200] + "...")
        else:
            print("Error from Apify:")
            print(response.text)
            
    except Exception as e:
        print(f"Request failed: {e}")

if __name__ == "__main__":
    test_apify()
