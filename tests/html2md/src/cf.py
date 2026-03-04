import requests
import os
import sys
import json

base_url = "https://api.cloudflare.com/client/v4"
account_id = os.getenv("CF_ACCOUNT_ID")
api_token = "xCjFxfk6ME4IYVT8Yk8uE1wxhs24_ZATKPPD_WLR"

url = f"{base_url}/accounts/{account_id}/browser-rendering/markdown"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_token}",
}

html = sys.stdin.read()
response = requests.post(url, headers=headers, json={
    "html": html,
}).json()
print(response['result'])
