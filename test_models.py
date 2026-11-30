import os
import requests

api_key = os.environ.get("GEMINI_API_KEY", "")
url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
response = requests.get(url)

print("Status:", response.status_code)
if response.status_code == 200:
    data = response.json()
    for m in data.get("models", []):
        print(f"Model: {m['name']} | Supported: {m.get('supportedGenerationMethods')}")
else:
    print(response.text)
