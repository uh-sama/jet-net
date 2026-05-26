import requests

url = "https://ailab.cic-swiss.ch/api/embeddings"

payload = {
    "model": "jeffh/intfloat-multilingual-e5-large-instruct:f32",  # Or whichever model you want
    "prompt": "Switzerland is a beautiful country."
}

response = requests.post(url, json=payload)
data = response.json()

print("Embedding vector length:", len(data['embedding']))
print("Embedding vector:", data['embedding'][:10], "...")  # Print first 10 values
