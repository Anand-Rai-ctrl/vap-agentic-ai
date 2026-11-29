import os, requests, chromadb
from dotenv import load_dotenv

load_dotenv()

headers = {
    "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
    "Content-Type": "application/json",
}
payload = {
    "model": "openai/gpt-oss-20b",
    "max_tokens": 150,
    "messages": [{"role": "user", "content": "Say hello in 1 word."}],
}

resp = requests.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers=headers,
    json=payload,
    timeout=20,
)
resp.raise_for_status()
data = resp.json()

print("API Connected:", data["choices"][0]["message"]["content"].strip())
print("ChromaDB Version:", chromadb.__version__)
