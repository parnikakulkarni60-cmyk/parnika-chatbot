"""Chunks .txt files in data/ and embeds them with text-embedding-3-small, saving to index.json."""

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DATA_DIR = "data"
INDEX_FILE = "index.json"
EMBED_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

client = OpenAI()


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def embed_batch(texts):
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def main():
    if not os.path.isdir(DATA_DIR):
        print(f"No '{DATA_DIR}' folder found.")
        sys.exit(1)

    txt_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".txt"))
    if not txt_files:
        print(f"No .txt files found in '{DATA_DIR}'. Add some and try again.")
        sys.exit(1)

    all_chunks = []
    for filename in txt_files:
        path = os.path.join(DATA_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        for i, chunk in enumerate(chunk_text(text)):
            all_chunks.append({"source": filename, "chunk_id": i, "text": chunk})

    if not all_chunks:
        print("No text content found to index.")
        sys.exit(1)

    print(f"Embedding {len(all_chunks)} chunks from {len(txt_files)} file(s)...")

    embeddings = []
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        batch_embeddings = embed_batch([c["text"] for c in batch])
        embeddings.extend(batch_embeddings)
        print(f"  embedded {min(i + batch_size, len(all_chunks))}/{len(all_chunks)}")

    for chunk, embedding in zip(all_chunks, embeddings):
        chunk["embedding"] = embedding

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f)

    print(f"Saved index with {len(all_chunks)} chunks to {INDEX_FILE}")


if __name__ == "__main__":
    main()

