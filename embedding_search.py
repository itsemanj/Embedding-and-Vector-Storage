import json
import numpy as np
from sentence_transformers import SentenceTransformer
from numpy.linalg import norm

# Configuration
JSON_FILE = 'chunks.json'
MODEL_NAME = 'all-MiniLM-L6-v2'

# Load chunks
print("Loading chunks from JSON...")
with open(JSON_FILE, 'r', encoding='utf-8') as f:
    data = json.load(f)

chunks = [item['chunk_text'] for item in data]
print(f"✓ Loaded {len(chunks)} chunks\n")

# Load embedding model
print(f"Loading model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)
print("✓ Model loaded\n")

# Generate embeddings
print("Generating embeddings...")
embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True).astype('float32')
print(f"✓ Shape: {embeddings.shape}\n")

# Visualize embeddings
print("Sample embedding (first 10 values):")
print(f"{embeddings[0][:10]}\n")

# Cosine similarity
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (norm(vec1) * norm(vec2))

if len(chunks) >= 2:
    similarity = cosine_similarity(embeddings[0], embeddings[1])
    print(f"Similarity between chunk 0 and 1: {similarity:.4f}\n")

# Semantic search demo
print("Semantic search demo:")
query = "temperature bacteria growth"
query_embedding = model.encode([query], convert_to_numpy=True)[0]
similarities = [cosine_similarity(query_embedding, emb) for emb in embeddings]
best_idx = np.argmax(similarities)
print(f"Query: '{query}'")
print(f"Best match (score {similarities[best_idx]:.4f}): {chunks[best_idx][:100]}...\n")

# Save embeddings
np.save('embeddings.npy', embeddings)
with open('embeddings_metadata.json', 'w', encoding='utf-8') as f:
    json.dump({
        'model_name': MODEL_NAME,
        'embedding_dimension': int(embeddings.shape[1]),
        'num_chunks': int(embeddings.shape[0]),
        'chunks': chunks,
        'metadata': data
    }, f, ensure_ascii=False, indent=2)

print("✓ Saved embeddings.npy and embeddings_metadata.json")