import json
import numpy as np
from sentence_transformers import SentenceTransformer

# ============================================
# CONFIGURATION
# ============================================
JSON_FILE = 'chunks.json'
MODEL_NAME = 'all-MiniLM-L6-v2'  # HuggingFace model

# ============================================
# STEP 1: LOAD CHUNKED TEXT
# ============================================
print("Loading chunks from JSON...")
with open(JSON_FILE, 'r', encoding='utf-8') as f:
    data = json.load(f)

chunks = [item['chunk_text'] for item in data]
print(f"✓ Loaded {len(chunks)} text chunks\n")
print(f"Sample chunk: {chunks[0][:100]}...\n")

# ============================================
# STEP 2: SELECT & LOAD EMBEDDING MODEL
# ============================================
print("="*80)
print("EMBEDDING MODEL SELECTION")
print("="*80)
print(f"Selected Model: {MODEL_NAME}")
print("Source: HuggingFace Sentence-Transformers")
print("Model Type: Pre-trained transformer for semantic similarity")
print("Embedding Dimension: 384")
print("-"*80)

print("\nLoading embedding model...")
model = SentenceTransformer(MODEL_NAME)
print("✓ Model loaded successfully\n")

# ============================================
# STEP 3: GENERATE EMBEDDINGS
# ============================================
print("="*80)
print("GENERATING EMBEDDINGS")
print("="*80)
print("What are embeddings?")
print("- Vector representations of text in high-dimensional space")
print("- Capture semantic meaning and context")
print("- Similar texts have similar vectors (closer in vector space)")
print("-"*80)

print("\nGenerating embeddings for all chunks...")
embeddings = model.encode(
    chunks,
    show_progress_bar=True,
    batch_size=32,
    convert_to_numpy=True
)

embeddings = embeddings.astype('float32')
print(f"\n✓ Generated embeddings with shape: {embeddings.shape}")
print(f"  - Number of chunks: {embeddings.shape[0]}")
print(f"  - Embedding dimension: {embeddings.shape[1]}")

# ============================================
# STEP 4: VISUALIZE EMBEDDINGS
# ============================================
print("\n" + "="*80)
print("EMBEDDING VISUALIZATION & EXAMPLES")
print("="*80)

# Show sample embedding
print(f"\nSample Embedding (first 10 dimensions):")
print(f"Chunk: '{chunks[0][:60]}...'")
print(f"Vector: {embeddings[0][:10]}")
print(f"Full vector has {len(embeddings[0])} dimensions")

# Calculate similarity between first two chunks
from numpy.linalg import norm

def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    return np.dot(vec1, vec2) / (norm(vec1) * norm(vec2))

if len(chunks) >= 2:
    similarity = cosine_similarity(embeddings[0], embeddings[1])
    print(f"\n📊 Similarity Example:")
    print(f"Chunk 1: '{chunks[0][:60]}...'")
    print(f"Chunk 2: '{chunks[1][:60]}...'")
    print(f"Cosine Similarity: {similarity:.4f}")
    print(f"Interpretation: {similarity:.2%} similar")

# Statistics about embeddings
print(f"\n📈 Embedding Statistics:")
print(f"Mean value: {np.mean(embeddings):.4f}")
print(f"Std deviation: {np.std(embeddings):.4f}")
print(f"Min value: {np.min(embeddings):.4f}")
print(f"Max value: {np.max(embeddings):.4f}")

# ============================================
# STEP 5: SAVE EMBEDDINGS
# ============================================
print("\n" + "="*80)
print("SAVING EMBEDDINGS")
print("="*80)

# Save embeddings as numpy file
np.save('embeddings.npy', embeddings)
print("✓ Saved embeddings to 'embeddings.npy'")

# Save metadata
with open('embeddings_metadata.json', 'w', encoding='utf-8') as f:
    json.dump({
        'model_name': MODEL_NAME,
        'embedding_dimension': int(embeddings.shape[1]),
        'num_chunks': int(embeddings.shape[0]),
        'chunks': chunks,
        'metadata': data
    }, f, ensure_ascii=False, indent=2)
print("✓ Saved metadata to 'embeddings_metadata.json'")

# ============================================
# STEP 6: SEMANTIC SIMILARITY DEMONSTRATION
# ============================================
print("\n" + "="*80)
print("SEMANTIC SIMILARITY CONCEPTS")
print("="*80)

# Show how similar queries map to similar embeddings
test_queries = [
    "temperature bacteria growth",
    "wind patterns earth",
    "phase transitions matter"
]

print("\nDemonstrating semantic search with sample queries:")
for query in test_queries:
    query_embedding = model.encode([query], convert_to_numpy=True)[0]
    
    # Calculate similarity with all chunks
    similarities = [cosine_similarity(query_embedding, emb) for emb in embeddings]
    best_match_idx = np.argmax(similarities)
    best_similarity = similarities[best_match_idx]
    
    print(f"\n📝 Query: '{query}'")
    print(f"   Best Match (Score: {best_similarity:.4f}): {chunks[best_match_idx][:100]}...")

print("\n" + "="*80)
print("✅ EMBEDDING GENERATION COMPLETE!")
print("="*80)
print("\nKey Takeaways:")
print("1. Selected model: all-MiniLM-L6-v2 from HuggingFace")
print("2. Generated 384-dimensional embeddings for each chunk")
print("3. Embeddings capture semantic meaning in vector space")
print("4. Similar texts have high cosine similarity (close to 1.0)")
print("5. Embeddings saved for use in vector database")