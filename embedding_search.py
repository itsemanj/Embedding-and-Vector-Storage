import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# ============================================
# STEP 1: LOAD YOUR JSON FILE
# ============================================
print("Loading JSON file...")
with open('chunks.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"✓ Loaded {len(data)} chunks from JSON")

# Extract the text chunks
chunks = [item['chunk_text'] for item in data]

# Keep metadata for later retrieval
metadata = data

print(f"Sample chunk: {chunks[0][:100]}...\n")

# ============================================
# STEP 2: LOAD EMBEDDING MODEL
# ============================================
print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✓ Model loaded\n")

# ============================================
# STEP 3: GENERATE EMBEDDINGS
# ============================================
print("Generating embeddings...")
embeddings = model.encode(
    chunks,
    show_progress_bar=True,
    batch_size=32,  # Adjust based on your RAM
    convert_to_numpy=True
)

embeddings = embeddings.astype('float32')
print(f"✓ Generated embeddings with shape: {embeddings.shape}")
print(f"  - Number of chunks: {embeddings.shape[0]}")
print(f"  - Embedding dimension: {embeddings.shape[1]}\n")

# ============================================
# STEP 4: CREATE FAISS INDEX
# ============================================
print("Creating FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)  # L2 distance
index.add(embeddings)

print(f"✓ Added {index.ntotal} vectors to FAISS index\n")

# ============================================
# STEP 5: SAVE INDEX AND DATA
# ============================================
print("Saving index and metadata...")

# Save FAISS index
faiss.write_index(index, "embeddings.index")

# Save metadata for retrieval
with open('chunks_metadata.json', 'w', encoding='utf-8') as f:
    json.dump({
        'chunks': chunks,
        'metadata': metadata
    }, f, ensure_ascii=False, indent=2)

print("✓ Saved embeddings.index")
print("✓ Saved chunks_metadata.json\n")

# ============================================
# STEP 6: SEARCH FUNCTION
# ============================================
def search_similar_chunks(query, top_k=5):
    """
    Search for similar chunks given a query
    
    Args:
        query: Search query string
        top_k: Number of top results to return
    
    Returns:
        List of dictionaries with results
    """
    # Generate query embedding
    query_embedding = model.encode([query], convert_to_numpy=True).astype('float32')
    
    # Search in FAISS index
    distances, indices = index.search(query_embedding, top_k)
    
    # Prepare results
    results = []
    for i, idx in enumerate(indices[0]):
        result = {
            'rank': i + 1,
            'document_id': metadata[idx]['document_id'],
            'chunk_id': metadata[idx]['chunk_id'],
            'chunk_text': chunks[idx],
            'distance': float(distances[0][i]),
            'similarity_score': float(1 / (1 + distances[0][i]))  # Convert distance to similarity
        }
        results.append(result)
    
    return results

# ============================================
# STEP 7: TEST SEARCH
# ============================================
print("="*80)
print("TESTING SEARCH FUNCTIONALITY")
print("="*80)

# Example queries
test_queries = [
    "What is the optimal temperature for mesophiles?",
    "Explain the Coriolis Effect",
    "What are phase changes in matter?"
]

for query in test_queries:
    print(f"\n📝 Query: '{query}'")
    print("-"*80)
    
    results = search_similar_chunks(query, top_k=3)
    
    for result in results:
        print(f"\n🏆 Rank {result['rank']} | Score: {result['similarity_score']:.4f}")
        print(f"   Document ID: {result['document_id']} | Chunk ID: {result['chunk_id']}")
        print(f"   Text: {result['chunk_text'][:200]}...")
        print()

print("\n" + "="*80)
print("✅ Setup complete! You can now use search_similar_chunks(query, top_k)")
print("="*80)

# ============================================
# BONUS: Interactive Search
# ============================================
def interactive_search():
    """Interactive search loop"""
    print("\n🔍 Interactive Search Mode (type 'quit' to exit)")
    print("-"*80)
    
    while True:
        query = input("\nEnter your query: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not query:
            print("Please enter a valid query.")
            continue
        
        results = search_similar_chunks(query, top_k=3)
        
        print(f"\n📊 Top 3 results for: '{query}'")
        print("-"*80)
        
        for result in results:
            print(f"\n🏆 Rank {result['rank']} | Score: {result['similarity_score']:.4f}")
            print(f"   Doc ID: {result['document_id']} | Chunk ID: {result['chunk_id']}")
            print(f"   {result['chunk_text'][:300]}...")

# Uncomment to run interactive mode
# interactive_search()