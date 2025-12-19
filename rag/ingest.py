import pandas as pd
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DATA_PATH = "data/amazon.csv"
INDEX_PATH = "rag/faiss.index"
META_PATH = "rag/metadata.pkl"

def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    all_chunks = []

    print("Preparing and chunking text...")
    for _, row in tqdm(df.iterrows(), total=len(df)):

        product_name = str(row.get("product_name", ""))
        category = str(row.get("category", ""))
        about_product = str(row.get("about_product", ""))
        review_title = str(row.get("review_title", ""))
        review_content = str(row.get("review_content", ""))

        # Build structured, human-readable text
        base_text = f"""
        Product Name: {product_name}
        Category: {category}

        Product Description:
        {about_product}
        """

        chunks = chunk_text(base_text)
        all_chunks.extend(chunks)

    print(f"Total chunks created: {len(all_chunks)}")

    # -----------------------------
    # Embedding
    # -----------------------------
    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating embeddings...")
    embeddings = embedder.encode(
        all_chunks,
        show_progress_bar=True,
        batch_size=64
    )

    embeddings = embeddings.astype("float32")

    # -----------------------------
    # FAISS Index
    # -----------------------------
    print("Building FAISS index...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)

    # -----------------------------
    # Save Metadata
    # -----------------------------
    with open(META_PATH, "wb") as f:
        pickle.dump(all_chunks, f)

    print("✅ RAG ingestion complete")
    print(f"FAISS index saved to: {INDEX_PATH}")
    print(f"Metadata saved to: {META_PATH}")

if __name__ == "__main__":
    main()
