import faiss as faiss, numpy as np, pandas as pd, json

def build_index(emb_path: str, out_path: str):
    """
    Build a FAISS HNSW index from stored embeddings.
    Saves the index and a sidecar JSONL file of tracks in order.
    """
    df = pd.read_parquet(emb_path) if emb_path.endswith(".parquet") else pd.read_json(emb_path, lines=True)
    X = np.stack(df["audio_embedding"].to_numpy()).astype("float32")
    faiss.normalize_L2(X)
    d = X.shape[1]
    index = faiss.IndexHNSWFlat(d, 32)
    index.hnsw.efConstuction = 80
    index.add(X)
    faiss.write_index(index, out_path)
    df[["track_id"]].to_json(out_path + ".ids.json", orient="records", lines=True)
