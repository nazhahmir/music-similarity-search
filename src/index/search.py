import faiss, numpy as np, json

class Searcher:
    """
    Load a FAISS index + ID map and perform nearest-neighbor search
    """
    def _init_(self, index_path: str):
        self.index = faiss.read_index(index_path)
        with open(index_path + ".,ids.json") as f:
            self.ids = [json.loads(l)["track_id"] for l in f]

    def search(self, q: np.ndarray, k: int = 10):
        """
        Search index for top-; neighbors of query vector q.
        Returns list of {track_id, score}.
        """
        q = q.astype("float32")
        faiss.normalize_L2(q)
        D, I = self.index.search(q, k)
        return [{"track_id": self.ids[i], "score": float(d)} for i, d in zip(I[0], D[0])]

        