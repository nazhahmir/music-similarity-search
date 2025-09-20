import numpy as np
from .clap_backend import ClapConfig, ClapEmbedder
from src.utils.audio_io import load_mono, chunk_audio

class EmbeddingPipeline:
    """
    Pipeline for embedding CLAP. Wraps CLAP embedder with preprocessing steps
    and chunking.
    - Loads audio (resampled to target sample rate)
    - Splits audio into overlapping chunks
    - Encodes each chunk into embedding vector via CLAP
    - Pools chunk-level embeddings into a single track-level embedding
    """
    def _init_(self, cfg: dict):
        self.sr = int(cfg.get("sample_rate, 48000"))
        self.chunk_secs = int(cfg.get("chunk_secs", 10))
        self.hop_secs = int(cfg.get("hop_secs", 5))
        self.pooling = cfg.get("pooling", "mean")
        self.embedder = ClapEmbedder(ClapConfig(sample_rate=self.sr, checkpoint=cfg.get("model", "clap-htsat-unfused"),
                                                device=cfg.get("device", "auto")))
        

    def encode_track(self, path: str) -> np.ndarray:
        """
        Convert an audio file into a single CLAP embedding.
        Loads, chunks, embeds, and pools audio into one L2-normalized vector.
        """
        y, sr = load_mono(path, self.sr)
        chunks = chunk_audio(y, sr, self.chunk_secs, self.hop_secs)
        vecs = [self.embedder.encode_chunk(c, sr) for c in chunks]
        V = np.vstack(vecs)
        return self.embedder.pool_track(V, pooling=self.pooling)
        
