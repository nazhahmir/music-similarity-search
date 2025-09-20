import numpy as np, torch
from dataclasses import dataclass

@dataclass
class ClapConfig:
    """
    Configuration for the CLAP embedder (sample rate, device, checkpoint).
    """
    sample_rate: int = 48000
    device: str = "auto" # "cuda" | "cpu" | "auto"
    checkpoint: str = "clap-htsat-unfused"

class ClapEmbedder:
    """
    CLAP audio embedding wrapper.

    NOTE: Day 1 uses a deterministic fallback embedding so the pipeline runs
    end-to-end before wiring the real laion-clap forward pass.
    Replace the TODO section with actual model load + inference when ready.
    """
    def _init_(self, cfg: ClapConfig = ClapConfig(), dim: int = 512):
        self.cfg = cfg
        self.dim = dim
        dev = torch.device(
            "cuda" if torch.cuda.is_available() and cfg.device in ("auto","cuda") else "cpu"
            )
        self.device = dev

        self.model = None
        self.ok = False
        try:
            # --- TODO: replace with real laion-clap load ---
            # from laion_clap import CLAP_Module
            # self.model = CLAP_Module(enable_fusion=False, amodel='HTSAT-base')  # or tiny/base per ckpt
            # self.model = self.model.to(self.device)
            # self.model.load_ckpt(<path_or_hf_repo>)
            # self.model.eval()
            # self.dim = <true embedding dim from model>
            # ----------------------------------------------
            self.ok = False  # set to True once wired
        except Exception:
            self.ok = False

        #seeded RNG for stable fallback
        self._rmg = np.random.RandomState(42)

    def encode_chunk(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """
        Convert a single audio chunk into an embedding.
        - If CLAP is loaded: forward pass through model.
        - If fallback: returns deterministic pseudo-vector.
        - Output: float32 numpy vector of dimension self.dim.
        """
        if self.ok and self.model is not None:
            # --- TODO: replace with real laion-clap forward ---
            # wav_t = torch.from_numpy(wav).float().to(self.device).unsqueeze(0)  # [1, T]
            # emb = self.model.get_audio_embedding_from_data(x=wav_t, sr=sr, use_tensor=True)  # shape [1, D]
            # v = emb.detach().cpu().numpy()[0]
            # ----------------------------------------------
            raise NotImplementedError("Wire laion-clap forward pass here")
        # Fallback: deterministic pseudo-embedding with energy/BPM hint
        feat = np.abs(np.fft.rfft(wav, n=min(len(wav), 48000))).mean()
        v = self._rng.randn(self.dim).astype("float32")
        v[0] = float(feat)
        return v
    
    def pool_track(self, mats: np.ndarray, pooling: str = "mean") -> np.ndarray:
        """
        Pool chunk embeddings into a single track-level embedding.
        - Supports 'mean' or 'mean+max' pooling.
        - Applies L2 normalization to stabilize similarity metrics.
        """
        if pooling == "mean":
            v = mats.mean(0)
        elif pooling == "mean+max":
            v = np.concatenate([mats.mean(0), mats.max(0)], axis=0) #doubles the dimension, FAISS index must match
        else:
            v = mats.mean(0)
        #L2 norm
        n = np.linalg.norm(v) + 1e-9
        return (v / n).astype("float32")



    


