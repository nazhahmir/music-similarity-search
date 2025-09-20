import numpy as np, librosa

def load_mono(path: str, sr: int = 48000):
    """
    Load an audio file in mono at a target sample rate and normalize amplitude.
    Returns (waveform, sample_rate).
    """
    y, _ = librosa.load(path, sr=sr, mono=True)
    y = librosa.util.normalize(y)
    return y, sr

def chunk_audio(y: np.ndarray, sr: int, secs: int = 10, hop_secs: int = 5):
    """
    Split an audio waveform into overlapping chunks of length `secs`,
    stepping by `hop_secs`. Fallback: return entire waveform if shorter.
    """
    n = int(secs * sr); h = int(hop_secs * sr)
    starts = range(0, max(1, len(y) - n+1), h)
    chunks = [y[s:s+n] for s in starts]
    return chunks or [y]