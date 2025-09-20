# music-similarity-search (WIP)

End-to-end scaffold for music similarity search.  
This project uses CLAP embeddings and FAISS to build an index of audio tracks and retrieve similar-sounding music.  

At this stage, the repository is a **work in progress**:  
- Basic project structure and configuration are in place.  
- CLAP backend is scaffolded (currently with a deterministic fallback until model wiring is completed).  
- Utilities for audio loading, chunking, and embedding pooling are implemented.  
- FAISS index building and search wrappers are included.  

Future updates will wire in real CLAP embeddings, evaluation metrics, and a FastAPI service for interactive search.  

---

## Features (so far)
- **Configurable setup**: `configs/model.yaml` defines model, sample rate, chunking, pooling, and device.  
- **Reproducible pipeline**: deterministic fallback embeddings make the pipeline runnable today.  
- **FAISS index**: efficient similarity search over audio embeddings.  
- **Modular code**: utilities, embedding, and index logic separated for clarity.  

---

## Development Setup
```bash
# create and activate environment
conda create -n se311 python=3.11
conda activate se311

# install dependencies
pip install -r requirements.txt
