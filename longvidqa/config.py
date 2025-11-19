from pathlib import Path
import torch

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Models
TEXT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384d
FRAME_EMBED_MODEL = ("ViT-B-32", "openai")                   # (name, pretrained) 512d
WHISPER_MODEL = "small"                                      # "tiny","base","small","medium","large"

# Chunking
MAX_CHUNK_SEC = 40.0
MIN_CHUNK_SEC = 20.0
STRIDE_SEC    = 15.0
SENTENCE_GAP_SEC = 0.6
SHOT_SNAP_SEC = 1.5

# Frame sampling
FRAMES_PER_SEG = 1   # center frame per segment

# Retrieval
FUSION_W_TEXT  = 0.7
FUSION_W_FRAME = 0.3
TOPK = 8

# Answering (extractive baseline)
MAX_ANSWER_SENTENCES = 3

# Default workspace
DEFAULT_WORKDIR = Path("./workspace_longvidqa")
