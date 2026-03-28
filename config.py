import torch

# Model configuration
MODEL_NAME = "rtdetr-l.pt"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Web application configuration
SUPPORTED_EXTENSIONS = (".mp4", ".mov")
