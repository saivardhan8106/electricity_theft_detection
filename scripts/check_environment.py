
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
import torch
import flwr
import opacus

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("Machine architecture:", platform.machine())
print("NumPy:", np.__version__)
print("pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("PyTorch:", torch.__version__)
print("Flower:", flwr.__version__)
print("Opacus:", opacus.__version__)

print("\nCUDA available:", torch.cuda.is_available())

mps_available = (
    hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
)

print("Apple MPS available:", mps_available)

device = torch.device(
    "mps" if mps_available
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Selected test device:", device)

x = torch.randn(4, 3, device=device)
y = x * 2

print("Tensor test successful:", y.shape)
