import sys
import torch
import torchvision
import numpy as np
import pandas as pd
import sklearn
import cv2
from PIL import Image

print("=" * 60)
print("PNEUMONIA CNN - ENVIRONMENT CHECK")
print("=" * 60)
print("Python      :", sys.version.split()[0])
print("PyTorch     :", torch.__version__)
print("Torchvision :", torchvision.__version__)
print("NumPy       :", np.__version__)
print("Pandas      :", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("OpenCV      :", cv2.__version__)
print("Pillow      :", Image.__version__ if hasattr(Image, "__version__") else "installed")
print("CUDA        :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         :", torch.cuda.get_device_name(0))
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("Tensor test:\n", x * 2)
print("Environment check completed.")
