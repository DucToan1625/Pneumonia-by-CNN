import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from model import PneumoniaCNN
from config import MODEL_DIR

st.set_page_config(page_title="Pneumonia CNN", page_icon="🩻", layout="centered")
st.title("Nhan dang viem phoi tren anh X-quang")
st.warning("Cong cu hoc tap/nghien cuu, khong dung de chan doan hoac quyet dinh dieu tri.")
uploaded = st.file_uploader("Tai anh X-quang nguc", type=["jpg", "jpeg", "png"])

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = MODEL_DIR / "best_model.pth"
    if not path.exists():
        return None, None, None
    ckpt = torch.load(path, map_location=device)
    classes = ckpt.get("classes", ["NORMAL", "PNEUMONIA"])
    model = PneumoniaCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, device, ckpt

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Anh da tai len", use_container_width=True)
    model, device, ckpt = load_model()
    if model is None:
        st.error("Chua co models/best_model.pth. Hay huan luyen mo hinh truoc.")
    elif st.button("Phan tich anh"):
        size = ckpt.get("image_size", 224)
        tfm = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        x = tfm(image).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].cpu()
        idx = int(probs.argmax())
        classes = ckpt.get("classes", ["NORMAL", "PNEUMONIA"])
        st.subheader("Ket qua mo hinh: " + classes[idx])
        st.write({name: f"{float(prob):.2%}" for name, prob in zip(classes, probs)})
        st.caption("Diem so cua mo hinh khong dong nghia voi xac suat chan doan da duoc hieu chuan.")
