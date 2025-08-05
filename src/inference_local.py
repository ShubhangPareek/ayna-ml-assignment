import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import segmentation_models_pytorch as smp

# =========================
# CONFIG
# =========================
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "unetpp_polygon.pth"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

COLOR_MAP = {
    "red": [1, 0, 0],
    "green": [0, 1, 0],
    "blue": [0, 0, 1],
    "yellow": [1, 1, 0],
    "purple": [0.5, 0, 0.5],
    "orange": [1, 0.5, 0],
    "cyan": [0, 1, 1],
    "magenta": [1, 0, 1]
}

# =========================
# LOAD MODEL
# =========================
print(f"🔍 Loading model from: {MODEL_PATH}")

model = smp.UnetPlusPlus(
    encoder_name="resnet18",        # MATCH TRAINING
    encoder_weights=None,
    in_channels=4,                  # MATCH TRAINING
    classes=3
).to(DEVICE)

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model.eval()

# =========================
# PREDICTION FUNCTION
# =========================
def predict_polygon(polygon_path, color_name):
    if color_name not in COLOR_MAP:
        raise ValueError(f"Color '{color_name}' not in {list(COLOR_MAP.keys())}")

    # Load polygon in grayscale
    img_gray = Image.open(polygon_path).convert("L").resize((128, 128))
    gray_tensor = torch.tensor(np.array(img_gray) / 255.0, dtype=torch.float32).unsqueeze(0)  # (1,H,W)

    # Create constant color channels
    color_vec = torch.tensor(COLOR_MAP[color_name], dtype=torch.float32).view(3, 1, 1)
    color_vec = color_vec.expand(3, 128, 128)  # (3,H,W)

    # Combine to 4-channel input
    input_tensor = torch.cat([gray_tensor, color_vec], dim=0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(input_tensor).squeeze(0).permute(1, 2, 0).cpu().numpy()

    pred = np.clip(pred, 0, 1)

    # Show results
    fig, axs = plt.subplots(1, 2, figsize=(6, 3))
    axs[0].imshow(img_gray, cmap="gray")
    axs[0].set_title("Input Polygon (Gray)")
    axs[0].axis("off")
    axs[1].imshow(pred)
    axs[1].set_title(f"Predicted: {color_name}")
    axs[1].axis("off")
    plt.show()

# =========================
# TEST
# =========================
if __name__ == "__main__":
    polygon_image_path = "../dataset/validation/inputs/star.png"
    predict_polygon(polygon_image_path, "yellow")