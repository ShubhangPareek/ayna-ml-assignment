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
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "purple": (128, 0, 128),
    "orange": (255, 165, 0),
}

# =========================
# LOAD MODEL (match training)
# =========================
print(f"🔍 Loading model from: {MODEL_PATH}")

model = smp.UnetPlusPlus(
    encoder_name="resnet18",        # must match training
    encoder_weights=None,
    in_channels=4,                  # must match training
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

    # Load and preprocess image
    img = Image.open(polygon_path).convert("RGB").resize((128, 128))
    img_array = np.array(img) / 255.0  # shape (H, W, 3)

    # Add extra channel (zeros) to match in_channels=4
    extra_channel = np.zeros((img_array.shape[0], img_array.shape[1], 1), dtype=np.float32)
    img_array_4ch = np.concatenate([img_array, extra_channel], axis=2)

    img_tensor = torch.tensor(img_array_4ch, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(img_tensor).squeeze(0).permute(1, 2, 0).cpu().numpy()

    pred = np.clip(pred, 0, 1)
    pred[np.linalg.norm(pred, axis=2) < 0.2] = 1.0  # white background

    target_rgb = np.array(COLOR_MAP[color_name]) / 255.0
    mask = np.linalg.norm(pred - [1, 1, 1], axis=2) > 0.05
    colored_pred = np.ones_like(pred)
    colored_pred[mask] = target_rgb

    fig, axs = plt.subplots(1, 2, figsize=(6, 3))
    axs[0].imshow(img)
    axs[0].set_title("Input Polygon")
    axs[0].axis("off")
    axs[1].imshow(colored_pred)
    axs[1].set_title(f"Predicted: {color_name}")
    axs[1].axis("off")
    plt.show()

# =========================
# TEST
# =========================
if __name__ == "__main__":
    polygon_image_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "test_data", "star.png"))
    predict_polygon(polygon_image_path, "yellow")