# =========================
# 1. Imports & Config
# =========================
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import segmentation_models_pytorch as smp

# Paths
MODEL_PATH = os.path.join("models", "unetpp_polygon.pth")
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Colors
COLOR_MAP = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "purple": (128, 0, 128),
    "orange": (255, 165, 0),
}

# =========================
# 2. Load Model
# =========================
print(f"🔍 Loading model from: {MODEL_PATH}")

model = smp.UnetPlusPlus(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=4,
    classes=3
).to(DEVICE)

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model.eval()

# =========================
# 3. Preprocessing
# =========================
def preprocess_image(polygon_path, color_name):
    if color_name not in COLOR_MAP:
        raise ValueError(f"Invalid color name: {color_name}")

    # Load grayscale polygon
    img_gray = Image.open(polygon_path).convert("L").resize((128, 128))
    img_gray_tensor = torch.tensor(np.array(img_gray) / 255.0, dtype=torch.float32).unsqueeze(0)

    # Color vector
    target_rgb = np.array(COLOR_MAP[color_name]) / 255.0
    color_vec = torch.tensor(target_rgb, dtype=torch.float32).view(3, 1, 1)
    color_vec = color_vec.expand(3, 128, 128)

    # Combine → (4, 128, 128)
    input_combined = torch.cat([img_gray_tensor, color_vec], dim=0).unsqueeze(0)
    return input_combined.to(DEVICE), img_gray

# =========================
# 4. Prediction Function
# =========================
def predict_and_save(polygon_path, color_name):
    img_tensor, img_gray = preprocess_image(polygon_path, color_name)

    with torch.no_grad():
        pred = model(img_tensor).squeeze(0).permute(1, 2, 0).cpu().numpy()

    pred = np.clip(pred, 0, 1)
    pred[np.linalg.norm(pred, axis=2) < 0.2] = 1.0  # white background

    # Save predicted image only
    shape_name = os.path.splitext(os.path.basename(polygon_path))[0]
    save_path_pred = os.path.join(RESULTS_DIR, f"{shape_name}_{color_name}_pred.png")
    plt.imsave(save_path_pred, pred)

    # Save side-by-side figure
    fig, axs = plt.subplots(1, 2, figsize=(6, 3))
    axs[0].imshow(img_gray, cmap="gray")
    axs[0].set_title("Input Polygon")
    axs[0].axis("off")
    axs[1].imshow(pred)
    axs[1].set_title(f"Predicted: {color_name}")
    axs[1].axis("off")
    save_path_fig = os.path.join(RESULTS_DIR, f"{shape_name}_{color_name}_comparison.png")
    plt.savefig(save_path_fig, bbox_inches='tight')
    plt.show()

    print(f"✅ Saved predicted image: {save_path_pred}")
    print(f"✅ Saved comparison figure: {save_path_fig}")

# =========================
# 5. Test Cases
# =========================
test_cases = [
    ("dataset/validation/inputs/star.png", "yellow"),
    ("dataset/validation/inputs/star.png", "red"),
    ("dataset/validation/inputs/square.png", "blue"),
    ("dataset/validation/inputs/square.png", "green"),
    ("dataset/validation/inputs/triangle.png", "purple"),
    ("dataset/validation/inputs/triangle.png", "orange"),
]

for img_path, color in test_cases:
    predict_and_save(img_path, color)