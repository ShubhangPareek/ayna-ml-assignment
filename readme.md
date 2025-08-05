# 🖌️ Ayna ML Assignment – Colored Polygon Generator (UNet++)

## 📌 Overview
This project implements a **UNet++ deep learning model** from scratch in **PyTorch** to generate a colored polygon image given:
1. A **polygon outline image** (e.g., triangle, square, star).
2. A **color name** (e.g., `"red"`, `"yellow"`, `"blue"`).

The model outputs the **same polygon** filled with the given color.  
It was trained **from scratch** with data augmentation, tracked using **Weights & Biases (wandb)**, and evaluated on a custom dataset.

---

## 🎯 Problem Statement
Given:
- **Input:** Polygon outline (grayscale) + Color name
- **Output:** Polygon filled with the specified color

The model must:
- Learn **shape recognition** (polygon type).
- Learn **conditional coloring** based on the color vector input.

---

## 📂 Dataset Structure
The dataset contains **training** and **validation** sets with JSON mappings.

dataset/
│── training/
│   ├── inputs/       # Polygon outlines (PNG)
│   ├── outputs/      # Colored polygons (PNG)
│   ├── data.json     # Maps input polygon + color → output image
│
│── validation/
│   ├── inputs/       # Polygon outlines (PNG)
│   ├── outputs/      # Colored polygons (PNG)
│   ├── data.json

**Sample Data Mapping (`data.json`):**
```json
[
  {
    "input_polygon": "star.png",
    "colour": "yellow",
    "output_image": "star_yellow.png"
  }
]


⸻

📜 Extra Details

🔹 Environment & Dependencies
	•	Python Version: 3.10.12
	•	Core Libraries:
	•	torch – Model training & inference
	•	torchvision – Image preprocessing & transformations
	•	segmentation_models_pytorch – UNet++ implementation
	•	wandb – Experiment tracking
	•	Pillow – Image I/O
	•	numpy – Numerical operations
	•	matplotlib – Visualization

Installation:

pip install torch torchvision segmentation-models-pytorch wandb pillow matplotlib numpy


⸻

🔹 How Color Conditioning Works

The model uses 4-channel input:
	1.	Channel 1: Grayscale polygon image.
	2.	Channels 2-4: RGB color vector (repeated across all pixels).

Example for "yellow":

COLOR_MAP["yellow"] = [1, 1, 0]  # RGB values normalized to [0, 1]

This ensures the model learns the correlation between the input color vector and the filled polygon.

⸻

🔹 How to Run Inference Locally
	1.	Place your test polygon image in a folder (e.g., test_data/).
	2.	Run:

python src/inference_local.py --image test_data/star.png --color yellow

	3.	The script will:
	•	Preprocess the image.
	•	Add the color vector as extra channels.
	•	Pass it through the trained UNet++ model.
	•	Display and/or save the result.

⸻

🔹 Example Output

Input Polygon (Grayscale)	Target Color: Yellow	Predicted Output
	RGB(255, 255, 0)	


⸻

🔹 Notes & Tips
	•	The background is enforced to be white for clarity.
	•	Augmentations (rotations & flips) make the model robust to different orientations.
	•	Gaussian blur in preprocessing smooths sharp edges in the training data.

⸻

🔹 Future Research Directions
	•	Integrating GAN-based refinement for sharper edges.
	•	Adding multi-class color blending for more complex patterns.
	•	Using transformer-based segmentation for improved shape understanding.

⸻

⚙️ Model Architecture

Implemented using segmentation_models_pytorch:
	•	Backbone (Encoder): ResNet-18 (lightweight, faster training)
	•	Input Channels: 4 (1 grayscale + 3 color vector)
	•	Output Channels: 3 (RGB image)
	•	Activation: None (outputs raw pixel values)
	•	Loss Function: MSELoss
	•	Optimizer: Adam
	•	Pretrained Weights: None (trained from scratch)

Input Format:

[ Grayscale Polygon (1 channel) ] + [ Color Vector (3 channels) ]


⸻

📊 Training Details

Parameter	Value
Epochs	350
Batch Size	8
Learning Rate	1e-3
Loss Function	MSELoss
Optimizer	Adam
Image Size	128×128
Augmentations	Horizontal flip, rotation ±15°, Gaussian blur
Device	GPU (CUDA if available)


⸻

🚀 Training Command

python src/training/train_unetpp.py

The script:
	•	Loads dataset from dataset/training & dataset/validation.
	•	Applies augmentations.
	•	Trains for 350 epochs.
	•	Logs losses to wandb.
	•	Saves model to models/unetpp_polygon.pth.

⸻

📈 wandb Experiment Tracking
	•	Project: ayna-unet-colorizer
	•	Run Name: unet++-gpu-train
	•	Metrics: train_loss, val_loss (per epoch)
	•	Checkpoints: Saved to wandb & /models

🔗 wandb Project Link: [Insert link here]

⸻

🧪 Inference & Testing

We provide:
	•	inference_unetpp.ipynb – Notebook for inference testing.
	•	inference_local.py – CLI script for inference.

Example (Notebook):

polygon_image = "dataset/validation/inputs/star.png"
desired_color = "yellow"
run_inference(polygon_image, desired_color)


⸻

🔍 Qualitative Results
	•	Accurately fills polygons with the target color.
	•	Handles rotation and shape variations.
	•	Keeps background white.
	•	Failure modes: occasional blurring at edges for sharp polygons.

⸻

📉 Training & Validation Loss

(Insert wandb loss curve screenshot here)

⸻

💡 Key Learnings
	1.	Multi-input conditioning works well with extra channels.
	2.	Augmentations improve generalization.
	3.	UNet++ provides better edge detail than vanilla UNet.
	4.	MSELoss works but perceptual loss could improve sharpness.

⸻

📌 Possible Improvements
	•	Perceptual Loss (VGG-based).
	•	Synthetic polygon generation for more diverse data.
	•	Attention UNet++ for better edge handling.
	•	Larger backbone (ResNet-50) if GPU allows.

⸻

📦 Deliverables

✅ Code – Training, dataloader, inference scripts
✅ Trained Model – models/unetpp_polygon.pth
✅ Inference Notebook – inference_unetpp.ipynb
✅ wandb Project Link – Provided
✅ README.md – (This document)

⸻

🏁 Conclusion

This project demonstrates a UNet++-based color-conditioned image generation model that learns to fill polygons with the specified color.
It serves as a strong baseline for conditional image-to-image translation tasks.

⸻

Author: Shubhang Pareek
