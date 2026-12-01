"""Flower classifier demo (ViT-Tiny, transfer learning).

Run locally:
    pip install -r requirements.txt
    python app.py
Expects the fine-tuned weights at weights/vit_full_best.pth
"""
import os

import gradio as gr
import timm
import torch
from torchvision import transforms

CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]  # alphabetical, same as training
WEIGHTS = os.path.join("weights", "vit_full_best.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=len(CLASS_NAMES))
model.load_state_dict(torch.load(WEIGHTS, map_location=device))
model.to(device).eval()

# Same preprocessing as the evaluation transform used in the notebook
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])


def predict(img):
    if img is None:
        return None
    x = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}


examples = [
    os.path.join("examples", f"{name}.jpg")
    for name in CLASS_NAMES
    if os.path.exists(os.path.join("examples", f"{name}.jpg"))
]

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a flower photo"),
    outputs=gr.Label(num_top_classes=5, label="Prediction"),
    title="Flower Classifier (ViT-Tiny, transfer learning)",
    description=(
        "Fine-tuned Vision Transformer for 5 flower types: daisy, dandelion, roses, "
        "sunflowers, tulips. The model only knows these 5 classes and always picks one "
        "of them, even for images that are not flowers."
    ),
    examples=examples or None,
)

if __name__ == "__main__":
    demo.launch()
