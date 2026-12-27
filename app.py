import os

import gradio as gr
import torch
import torch.nn.functional as F
from google import genai
from PIL import Image
from torchvision import transforms


# Gemini credentials are supplied through the hosting environment.
api_key = os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=api_key) if api_key else None


class AlzheimerCNN(torch.nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(16, 32, 3, padding=1)
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.fc1 = torch.nn.Linear(32 * 32 * 32, 64)
        self.fc2 = torch.nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 32 * 32)
        return self.fc2(F.relu(self.fc1(x)))


class BrainHemorrhageCNN(torch.nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(16, 32, 3, padding=1)
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.dropout = torch.nn.Dropout(0.5)
        self.fc1 = torch.nn.Linear(32 * 16 * 16, 64)
        self.fc2 = torch.nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 16 * 16)
        return self.fc2(F.relu(self.dropout(x)))


class StrokeCTCNN(torch.nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(16, 32, 3, padding=1)
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.fc1 = torch.nn.Linear(32 * 32 * 32, 64)
        self.fc2 = torch.nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 32 * 32)
        return self.fc2(F.relu(self.fc1(x)))


class BrainTumorCNN(torch.nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(16, 32, 3, padding=1)
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.fc1 = torch.nn.Linear(32 * 32 * 32, 64)
        self.fc2 = torch.nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 32 * 32)
        return self.fc2(F.relu(self.fc1(x)))


# Three models expect 128x128 input; the hemorrhage model expects 64x64.
standard_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])
hemorrhage_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_class, weights_path):
    model = model_class().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


alz_model = load_model(AlzheimerCNN, "alzmodel.pth")
brainh_model = load_model(BrainHemorrhageCNN, "brainham.pth")
brainst_model = load_model(StrokeCTCNN, "brainst_model.pth")
braint_model = load_model(BrainTumorCNN, "braintmodel.pth")


def predict(disorder, image):
    if image is None:
        return "Please upload a brain scan image."
    if disorder not in {"Alzheimer", "Brain Hemorrhage", "Brain Stroke", "Brain Tumor"}:
        return "Please select a disorder before running a prediction."

    try:
        transform = hemorrhage_transform if disorder == "Brain Hemorrhage" else standard_transform
        img = Image.open(image).convert("L")
        img_tensor = transform(img).unsqueeze(0).to(device)

        if disorder == "Alzheimer":
            outputs = alz_model(img_tensor)
            class_names = ["Non Demented", "Demented"]
        elif disorder == "Brain Hemorrhage":
            outputs = brainh_model(img_tensor)
            class_names = ["Normal", "Hemorrhagic"]
        elif disorder == "Brain Stroke":
            outputs = brainst_model(img_tensor)
            class_names = ["Bleeding", "Ischemia", "Normal"]
        else:
            outputs = braint_model(img_tensor)
            class_names = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

        probs = torch.softmax(outputs, dim=1)[0]
        label = class_names[torch.argmax(probs).item()]
        return (
            f"Educational demo prediction: {label}\n\n"
            "This result is not a medical diagnosis. Consult a qualified healthcare professional."
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return f"Could not process this image: {exc}"


def chat_with_gemini(user_input, history=None):
    if not user_input or not user_input.strip():
        return "Enter a question first."
    if gemini_client is None:
        return "Chat is unavailable: configure GEMINI_API_KEY in the environment."

    prompt = (
        "You provide general educational information about neurological topics. "
        "Do not diagnose, recommend treatment, or present yourself as a clinician. "
        "Remind users that this is educational information, not a medical diagnosis. "
        "For symptoms or urgent concerns, advise contacting a qualified healthcare professional.\n\n"
        f"Question: {user_input}"
    )
    try:
        response = gemini_client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
        )
        return response.text or "The model returned an empty response."
    except Exception:
        return "Gemini is temporarily unavailable. Check the API configuration and try again."


with gr.Blocks(theme=gr.themes.Base(), title="NeuroAI Educational Demo") as demo:
    gr.Markdown(
        "## NeuroAI: Brain Scan Classification\n"
        "**Educational demo, not a medical diagnosis.** Predictions are experimental "
        "and must not be used for clinical decisions."
    )
    with gr.Tab("Brain Scan Classifier"):
        disorder_input = gr.Dropdown(
            ["Alzheimer", "Brain Hemorrhage", "Brain Stroke", "Brain Tumor"],
            label="Select classification task",
        )
        image_input = gr.Image(type="filepath", label="Upload a brain scan")
        output_text = gr.Textbox(label="Educational demo output")
        gr.Button("Run demo").click(
            fn=predict, inputs=[disorder_input, image_input], outputs=output_text
        )

    with gr.Tab("Educational Q&A"):
        gr.Markdown("General educational information only; this is not medical advice or diagnosis.")
        gr.ChatInterface(fn=chat_with_gemini)


if __name__ == "__main__":
    demo.launch()
