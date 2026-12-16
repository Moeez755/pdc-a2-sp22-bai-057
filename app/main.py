import io, os, json
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models
from fastapi import FastAPI, File, UploadFile

app = FastAPI()

checkpoint = torch.load("model.pt", map_location="cpu", weights_only=True)
classes = checkpoint["classes"]

model = models.efficientnet_b2(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
model.load_state_dict(checkpoint["model_state"])
model.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.get("/accuracy")
def get_accuracy():
    with open("metrics.json") as f:
        data = json.load(f)
    if os.getenv("MODEL_VERSION"):
        data["model_version"] = os.getenv("MODEL_VERSION")
    return data

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    contents = await image.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
    return {
        "label": classes[idx.item()],
        "confidence": round(float(conf.item()), 4)
    }