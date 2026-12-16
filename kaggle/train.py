import os, json, time, random, subprocess
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# --- AUTO-DETECT KAGGLE INPUT PATHS ---
STUDENT_ID = "SP22-BAI-057"
OUT_DIR = Path("/kaggle/working")

def find_file(filename):
    for p in Path("/kaggle/input").rglob(filename):
        return p
    return None

classes_txt = find_file("classes.txt")
if classes_txt is None:
    raise FileNotFoundError("Could not find Food-101 classes.txt under /kaggle/input")
FOOD_DIR = classes_txt.parent.parent  # folder containing meta/ and images/

split_script = find_file("split.py")
cfg_file = find_file("sp22-bai-057.json")
CKPT_DIR = split_script.parent

# Find batches folder (contains init.csv or batch_*.csv)
init_csv = find_file("init.csv")
BATCH_DIR = init_csv.parent if init_csv else Path("/kaggle/input")

print(f"FOOD_DIR={FOOD_DIR}")
print(f"CKPT_DIR={CKPT_DIR}")
print(f"BATCH_DIR={BATCH_DIR}")

# Generate stratified split using split.py and config from checkpoint dataset
subprocess.run(["python", str(split_script), str(cfg_file), str(FOOD_DIR), str(OUT_DIR)], check=True)
classes = sorted([l.strip() for l in open(FOOD_DIR / "meta/classes.txt") if l.strip()])
class_to_idx = {c: i for i, c in enumerate(classes)}

class FoodDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_id, label = self.samples[idx]
        img_path = FOOD_DIR / "images" / f"{img_id}.jpg"
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
test_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

base_train = [(l.strip(), class_to_idx[l.strip().split("/")[0]]) for l in open(OUT_DIR / "train.txt") if l.strip()]
test_samples = [(l.strip(), class_to_idx[l.strip().split("/")[0]]) for l in open(OUT_DIR / "test.txt") if l.strip()]

ckpt_path = CKPT_DIR / "model.pt"
is_retrain = ckpt_path.exists()

model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT if not is_retrain else None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 101)

batch_name = "none"
if is_retrain:
    print("Loading existing checkpoint for retraining...")
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model_state"])

    csv_files = sorted([f for f in BATCH_DIR.glob("*.csv") if f.name != "init.csv"])
    latest_csv = csv_files[-1]
    batch_name = latest_csv.stem
    df = pd.read_csv(latest_csv)
    batch_samples = [(row["image_id"].strip(), class_to_idx[row["label"].strip()]) for _, row in df.iterrows()]

    replay_samples = random.sample(base_train, min(30000, len(base_train)))
    train_samples = batch_samples + replay_samples
    epochs = 5
    lr = 1e-4
else:
    print("Starting initial Part-I training...")
    train_samples = base_train
    epochs = 16
    lr = 3e-4

num_gpus = torch.cuda.device_count()
print(f"Detected GPUs: {num_gpus}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if num_gpus > 1:
    model = nn.DataParallel(model)
model = model.to(device)

train_loader = DataLoader(FoodDataset(train_samples, train_tf), batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
test_loader = DataLoader(FoodDataset(test_samples, test_tf), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
scaler = torch.amp.GradScaler("cuda")

start_time = time.time()
for epoch in range(epochs):
    ep_start = time.time()
    model.train()
    for step, (imgs, labels) in enumerate(train_loader, 1):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            out = model(imgs)
            loss = criterion(out, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % 150 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Step {step}/{len(train_loader)} | Loss: {loss.item():.4f}")
    scheduler.step()
    print(f"Epoch {epoch+1}/{epochs} finished in {time.time() - ep_start:.1f}s")

train_minutes = round((time.time() - start_time) / 60.0, 2)

# Evaluate Top-1 Accuracy on test.txt
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.amp.autocast("cuda"):
            preds = model(imgs).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

accuracy = round(correct / total, 4)
print(f"Test Accuracy: {accuracy} | Total Minutes: {train_minutes}")

raw_model = model.module if hasattr(model, "module") else model
torch.save({"model_state": raw_model.state_dict(), "classes": classes}, OUT_DIR / "model.pt")

if is_retrain and (CKPT_DIR / "metrics.json").exists():
    prev_metrics = json.load(open(CKPT_DIR / "metrics.json"))
    orig_gpus = prev_metrics["gpus"]
    orig_minutes = prev_metrics["train_minutes"]
else:
    orig_gpus = num_gpus
    orig_minutes = train_minutes

metrics = {
    "accuracy": accuracy,
    "model_version": "build-1",
    "trained_on_batch": batch_name,
    "gpus": orig_gpus,
    "train_minutes": orig_minutes,
    "student_id": STUDENT_ID
}
json.dump(metrics, open(OUT_DIR / "metrics.json", "w"), indent=2)