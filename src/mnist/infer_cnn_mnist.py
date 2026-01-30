import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model import SimpleMNISTCNN


def load_model(ckpt_path: str, device: torch.device) -> SimpleMNISTCNN:
    ckpt = torch.load(ckpt_path, map_location=device)
    model = SimpleMNISTCNN().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def preprocess_image(img_path: Path, invert: bool) -> torch.Tensor:
    img = Image.open(img_path).convert("L")  # grayscale
    if invert:
        img = Image.eval(img, lambda p: 255 - p)

    tfm = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    x = tfm(img).unsqueeze(0)  # [1,1,28,28]
    return x


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="runs/mnist_cnn/best.pt")
    ap.add_argument("--source", type=str, required=True, help="image file or folder")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--invert", action="store_true", help="use if your digit is black-on-white")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    model = load_model(args.ckpt, device)

    src = Path(args.source)
    img_list = []
    if src.is_file():
        img_list = [src]
    else:
        img_list = sorted([p for p in src.glob("*") if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp"]])

    if not img_list:
        raise SystemExit(f"No images found in: {src}")

    for p in img_list:
        x = preprocess_image(p, invert=args.invert).to(device)
        logits = model(x)
        pred = int(logits.argmax(dim=1).item())
        print(f"{p.name}\t->\t{pred}")


if __name__ == "__main__":
    main()
