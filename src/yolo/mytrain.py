from ultralytics import YOLO
import torch
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = ROOT / "data/yolo/my_dataset/data.yaml"
WEIGHTS_PATH = ROOT / "runs/detect/train3/weights/best.pt"  ## 可修改模型地址

def main():

    model = YOLO("yolo11s.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=-1,
        cache='ram',
        workers=2,
    )

if __name__ == "__main__":
    main()