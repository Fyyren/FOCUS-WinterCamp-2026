import argparse
import csv
import os
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
from PIL import Image

try:
    import hnswlib
except ImportError as e:
    raise SystemExit(
        "Missing dependency: hnswlib. Install it with: pip install hnswlib"
    ) from e


# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_dinov2(model_name: str, device: torch.device):
    """
    Load DINOv2 backbone via torch.hub.
    Common names: dinov2_vits14 / dinov2_vitb14 / dinov2_vitl14 / dinov2_vitg14
    """
    try:
        model = torch.hub.load("facebookresearch/dinov2", model_name)
    except Exception as e:
        raise SystemExit(
            "Failed to load DINOv2 from torch.hub.\n"
            "Possible reasons: network/proxy.\n"
            "Workaround (offline):\n"
            "  1) git clone https://github.com/facebookresearch/dinov2\n"
            "  2) set --repo_dir to that folder and use source='local' in code.\n"
            f"Original error: {e}"
        )
    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def dinov2_embed(model, x: torch.Tensor) -> torch.Tensor:
    """
    Returns a (B, D) embedding.
    DINOv2 hub backbones usually return a tensor; some variants may return dict.
    We handle both.
    """
    out = model(x)
    if isinstance(out, dict):
        # try common keys
        for k in ["x_norm_clstoken", "cls_token", "embedding"]:
            if k in out:
                out = out[k]
                break
        else:
            # fallback: take first tensor-like value
            out = next(v for v in out.values() if torch.is_tensor(v))
    if out.dim() > 2:
        out = out.flatten(1)
    return out


def imagenet_norm_transform(imgsz: int):
    return transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])


def build_prototypes(feats: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    feats: (N, D) L2-normalized
    labels: (N,)
    returns protos: (C, D) L2-normalized
    """
    device = feats.device
    D = feats.size(1)
    protos = torch.zeros((num_classes, D), device=device)
    counts = torch.zeros((num_classes,), device=device)

    for c in range(num_classes):
        idx = (labels == c).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        protos[c] = feats[idx].mean(dim=0)
        counts[c] = idx.numel()

    protos = F.normalize(protos, dim=1)
    return protos


def zscore(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x - x.mean()) / (x.std() + eps)


def export_noise_grid(img_paths, out_png: Path, n: int = 128, nrow: int = 16):
    """
    Make a montage grid for quick screenshot.
    """
    imgs = []
    for p in img_paths[:n]:
        img = Image.open(p).convert("RGB")
        imgs.append(transforms.ToTensor()(img))
    if not imgs:
        return
    grid = make_grid(imgs, nrow=nrow)
    save_image(grid, out_png)


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="outputs/cleaning")
    ap.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100"])
    ap.add_argument("--data_dir", type=str, default="data/cleaning")
    ap.add_argument("--model", type=str, default="dinov2_vits14",
                    help="dinov2_vits14 / dinov2_vitb14 / dinov2_vitl14 / dinov2_vitg14")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--k", type=int, default=30, help="kNN neighbors (excluding self)")
    ap.add_argument("--alpha", type=float, default=0.5, help="score = alpha*proto + (1-alpha)*knn")
    ap.add_argument("--top_percent", type=float, default=1.0,
                    help="select top p%% suspicious PER CLASS (e.g. 1.0 means 1%% per class)")
    ap.add_argument("--export_max_per_class", type=int, default=200,
                    help="max images exported per class to outputs/noise")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)

    out_dir = Path(args.out_dir)
    noise_dir = out_dir / "noise"
    ensure_dir(out_dir)
    ensure_dir(noise_dir)

    # 1) Load dataset (we use train split to simulate "web noisy dataset")
    tfm = imagenet_norm_transform(args.imgsz)
    raw_tfm = transforms.ToTensor()  # for export (we'll save originals from dataset .data)
    if args.dataset == "cifar10":
        ds = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=tfm)
        num_classes = 10
        class_names = ds.classes
    else:
        ds = datasets.CIFAR100(root=args.data_dir, train=True, download=True, transform=tfm)
        num_classes = 100
        class_names = ds.classes

    # We'll also create a "raw" dataset object to export images easily (no resize/norm)
    if args.dataset == "cifar10":
        ds_raw = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=None)
    else:
        ds_raw = datasets.CIFAR100(root=args.data_dir, train=True, download=True, transform=None)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    # 2) Load DINOv2 and extract embeddings
    model = load_dinov2(args.model, device)

    feats_list = []
    labels_list = []

    print(f"[INFO] Extracting DINOv2 embeddings: model={args.model}, device={device}")
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        emb = dinov2_embed(model, x)
        emb = F.normalize(emb, dim=1)
        feats_list.append(emb.detach().cpu())
        labels_list.append(y.cpu())

    feats = torch.cat(feats_list, dim=0)         # (N, D) on CPU
    labels = torch.cat(labels_list, dim=0)       # (N,)
    N, D = feats.shape
    print(f"[INFO] Embeddings done: N={N}, D={D}")

    # 3) Prototype distance score (on GPU for speed)
    feats_gpu = feats.to(device)
    labels_gpu = labels.to(device)

    protos = build_prototypes(feats_gpu, labels_gpu, num_classes=num_classes)  # (C, D)
    # cosine similarity to its own class prototype
    proto_sim = (feats_gpu * protos[labels_gpu]).sum(dim=1)
    proto_dist = 1.0 - proto_sim  # higher -> more suspicious
    proto_dist = zscore(proto_dist).detach().cpu()

    # 4) kNN label consistency score using hnswlib (cosine space)
    print("[INFO] Building HNSW index for kNN...")
    index = hnswlib.Index(space="cosine", dim=D)
    index.init_index(max_elements=N, ef_construction=200, M=16)
    index.add_items(feats.numpy(), ids=list(range(N)))
    index.set_ef(max(50, args.k + 10))

    print("[INFO] Querying kNN consistency...")
    k_query = args.k + 1  # include self
    batch = 2048
    same_ratio = torch.empty((N,), dtype=torch.float32)

    labels_np = labels.numpy()
    for i in range(0, N, batch):
        j = min(N, i + batch)
        ids, dists = index.knn_query(feats[i:j].numpy(), k=k_query)

        # skip self neighbor at position 0 (usually itself)
        ids = ids[:, 1:]
        # count neighbors with same label
        neigh_labels = labels_np[ids]  # (B, k)
        center_labels = labels_np[i:j].reshape(-1, 1)
        same = (neigh_labels == center_labels).sum(axis=1).astype("float32")
        same_ratio[i:j] = torch.from_numpy(same / float(args.k))

    knn_incons = 1.0 - same_ratio  # higher -> more suspicious
    knn_incons = zscore(knn_incons)

    # suggested label from neighbors majority vote
    # (simple majority)
    print("[INFO] Computing suggested labels...")
    suggested = torch.empty((N,), dtype=torch.long)
    for i in range(0, N, batch):
        j = min(N, i + batch)
        ids, _ = index.knn_query(feats[i:j].numpy(), k=k_query)
        ids = ids[:, 1:]
        neigh_labels = labels_np[ids]
        # majority vote
        # small k => python loop ok
        for b in range(j - i):
            vals, counts = torch.unique(torch.tensor(neigh_labels[b]), return_counts=True)
            suggested[i + b] = vals[counts.argmax()]

    # 5) Final score
    alpha = float(args.alpha)
    score = alpha * proto_dist + (1.0 - alpha) * knn_incons
    score_np = score.numpy()

    # 6) Select suspicious samples per class (top_percent)
    print("[INFO] Selecting suspicious samples per class...")
    selected_ids = []
    per_class_quota = []
    for c in range(num_classes):
        idx = (labels == c).nonzero(as_tuple=True)[0].numpy()
        if idx.size == 0:
            continue
        n_pick = max(1, int(idx.size * (args.top_percent / 100.0)))
        n_pick = min(n_pick, args.export_max_per_class)
        # sort by score desc
        idx_sorted = idx[(-score_np[idx]).argsort()]
        pick = idx_sorted[:n_pick]
        selected_ids.extend(pick.tolist())
        per_class_quota.append((c, idx.size, n_pick))

    # sort selected globally for nicer export
    selected_ids = sorted(selected_ids, key=lambda i: float(score_np[i]), reverse=True)

    # 7) Export images + csv
    csv_path = out_dir / "noise.csv"
    print(f"[INFO] Exporting {len(selected_ids)} images to: {noise_dir}")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "score", "label_id", "label_name", "suggested_id", "suggested_name", "export_path"])
        for rank, i in enumerate(selected_ids):
            img, y = ds_raw[i]  # PIL Image, int label
            y = int(y)
            sug = int(suggested[i].item())
            s = float(score_np[i])
            export_name = f"{rank:05d}_score{s:+.3f}_y{y}_to{sug}.png"
            export_path = noise_dir / export_name
            img.save(export_path)

            w.writerow([i, f"{s:.6f}", y, class_names[y], sug, class_names[sug], str(export_path)])

    # 8) Export a montage image for quick screenshot
    grid_path = out_dir / "noise_grid.png"
    export_noise_grid([Path(row[6]) for row in list(csv.reader(open(csv_path, encoding="utf-8")))[1:]],
                      grid_path, n=128, nrow=16)

    # Summary print
    print("\n[SUMMARY]")
    print(f"  out_dir:        {out_dir}")
    print(f"  noise images:   {noise_dir}")
    print(f"  noise csv:      {csv_path}")
    print(f"  noise grid png: {grid_path}")
    print("  per-class picks (class_id, total, picked):")
    for c, total, picked in per_class_quota[:20]:
        print(f"    {c:3d} ({class_names[c]}): {total} -> {picked}")
    if num_classes > 20:
        print("    ... (more classes omitted)")

    print("\nDone.")


if __name__ == "__main__":
    main()
