"""DenseNet121 NIH ChestX-ray14 pneumonia pilot using available PNGs only. Run with --help."""
import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn import metrics
from sklearn.model_selection import train_test_split


def read_data(root, seed):
    csv_path = root / "Data_Entry_2017.csv"
    if not csv_path.exists():
        csv_path = root / "Data_Entry_2017_v2020.csv"
    columns = ["Image Index", "Finding Labels", "Patient ID"]
    frame = pd.read_csv(csv_path, usecols=columns, dtype=str).set_index("Image Index",
                                                                       verify_integrity=True)
    if frame.isna().any().any():
        raise ValueError("Missing patient ID or finding labels in metadata.")
    frame["label"] = frame["Finding Labels"].map(lambda s: int("Pneumonia" in s.split("|")))

    image_dir = root / "images"
    paths = {}
    for path in image_dir.rglob("*.png"):
        if path.name in paths:
            raise ValueError(f"Duplicate image filename: {path.name}")
        paths[path.name] = path

    sets = []
    missing = []
    for filename in ("train_val_list.txt", "test_list.txt"):
        names = (root / filename).read_text().splitlines()
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate entries in {filename}")
        subset = frame.loc[names].copy()
        subset["path"] = subset.index.map(paths)
        absent = subset.index[subset.path.isna()]
        print(f"{filename}: found {len(names)-len(absent)}/{len(names)} PNGs")
        missing.extend(absent)
        sets.append(subset.dropna(subset=["path"]))
    if missing:
        print(f"Subset run: excluding {len(missing)} unavailable image files.")
    pool, test = sets
    if set(pool["Patient ID"]) & set(test["Patient ID"]):
        raise ValueError("Official train/test lists contain overlapping patients.")
    if pool.empty or test.empty:
        raise ValueError("Upload images from both official lists before training.")
    patients = pool.groupby("Patient ID").label.max()
    train_ids, val_ids = train_test_split(patients.index, test_size=0.15,
                                          stratify=patients, random_state=seed)
    splits = dict(train=pool[pool["Patient ID"].isin(train_ids)],
                  val=pool[pool["Patient ID"].isin(val_ids)], test=test)
    for name, part in splits.items():
        print(f"{name}: {len(part)} images, {part['Patient ID'].nunique()} patients, "
              f"{part.label.sum()} pneumonia-positive images")
        if part.label.nunique() != 2:
            raise ValueError(f"{name} requires both classes.")
    return splits


class ChestImages:
    def __init__(self, frame, transform):
        self.paths = frame.path.tolist()
        self.labels = frame.label.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.labels[index]


def evaluate(model, loader, device):
    import torch
    model.eval()
    labels, scores = [], []
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device)).flatten()
            scores.extend(logits.sigmoid().cpu().tolist())
            labels.extend(targets.tolist())
    return np.array(labels), np.array(scores)


def initialize_model(args):
    """Only read local weights. Never request network access on the GPU node."""
    import torch
    from torchvision import models

    model = models.densenet121(weights=None)
    filename = "densenet121-a639ec97.pth"
    path = args.weights
    if path is None and not args.from_scratch:
        candidates = [Path(__file__).resolve().parent / filename,
                      Path(torch.hub.get_dir()) / "checkpoints" / filename]
        path = next((p for p in candidates if p.is_file()), None)
    init = "random (from scratch)"
    if path is not None:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if not digest.hexdigest().startswith("a639ec97"):
            raise ValueError(f"Unexpected weights: {path}. Supply the official {filename}.")
        state = torch.load(path, map_location="cpu", weights_only=True)
        # Older DenseNet checkpoints use names like norm.1.weight instead of norm1.weight.
        for key in list(state):
            current = re.sub(r"(denselayer[0-9]+\.(?:conv|norm|relu))\.([12])\.",
                             r"\1\2.", key)
            if current != key:
                state[current] = state.pop(key)
        model.load_state_dict(state)
        init = "ImageNet-1K V1: " + digest.hexdigest()
    print("Initialization:", init, flush=True)
    return model, init


def performance(y, scores, threshold):
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    precision, recall, _ = metrics.precision_recall_curve(y, scores)
    return dict(images=len(y), positives=int(y.sum()), prevalence=float(y.mean()),
                threshold=threshold, TN=tn, FP=fp, FN=fn, TP=tp,
                accuracy=(tp+tn)/len(y), balanced_accuracy=metrics.balanced_accuracy_score(y, pred),
                sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                precision=tp/(tp+fp) if tp+fp else None,
                NPV=tn/(tn+fn) if tn+fn else None, F1=metrics.f1_score(y, pred),
                MCC=metrics.matthews_corrcoef(y, pred), ROC_AUC=roc_auc_score(y, scores),
                average_precision=average_precision_score(y, scores),
                PR_AUC_trapezoidal=metrics.auc(recall, precision),
                brier_score=metrics.brier_score_loss(y, scores))


def save_evaluation(run, name, frame, y, scores, threshold):
    summary = performance(y, scores, threshold)
    pred = (scores >= threshold).astype(int)
    frame[["Patient ID", "label"]].assign(score=scores, prediction=pred).to_csv(
        run / f"{name}_predictions.csv")
    (run / f"{name}_metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    report = metrics.classification_report(y, pred, target_names=["Other", "Pneumonia"],
                                           zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(run / f"{name}_classification_report.csv")
    print(name.upper(), json.dumps(summary, indent=2), flush=True)
    fpr, tpr, roc_thresholds = metrics.roc_curve(y, scores)
    precision, recall, pr_thresholds = metrics.precision_recall_curve(y, scores)
    pd.DataFrame(dict(fpr=fpr, tpr=tpr, threshold=roc_thresholds)).to_csv(
        run / f"{name}_roc.csv", index=False)
    pd.DataFrame(dict(recall=recall, precision=precision,
                      threshold=np.append(pr_thresholds, np.nan))).to_csv(
        run / f"{name}_pr.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib for PNG plots. Curve coordinates were saved as CSV.")
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    metrics.ConfusionMatrixDisplay.from_predictions(
        y, pred, display_labels=["Other", "Pneumonia"], ax=axes[0], colorbar=False)
    axes[0].set_title(f"Confusion matrix at {threshold:g}")
    axes[1].plot(fpr, tpr)
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate",
                title=f"ROC AUC {summary['ROC_AUC']:.3f}")
    axes[2].step(recall, precision, where="post")
    axes[2].axhline(y.mean(), linestyle="--", color="gray")
    axes[2].set(xlabel="Recall", ylabel="Precision",
                title=f"Average precision {summary['average_precision']:.3f}")
    fig.suptitle(name.capitalize() + " evaluation")
    fig.tight_layout()
    fig.savefig(run / f"{name}_evaluation.png", dpi=160)
    plt.close(fig)


def train(args, splits):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import transforms

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(device), flush=True)
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    loaders = {name: DataLoader(ChestImages(part, transform), batch_size=args.batch_size,
                                shuffle=name == "train", num_workers=args.workers,
                                pin_memory=device.type == "cuda")
               for name, part in splits.items()}
    model, initialization = initialize_model(args)
    model.classifier = nn.Linear(model.classifier.in_features, 1)
    model.to(device)
    labels = splits["train"].label
    ratio = float((labels == 0).sum() / labels.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([ratio], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    run = args.output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True)
    print("Output:", run.resolve(), flush=True)
    manifest = pd.concat([p.assign(split=n) for n, p in splits.items()])
    manifest[["Patient ID", "label", "split"]].to_csv(run / "splits.csv")
    history = []
    best_ap = -1.
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for images, targets in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device)).flatten()
            loss = loss_fn(logits, targets.to(device).float())
            loss.backward()
            optimizer.step()
            total += loss.item() * len(targets)
        y, scores = evaluate(model, loaders["val"], device)
        ap = float(average_precision_score(y, scores))
        print(f"Epoch {epoch}/{args.epochs}: loss={total/len(labels):.4f}, val AP={ap:.4f}",
              flush=True)
        history.append(dict(epoch=epoch, train_weighted_BCE=total/len(labels),
                            val_AP=ap, val_ROC_AUC=roc_auc_score(y, scores)))
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        if ap > best_ap:
            best_epoch = epoch
            best_ap = ap
            torch.save(model.state_dict(), run / "best_densenet121.pt")
    model.load_state_dict(torch.load(run / "best_densenet121.pt", map_location=device,
                                     weights_only=True))
    settings = dict(train_positive_weight=ratio, learning_rate=1e-4, architecture="densenet121", image_size=224, initialization=initialization, best_epoch=best_epoch,
                    best_validation_AP=best_ap, seed=args.seed, epochs=args.epochs,
                    threshold=args.threshold, batch_size=args.batch_size, workers=args.workers)
    (run / "run_settings.json").write_text(json.dumps(settings, indent=2))
    for name in ("val", "test"):
        y, scores = evaluate(model, loaders[name], device)
        save_evaluation(run, name, splits[name], y, scores, args.threshold)
    print("Results saved to", run.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/home/fbks/storage0/NIH_ChestXray14"))
    parser.add_argument("--output", type=Path, default=Path("densenet121_runs"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true", help="Check data without training")
    parser.add_argument("--threshold", type=float, default=0.5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weights", type=Path, help="Local official densenet121-a639ec97.pth")
    group.add_argument("--from-scratch", action="store_true", help="Use random initial weights")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1.")
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("Epochs and batch size must be positive; workers must be nonnegative.")
    try:
        splits = read_data(args.data, args.seed)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Data check failed: {error}\n")
    if not args.check_only:
        train(args, splits)
