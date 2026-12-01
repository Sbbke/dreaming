"""Phase 0: train an intentionally overfit baseline on a few CIFAR-10 animal classes.

Usage:  python baseline.py --config baseline.yaml

Produces in out_dir/seed<seed>/:
  model.pt          weights + the class mapping needed to reuse them in the finetune phase
  history.csv       per-epoch train/val/test loss, acc and gap
  baseline.json     final metrics, including behaviour on unseen classes
"""

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset

import sys

# Make the sibling `dreamreplay` package importable whether this is run from the repo root
# (python dreaming/baseline.py) or from inside dreaming/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from custom_data import load_spec_images  # noqa: E402
from dreamreplay.data import load_splits, make_loader  # noqa: E402
from dreamreplay.models import build_model  # noqa: E402
from dreamreplay.train import build_optimizer, fit  # noqa: E402
from dreamreplay.utils import get_device, load_config, set_seed  # noqa: E402


def select(ds: TensorDataset, classes: list[int], remap: dict[int, int] | None = None) -> TensorDataset:
    """Keep only samples whose label is in `classes`; optionally relabel through `remap`."""
    x, y = ds.tensors
    mask = torch.isin(y, torch.tensor(classes))
    x, y = x[mask], y[mask]
    if remap is not None:
        lut = torch.full((int(y.max()) + 1,), -1, dtype=torch.long)
        for old, new in remap.items():
            if old <= int(y.max()):
                lut[old] = new
        y = lut[y]
    return TensorDataset(x, y)


@torch.no_grad()
def predict(model, ds: TensorDataset, device, bs: int = 1000) -> torch.Tensor:
    """Return softmax probabilities, shape (N, num_known)."""
    model.eval()
    out = []
    for i in range(0, len(ds), bs):
        out.append(F.softmax(model(ds.tensors[0][i : i + bs].to(device)), dim=1).cpu())
    return torch.cat(out)


def confidence_stats(probs: torch.Tensor) -> dict:
    """How confident the model is, regardless of correctness."""
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(1)
    return {
        "n": len(probs),
        "mean_max_prob": probs.max(1).values.mean().item(),
        "mean_entropy": ent.mean().item(),
        "max_entropy": float(torch.log(torch.tensor(float(probs.shape[1])))),
    }


def unseen_report(model, ds, known, names, device) -> dict:
    """For a set of unseen-class images: which known class does the model force them into?"""
    probs = predict(model, ds, device)
    pred = probs.argmax(1)
    dist = torch.bincount(pred, minlength=len(known)).float() / len(pred)
    return {
        **confidence_stats(probs),
        "predicted_as": {names[c]: dist[i].item() for i, c in enumerate(known)},
    }


CIFAR_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline.yaml")
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs (e.g. 3 for a smoke test)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    out = Path(cfg["out_dir"]) / f"seed{cfg['seed']}"  # matches the exp_dir/seed*/history.csv plot layout
    out.mkdir(parents=True, exist_ok=True)

    known = cfg["classes"]["known"]
    remap = {c: i for i, c in enumerate(known)}  # CIFAR id -> 0..K-1 head index
    sp = load_splits(cfg["data"]["name"], cfg["data"]["train_size"], cfg["data"]["val_size"],
                     cfg["data"]["root"], cfg["seed"])

    train = select(sp.train, known, remap)
    val = select(sp.val, known, remap)
    test = select(sp.test, known, remap)
    print(f"known classes: {[CIFAR_NAMES[c] for c in known]}")
    print(f"train={len(train)}  val={len(val)}  test={len(test)}")

    bs = cfg["train"]["batch_size"]
    train_loader = make_loader(train, bs, shuffle=True, seed=cfg["seed"])
    eval_loaders = {
        "train": make_loader(train, 1000, shuffle=False),  # clean (un-shuffled) copy, as fit() expects
        "val": make_loader(val, 1000, shuffle=False),
        "test": make_loader(test, 1000, shuffle=False),
    }

    model = build_model(cfg["model"], sp.in_channels, len(known), sp.image_size).to(device)
    opt = build_optimizer(model, cfg["optimizer"])
    history = fit(model, train_loader, eval_loaders, opt, cfg["train"]["epochs"], device,
                  phase="baseline", log_every=cfg["train"]["log_every"])

    # ---- Final metrics -------------------------------------------------------------------
    # Per-class accuracy on known classes (test set).
    probs = predict(model, test, device)
    y = test.tensors[1]
    pred = probs.argmax(1)
    per_class = {CIFAR_NAMES[c]: (pred[y == i] == i).float().mean().item() for i, c in enumerate(known)}

    # Known-class test confusion matrix (rows = true, cols = predicted).
    k = len(known)
    conf = torch.zeros(k, k, dtype=torch.long)
    for t, p in zip(y, pred):
        conf[t, p] += 1

    # Unseen groups: target ("wolf"), probe (other unseen animals), non-animals.
    report = {"known_per_class_test_acc": per_class,
              "known_test_confusion": conf.tolist(),
              "known_test_confidence": confidence_stats(probs),
              "final": history[-1]}
    # Each entry: report key -> (display name, dataset). Targets come from a CIFAR class or a folder.
    unseen = {}
    for name, spec in cfg["classes"]["targets"].items():
        if spec["source"] in ("folder", "kaggle"):
            try:
                ds = load_spec_images(spec, sp.image_size, stats=cfg["data"]["name"])
            except FileNotFoundError as err:
                print(f"WARNING: skipping target {name!r}: {err}")
                continue
        else:
            ds = select(sp.test, spec["ids"])
        unseen[f"target_{name}"] = (name, ds)
    for group in ("probe", "non_animal"):
        ids = cfg["classes"][group]
        unseen[group] = ([CIFAR_NAMES[c] for c in ids], select(sp.test, ids))

    for key, (name, ds) in unseen.items():
        report[f"unseen_{key}"] = {"classes": name, **unseen_report(model, ds, known, CIFAR_NAMES, device)}

    torch.save({"state_dict": model.state_dict(), "known": known, "cfg": cfg["model"]}, out / "model.pt")
    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    (out / "baseline.json").write_text(json.dumps(report, indent=2))

    # ---- Console summary -------------------------------------------------------------------
    f = history[-1]
    print("\n=== Baseline ===")
    print(f"train_acc={f['train_acc']:.3f}  val_acc={f['val_acc']:.3f}  test_acc={f['test_acc']:.3f}  gap={f['gap']:.3f}")
    print("per-class test acc:", {k_: round(v, 3) for k_, v in per_class.items()})
    for key in unseen:
        r = report[f"unseen_{key}"]
        print(f"{key:12s} {r['classes']}  n={r['n']}  conf={r['mean_max_prob']:.3f}  "
              f"entropy={r['mean_entropy']:.3f}/{r['max_entropy']:.3f}  "
              f"-> {({k_: round(v, 2) for k_, v in r['predicted_as'].items()})}")
    print(f"known      conf={report['known_test_confidence']['mean_max_prob']:.3f}")


if __name__ == "__main__":
    main()
