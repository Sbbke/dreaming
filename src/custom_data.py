"""Third-party image data (Kaggle animal photos) loaded to match the CIFAR-10 tensors from data.py.

Same pipeline as the CIFAR images: RGB, scaled to [0, 1], size x size, then normalized with the
CIFAR-10 training mean/std. Non-square photos are center-cropped first so animals are not squashed.

Kaggle: `ensure_kaggle_class` downloads the dataset once (kagglehub caches it) and copies just the
class folders you ask for into data/animals/<name>. Config specs can then say
    {source: kaggle, name: wolf}      # or  {source: folder, path: some/dir}

Leak guard: `image_fingerprints` + `assert_no_leak` prove that nothing used for finetuning also
appears in an evaluation or control set (for example the Kaggle dog photos).
"""

import hashlib
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import TensorDataset

from dreamreplay.data import _normalize

_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

KAGGLE_ANIMALS = "iamsouravbanerjee/animal-image-dataset-90-different-animals"


# ---- Kaggle download -----------------------------------------------------------------------
def ensure_kaggle_class(name: str, dst_root: str = "data/animals", slug: str = KAGGLE_ANIMALS) -> Path:
    """Return dst_root/name, downloading from Kaggle and copying that class folder if it is missing."""
    dst = Path(dst_root) / name
    if dst.is_dir() and any(dst.iterdir()):
        return dst
    try:
        import kagglehub
    except ImportError as err:
        raise ImportError("kagglehub is required to download the dataset: pip install kagglehub") from err

    src = Path(kagglehub.dataset_download(slug))
    folder = next((p for p in src.rglob(name) if p.is_dir()), None)  # works whatever the nesting is
    if folder is None:
        raise FileNotFoundError(f"No folder named {name!r} found under {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(folder, dst, dirs_exist_ok=True)
    print(f"{name}: {len(list(dst.glob('*')))} images copied to {dst}")
    return dst


# ---- loading -------------------------------------------------------------------------------
def _center_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def load_image_folder(path: str, size: int = 32, label: int = -1, stats: str = "cifar10") -> TensorDataset:
    """Return a TensorDataset of every image under `path` (recursive), all given `label`.

    `label=-1` marks "unseen"; the finetune phase assigns the real new-class index.
    """
    files = sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in _EXTS)
    if not files:
        raise FileNotFoundError(f"No images found under {path!r}")
    xs = []
    for p in files:
        img = _center_square(Image.open(p).convert("RGB")).resize((size, size), Image.LANCZOS)
        xs.append(torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1))
    x = torch.stack(xs).float().div(255.0)
    x = _normalize(x, stats)
    return TensorDataset(x, torch.full((len(x),), label, dtype=torch.long))


def load_spec_images(spec: dict, size: int = 32, label: int = -1, stats: str = "cifar10") -> TensorDataset:
    """Load images for a config spec: {source: kaggle, name: wolf} or {source: folder, path: dir}.

    A spec with only a `path` (no `source`) is treated as a folder.
    """
    source = spec.get("source", "folder")
    if source == "kaggle":
        path = ensure_kaggle_class(spec["name"], spec.get("root", "data/animals"), spec.get("slug", KAGGLE_ANIMALS))
    elif source == "folder":
        path = spec["path"]
    else:
        raise ValueError(f"Unknown image source {source!r}")
    return load_image_folder(str(path), size, label, stats)


def fewshot_split(ds: TensorDataset, k: int, seed: int = 0) -> tuple[TensorDataset, TensorDataset]:
    """Split into `k` finetuning images and the rest (held out for evaluation)."""
    x, y = ds.tensors
    if k >= len(x):
        raise ValueError(f"Need k < {len(x)} images, got k={k}")
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    tr, te = perm[:k], perm[k:]
    return TensorDataset(x[tr], y[tr]), TensorDataset(x[te], y[te])


# ---- leak guard ----------------------------------------------------------------------------
def image_fingerprints(ds: TensorDataset) -> set[str]:
    """One hash per image (of the preprocessed pixels), so identical images are detected exactly."""
    x = ds.tensors[0].cpu().contiguous()
    return {hashlib.md5(x[i].numpy().tobytes()).hexdigest() for i in range(len(x))}


def assert_no_leak(train: TensorDataset, held_out: dict[str, set[str]]) -> None:
    """Raise if any finetuning image also appears in a held-out set (eval sets and controls)."""
    train_fp = image_fingerprints(train)
    for name, fp in held_out.items():
        overlap = train_fp & fp
        if overlap:
            raise RuntimeError(f"Leak: {len(overlap)} finetuning image(s) also appear in held-out set {name!r}")
