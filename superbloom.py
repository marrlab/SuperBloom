"""Minimal helpers for SuperBloom.

    model, transform = load_superbloom("L")          # from Hugging Face (MarrLab/SuperBloom-L)
    emb = embed(model, transform, ["cell_1.png"])    # (N, 1024) cell embeddings
    classes, protos = load_prototypes("L")           # bundled cell-type prototypes (16 by default)
    labels, sim = classify(emb, protos, classes)     # zero-shot: nearest prototype by cosine
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from PIL import Image

ASSETS = Path(__file__).resolve().parent / "assets"

# Default cell types for a blood-smear differential. The prototype files hold 33 cell types;
# use load_prototypes(classes=None) to get all of them.
DEFAULT_CLASSES = [
    # myeloid
    "myeloblast", "promyelocyte", "myelocyte", "metamyelocyte", "neutrophil_band",
    "neutrophil_segmented", "eosinophil", "basophil", "monocyte",
    # lymphoid
    "lymphocyte_typical", "lymphocyte_large_granular",
    # erythroid
    "erythroblast",
    # platelets and other
    "platelet_giant", "platelet_aggregated", "smudge_cell", "misc",
]


def get_device():
    """Fastest available device and autocast dtype."""
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        return "cuda", dtype
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def load_superbloom(variant="L", device=None):
    """SuperBloom-L (ViT-L/16, 1024-d) or SuperBloom-S (ViT-S/16, 384-d) and its eval transform."""
    model = timm.create_model(f"hf-hub:MarrLab/SuperBloom-{variant.upper()}", pretrained=True)
    transform = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    return model.eval().to(device or get_device()[0]), transform


@torch.inference_mode()
def embed(model, transform, images, batch_size=64, num_workers=8, progress=False):
    """Embed images (file paths or PIL images) -> (N, D) float32 CPU tensor of CLS embeddings."""
    device = next(model.parameters()).device.type
    dtype = get_device()[1] if device != "cpu" else torch.float32

    def load(im):
        if not isinstance(im, Image.Image):
            with Image.open(im) as f:
                im = f.convert("RGB")
        return transform(im.convert("RGB"))

    batches = range(0, len(images), batch_size)
    if progress:
        from tqdm.auto import tqdm

        batches = tqdm(batches)
    out = []
    with ThreadPoolExecutor(num_workers) as pool:
        for i in batches:
            x = torch.stack(list(pool.map(load, images[i:i + batch_size]))).to(device)
            with torch.autocast(device, dtype=dtype, enabled=dtype != torch.float32):
                out.append(model(x).float().cpu())
    return torch.cat(out)


def load_prototypes(variant="L", classes=DEFAULT_CLASSES):
    """Cell-type prototypes (mean SuperBloom embedding per class) -> (class names, (C, D) tensor).

    By default the blood-differential classes in DEFAULT_CLASSES. Pass your own list to choose
    other classes (in that order), or ``classes=None`` for all 33.
    """
    d = torch.load(ASSETS / f"superbloom-{variant.lower()}_prototypes.pt", weights_only=True)
    names, protos = d["classes"], d["prototypes"]
    if classes is None:
        return names, protos
    missing = [c for c in classes if c not in names]
    if missing:
        raise KeyError(f"no prototype for {missing}; available: {names}")
    return list(classes), protos[[names.index(c) for c in classes]]


def classify(embeddings, prototypes, classes):
    """Zero-shot classification: label of the most cosine-similar prototype.

    Returns (labels, sim) with sim the (N, C) cosine-similarity matrix.
    """
    sim = F.normalize(embeddings.float(), dim=1) @ F.normalize(prototypes.float(), dim=1).T
    return [classes[i] for i in sim.argmax(1).tolist()], sim
