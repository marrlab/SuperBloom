# <img src="assets/superbloom_logo.png" alt="SuperBloom logo" width="90" align="left" /> Generalizable cell embeddings for automated disease diagnosis in hematology

<br clear="left" />

**SuperBloom** is a foundation model for blood and bone marrow cell images. Give it a single-cell
image and it returns an embedding, a feature vector you can use off the shelf for classification,
cell counting, retrieval or patient-level diagnosis, without fine-tuning.

🤗 Models: [SuperBloom-L](https://huggingface.co/MarrLab/SuperBloom-L) · [SuperBloom-S](https://huggingface.co/MarrLab/SuperBloom-S)
&nbsp;|&nbsp; 🔬 Smear processing: [smear2cell](https://github.com/mfdasdelen/smear2cell)
&nbsp;|&nbsp; 📄 Paper: under review

## Abstract

Assessing cell types, their frequencies, and morphological properties in blood and bone marrow smears is central to hematologic diagnostics. Recent advances in image analysis, particularly self-supervised learning, enable the development of powerful image representations that can be applied off the shelf without further fine-tuning. Here, we introduce SuperBloom, a foundation model pretrained on over 9 million cell images, comprising 7.9 million real peripheral blood and bone marrow cell images and 1.2 million synthetic white blood cell images generated using a diffusion model to enhance rare-cell recognition and morphological diversity. SuperBloom was further refined in a semi-supervised manner using a subset of 1.7 million labeled images across 17 cell types. We evaluated SuperBloom across 22 downstream tasks, 17 cell-level and 5 patient-level tasks, spanning peripheral blood, bone marrow, and body fluid cytology. SuperBloom demonstrates superior data efficiency, generalizability, interpretability, and robustness compared with existing models. Importantly, SuperBloom enables clinically relevant applications such as automated unsupervised cell counting, rare class retrieval, and disease classification on unseen datasets.

<p align="center">
  <img src="assets/Figure1_overview.jpg" alt="SuperBloom overview" width="900" />
</p>

## Models

| Model | Architecture | Embedding size | Hugging Face |
|---|---|---|---|
| SuperBloom-L | ViT-L/16 (DINOv3) | 1024 | [`MarrLab/SuperBloom-L`](https://huggingface.co/MarrLab/SuperBloom-L) |
| SuperBloom-S | ViT-S/16 (DINOv3), distilled from SuperBloom-L | 384 | [`MarrLab/SuperBloom-S`](https://huggingface.co/MarrLab/SuperBloom-S) |

The weights download automatically on first use.

## Installation

```bash
git clone https://github.com/marrlab/SuperBloom.git && cd SuperBloom
conda create -n superbloom python=3.12 -y && conda activate superbloom
pip install -r requirements.txt
```

A GPU is recommended. To only compute embeddings, `pip install torch torchvision "timm>=1.0.20"` is enough.

## Quick start

### Embed cell images

```python
import timm
import torch
from PIL import Image

model = timm.create_model("hf-hub:MarrLab/SuperBloom-L", pretrained=True).eval()
transform = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))

x = transform(Image.open("cell.png").convert("RGB")).unsqueeze(0)
with torch.inference_mode():
    embedding = model(x)    # (1, 1024) cell embedding
```

Inputs are single-cell images. They are resized to 224×224 and normalized with ImageNet
statistics by `transform`.

### Classify cells without training (zero-shot)

`assets/` contains a *prototype* for each of 33 cell types: the mean SuperBloom embedding of that
cell type. A cell gets the label of its most similar prototype. The helpers in
[`superbloom.py`](superbloom.py) do this in a few lines:

```python
from superbloom import load_superbloom, load_prototypes, embed, classify

model, transform = load_superbloom("L")             # or "S"
classes, prototypes = load_prototypes("L")          # default: blood-differential cell types
embeddings = embed(model, transform, ["cell_1.png", "cell_2.png"])
labels, similarity = classify(embeddings, prototypes, classes)
```

By default, cells are assigned to the 16 cell types of a blood-smear differential:

```python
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
```

More prototypes are available. Choose your own set with `load_prototypes("L", classes=[...])`,
or load all 33 with `classes=None`.

<details>
<summary>All 33 prototype classes</summary>

| Lineage | Classes |
|---|---|
| Myeloid | `myeloblast`, `promyelocyte`, `promyelocyte_atypical`, `promyelocyte_bilobed`, `fagott_cell`, `myelocyte`, `metamyelocyte`, `neutrophil_band`, `neutrophil_segmented`, `eosinophil`, `basophil`, `monocyte` |
| Lymphoid | `lymphocyte_typical`, `lymphocyte_reactive`, `lymphocyte_large_granular`, `lymphocyte_neoplastic`, `hairy_cell`, `plasma_cell` |
| Erythroid | `erythroblast`, `reticulocyte` |
| Red cell shapes | `rounded_rbcs`, `ovalocytes`, `borderline_ovalocytes`, `angled_cells`, `burr_cells`, `teardrops`, `fragmented_rbcs`, `two_overlapping_rbcs`, `three_overlapping_rbcs` |
| Platelets | `platelet_giant`, `platelet_aggregated` |
| Other | `smudge_cell`, `misc` (artefacts) |

</details>

### From whole-slide smears to cells

SuperBloom works on single-cell images. To get them from a scanned blood or bone marrow smear,
use [smear2cell](https://github.com/mfdasdelen/smear2cell), installed with the requirements above:

```bash
smear2cell-process --config blood       --input smears/ --out-dir cells/   # peripheral blood
smear2cell-process --config bone_marrow --input smears/ --out-dir cells/   # bone marrow
```

It selects the readable area of each smear, detects white blood cells and saves one image per
cell in `cells/crops/<slide>/`.

## Demos

| Notebook | What it shows |
|---|---|
| [`demo_zeroshot_classification.ipynb`](demo_zeroshot_classification.ipynb) | Zero-shot classification of the public Acevedo blood cell dataset, which SuperBloom never saw, with a confusion matrix. |
| [`demo_wsi_automated_count.ipynb`](demo_wsi_automated_count.ipynb) | Whole-slide smear → cells (smear2cell) → cell types (SuperBloom) → differential count, plus retrieval of cells similar to a reference image. |

Both notebooks download their example data. Run them from the repository root:

```bash
jupyter notebook
```

## Citation

The paper is under review. If you use SuperBloom, please cite:

> Sophia Janine Wagner\*, Muhammed Furkan Dasdelen\*, Valentin Koch\*, Jan Moritz Niehues,
> Matthias Hehr, Manon Chossegros, Christian Matek, Christian Pohlkamp, Torsten Haferlach,
> Tingying Peng†, Carsten Marr†. *Generalizable cell embeddings for automated disease diagnosis
> in hematology.* Under review.
>
> \*Equal contribution. †Joint supervision.

```bibtex
@unpublished{wagner_superbloom,
  title  = {Generalizable cell embeddings for automated disease diagnosis in hematology},
  author = {Wagner, Sophia Janine and Dasdelen, Muhammed Furkan and Koch, Valentin and
            Niehues, Jan Moritz and Hehr, Matthias and Chossegros, Manon and Matek, Christian and
            Pohlkamp, Christian and Haferlach, Torsten and Peng, Tingying and Marr, Carsten},
  note   = {Under review}
}
```

## License

© Marr Lab, Helmholtz Munich. Released for non-commercial academic research use only.

SuperBloom builds on [DINOv3](https://github.com/facebookresearch/dinov3) and
[timm](https://github.com/huggingface/pytorch-image-models). We thank the authors of the public
datasets used in the demos (Acevedo et al., *PBC_dataset_normal_DIB*; BioImage Archive S-BIAD440).

## Contact

Carsten Marr · [carsten.marr@helmholtz-munich.de](mailto:carsten.marr@helmholtz-munich.de) ·
[Marr Lab, Helmholtz Munich](https://www.helmholtz-munich.de/en/aih)
