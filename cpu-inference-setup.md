# CPU-only setup for SAM 3D Body

This guide covers setting up SAM 3D Body for CPU inference and validating the setup by generating a full-body mesh from a sample image.

DINOv3 and ViT-H both passed the full CPU inference smoke test below. The fork's `main` branch already includes the CPU device patch. [Upstream PR #81](https://github.com/facebookresearch/sam-3d-body/pull/81)

The general installation guide is a separate setup that uses a Conda environment for the demo. It covers CUDA-enabled PyTorch. CUDA inference on this fork remains unverified. [General installation guide](INSTALL.md)

## 1. Clone the fork

Run these commands from the directory where you want the checkout and its Python environment.

```bash
git clone https://github.com/nui-ai/sam-3d-body.git
cd sam-3d-body
```

## 2. Install Python dependencies

Create a Python 3.11 virtual environment beside the checkout and install the CPU builds of PyTorch and torchvision. DINOv3 requires `termcolor` for its Torch Hub imports.

```bash
python3.11 -m venv ../.venv-sam3d
source ../.venv-sam3d/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
python -m pip install numpy pillow opencv-python-headless pytorch-lightning \
  omegaconf yacs einops roma braceexpand timm huggingface_hub termcolor
```

## 3. Download the checkpoints

Request access on either model card. Approval for the SAM 3D Body gating group covers both checkpoints. [DINOv3 model card](https://huggingface.co/facebook/sam-3d-body-dinov3) · [ViT-H model card](https://huggingface.co/facebook/sam-3d-body-vith)

Sign in with the approved account. Download the weights, config, and MHR rig from `sam-3d-body/` with the virtual environment active.

```bash
hf auth login
for variant in dinov3 vith; do
  hf download "facebook/sam-3d-body-$variant" \
    model.ckpt model_config.yaml assets/mhr_model.pt \
    --local-dir "checkpoints/sam-3d-body-$variant"
done
```

## 4. Run one CPU inference

From `sam-3d-body/`, with the virtual environment active, run the command below. It sends a sample image and a person bounding box to the estimator, which uses default camera intrinsics. DINOv3's first uncached load fetches its backbone code from GitHub through Torch Hub.

To test ViT-H, set `SAM3D_VARIANT=vith` and `SAM3D_THREADS=8` on the first line. A successful run prints `cpu (18439, 3)`.

```bash
SAM3D_VARIANT=dinov3 SAM3D_THREADS=16 TORCH_HOME="$PWD/checkpoints/torch-cache" python - <<'PY'
from os import environ
from pathlib import Path

import cv2
import numpy as np
import torch
from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

torch.set_num_threads(int(environ["SAM3D_THREADS"]))
torch.set_num_interop_threads(1)
checkpoint = Path("checkpoints") / f"sam-3d-body-{environ['SAM3D_VARIANT']}"
model, config = load_sam_3d_body(
    str(checkpoint / "model.ckpt"),
    device="cpu",
    mhr_path=str(checkpoint / "assets/mhr_model.pt"),
)
estimator = SAM3DBodyEstimator(model, config)
image = cv2.cvtColor(cv2.imread("notebook/images/dancing.jpg"), cv2.COLOR_BGR2RGB)
box = np.array([[700, 80, 1550, 1470]], dtype=np.float32)
result, = estimator.process_one_image(image, bboxes=box, inference_type="full")
print(estimator.device, result["pred_vertices"].shape)
PY
```

Use this CPU setup with the SAM 3D Body Application to record webcam clips and review the inferred mesh and landmarks. [SAM 3D Body Application](https://github.com/nui-ai/sam-3d-body-application)
