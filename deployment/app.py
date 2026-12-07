"""SurfaceGuard AI - industrial surface defect segmentation demo (Gradio app for Hugging Face Spaces).

How it works:
  1. load my two trained models (Model 3c and Model 3d) from their .pt checkpoint files
  2. the user uploads an image -> resize to 128 x 800 (the training size)
  3. predict with both models (optionally with 4 flipped views) and average the probabilities
  4. post-process each class: threshold -> remove small blobs -> presence gate
  5. show the masks on the image, a per-class table, and the masks as RLE

This is the same prediction pipeline as my final Kaggle notebook (public score 0.67950).

Avneesh Singh (21f1002303) - IITM BS Deep Learning & GenAI project, Sept 2026 term.
"""
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from model import H, W, build_net

# Phone cameras (especially iPhones) often save photos as HEIC, which PIL cannot open by itself.
# pillow-heif adds HEIC support; if it is not installed, other formats still work.
# PIL refuses images above ~179 million pixels as a safety check ("decompression bomb").
# Some phones take 108-200 MP photos, so allow up to 250 MP; they are shrunk to 128 x 800 anyway.
Image.MAX_IMAGE_PIXELS = 250_000_000

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# Free Gradio Spaces run on ZeroGPU: a GPU is attached only while a function marked with
# @spaces.GPU is running. Outside Hugging Face (e.g. on my PC) the `spaces` package may be
# missing, so the decorator falls back to doing nothing and everything runs on the CPU.
try:
    import spaces
    gpu = spaces.GPU(duration=60)   # up to 60 s of GPU time per click
except ImportError:
    gpu = lambda f: f

torch.set_num_threads(2)
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {"defect_a": (230, 57, 70), "defect_b": (255, 183, 3), "defect_c": (33, 158, 188), "defect_d": (106, 176, 76)}

# Post-processing settings, copied from the log of my final Kaggle notebook (Version 20).
# They were tuned per class on my validation split for the official competition metric:
#   threshold = pixel probability needed to call a pixel "defect"
#   min_area  = blobs smaller than this many pixels are removed (noise)
#   gate      = if the presence head's probability is below this, the whole mask is blanked (0 = off)
PARAMS = {
    "defect_a": {"threshold": 0.35, "min_area": 96, "gate": 0.3},
    "defect_b": {"threshold": 0.35, "min_area": 128, "gate": 0.0},
    "defect_c": {"threshold": 0.45, "min_area": 96, "gate": 0.0},
    "defect_d": {"threshold": 0.35, "min_area": 64, "gate": 0.0},
}

# Checkpoint files downloaded from the Output tab of my 03c and 03d Kaggle notebooks.
# They must be uploaded next to this file, with exactly these names.
CKPTS = ["best_model3c_effnet_b1_mid.pt", "best_model3d_effnet_b1_mid.pt"]

# The 4 views for test-time augmentation: original, horizontal flip, vertical flip, both.
# (dim 3 = width, dim 2 = height of a [B, C, H, W] tensor)
VIEWS = [(), (3,), (2,), (2, 3)]


def find_checkpoint(name):
    """Return a loadable path for one checkpoint.

    Kaggle downloads sometimes arrive as .zip instead of .pt, so this accepts:
      - best_model3c_effnet_b1_mid.pt   (normal case)
      - best_model3c_effnet_b1_mid.zip  that IS the .pt file (a .pt is a zip archive inside), or
      - best_model3c_effnet_b1_mid.zip  that CONTAINS the .pt file (it is extracted once)."""
    import zipfile
    here = Path(__file__).parent
    pt, zp = here / name, here / name.replace(".pt", ".zip")
    if pt.exists():
        return pt
    if not zp.exists():
        return None
    with zipfile.ZipFile(zp) as z:
        inner = [m for m in z.namelist() if m.endswith(".pt")]
        if inner:                                    # zip that contains the .pt file
            out = Path("/tmp") / Path(inner[0]).name
            if not out.exists():
                with z.open(inner[0]) as src, open(out, "wb") as dst:
                    dst.write(src.read())
            return out
    return zp                                        # the .zip is the checkpoint itself


def load_models():
    """Rebuild each network from the config saved in its checkpoint, then load the trained weights."""
    nets = []
    for name in CKPTS:
        path = find_checkpoint(name)
        if path is None:
            print("checkpoint not found (skipped):", name)
            continue
        # weights_only=False because the checkpoint also stores my config dict (my own file, so it is safe)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = build_net(ck["cfg"], pretrained=False)        # empty network with the right shape
        net.load_state_dict(ck["model_state_dict"])         # fill in the trained (EMA) weights
        nets.append(net.eval())                             # eval(): BatchNorm/Dropout in inference mode (kept on CPU here)
        print(f"loaded {name} (epoch {ck['epoch']})")
    if not nets:
        raise RuntimeError("No checkpoint found. Upload the .pt (or Kaggle .zip) files next to app.py.")
    return nets


NETS = load_models()   # loaded once when the Space starts, not on every click


@gpu
@torch.no_grad()
def predict(x, use_tta):
    """Average the sigmoid outputs over both models (and over the 4 flip views if TTA is on).
    Each flipped prediction is flipped back before averaging, so all views line up.
    Runs on the GPU when ZeroGPU gives one (inside this function), otherwise on the CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = x.to(device)
    seg_sum, cls_sum, n = 0.0, 0.0, 0
    for net in NETS:
        net.to(device)
        for dims in (VIEWS if use_tta else [()]):
            xi = torch.flip(x, dims) if dims else x
            s, c = net(xi)
            s, c = torch.sigmoid(s), torch.sigmoid(c)               # logits -> probabilities
            seg_sum = seg_sum + (torch.flip(s, dims) if dims else s)  # undo the flip
            cls_sum = cls_sum + c
            n += 1
    return (seg_sum / n)[0].cpu().numpy(), (cls_sum / n)[0].cpu().numpy()   # [4, H, W] masks, [4] presence


def postprocess(prob, cls_p, p):
    """Threshold, then drop connected components smaller than min_area; blank if the presence gate fails."""
    m = (prob >= p["threshold"]).astype(np.uint8)
    if cls_p < p["gate"] or not m.any():
        return np.zeros_like(m)
    # label each separate blob (8-connectivity) and measure its area
    cnt, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(cnt, dtype=bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= p["min_area"]   # label 0 is the background
    return keep[lab].astype(np.uint8)


def rle_encode(mask):
    """Column-major, 1-based run-length encoding (the competition's submission format).
    Output is 'start length start length ...'."""
    px = np.concatenate([[0], mask.flatten(order="F"), [0]])   # order="F" = go down columns first
    runs = np.where(px[1:] != px[:-1])[0] + 1                   # positions where 0->1 or 1->0
    runs[1::2] -= runs[0::2]                                     # end position -> run length
    return " ".join(map(str, runs))


def segment(image, use_tta):
    """Called when the user clicks the button. Returns the images, table, RLE and a summary line."""
    if image is None:
        raise gr.Error("Please upload an image first.")
    try:
        pil = Image.open(image)                  # image is a file path (any format PIL can read, incl. HEIC)
        pil = ImageOps.exif_transpose(pil)       # phone photos store rotation in EXIF; apply it
        img = np.asarray(pil.convert("RGB"), dtype=np.uint8)
    except Exception as e:
        raise gr.Error(f"Could not read this image ({type(e).__name__}). Please upload a JPG or PNG file.")
    resized = img.shape[:2] != (H, W)
    if resized:                                                  # the model expects 128 x 800
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
    # HWC uint8 -> 1 x 3 x H x W float in 0..1 (the network normalises with ImageNet mean/std itself)
    x = torch.from_numpy(img.astype(np.float32).transpose(2, 0, 1) / 255.0)[None]

    prob, cls = predict(x, use_tta)
    overlay = img.astype(np.float32).copy()
    rows, rles = [], {}
    for j, name in enumerate(CLASSES):
        mask = postprocess(prob[j], float(cls[j]), PARAMS[name])
        area = int(mask.sum())
        if area:
            # tint the defect pixels with the class colour and draw an outline around each blob
            color = np.array(COLORS[name], dtype=np.float32)
            overlay[mask > 0] = 0.45 * overlay[mask > 0] + 0.55 * color
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, COLORS[name], 1)
        rows.append({"defect": name, "found": "yes" if area else "no", "pixels": area,
                     "area %": round(100 * area / (H * W), 2),
                     "presence prob": round(float(cls[j]), 3), "max pixel prob": round(float(prob[j].max()), 3)})
        rles[name] = rle_encode(mask)

    big = lambda a: cv2.resize(a, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)   # 2x so it is easier to see
    note = "Image was resized to 128 x 800 (the size the model was trained on)." if resized else "Image is 128 x 800."
    found = [r["defect"] for r in rows if r["found"] == "yes"]
    summary = f"{note} Defects found: {', '.join(found) if found else 'none'}."
    return big(img), big(overlay.clip(0, 255).astype(np.uint8)), pd.DataFrame(rows), rles, summary


# ================================ user interface ================================
LEGEND = " · ".join(f"<span style='color:rgb{COLORS[c]}'>■</span> {c}" for c in CLASSES)

with gr.Blocks(title="SurfaceGuard AI") as demo:
    gr.Markdown(
        "# SurfaceGuard AI: industrial surface defect segmentation\n"
        "**Avneesh Singh · Roll no: 21f1002303 · IITM BS Deep Learning & GenAI Project · September 2026 term**\n\n"
        "Upload a grayscale or colour surface image (best at 128 × 800). The model marks the pixels of four "
        "defect types. Final model: ensemble of two EfficientNet-B1 U-Nets at 1.5× input resolution "
        "(Kaggle public score 0.67950).\n\n"
        f"Colours: {LEGEND}"
    )
    with gr.Row():
        with gr.Column(scale=1):          # left: input and controls
            # type="filepath": I open the file myself (above), so phone formats like HEIC also work
            inp = gr.Image(type="filepath", label="Surface image")
            tta = gr.Checkbox(value=True, label="Flip TTA (4 views, slower but more accurate)")
            btn = gr.Button("Find defects", variant="primary")
        with gr.Column(scale=2):          # right: results
            summary = gr.Markdown()
            out_img = gr.Image(label="Input (128 × 800, shown 2×)")
            out_ov = gr.Image(label="Predicted defects")
    table = gr.Dataframe(label="Per-class result")
    rle = gr.JSON(label="Masks as RLE (competition format)")
    btn.click(segment, [inp, tta], [out_img, out_ov, table, rle, summary])
    gr.Markdown(
        "Avneesh Singh (21f1002303), IITM BS Deep Learning & GenAI project. "
        "Code: [GitHub](https://github.com/avneesh49/21f1002303-t32026) (private) · Training runs tracked in W&B."
    )

if __name__ == "__main__":
    # ssr_mode=False: server-side rendering can stop the app on Hugging Face Spaces, so it is turned off
    demo.launch(ssr_mode=False)
