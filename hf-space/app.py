"""Research-only demonstration of the original U-Net++ inference tensors."""
import functools
import os

import gradio as gr
import numpy as np
import segmentation_models_pytorch as smp
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

try:
    import spaces
except ImportError:
    spaces = None


def gpu(duration):
    if spaces is not None and os.getenv("SPACE_ID"):
        return spaces.GPU(duration=duration)
    return lambda fn: fn


@functools.lru_cache(maxsize=1)
def load_model():
    path = os.getenv("SEGMENTATION_CHECKPOINT") or hf_hub_download(
        repo_id="TingshuoDong/unetplusplus-efficientnet-b3-isic2017",
        filename="model.safetensors",
    )
    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b3", encoder_weights=None, in_channels=3, classes=1
    )
    model.load_state_dict(load_file(path), strict=True)
    return model.eval()


def synthetic(seed, radius):
    rng = np.random.default_rng(int(seed))
    size = 384
    yy, xx = np.mgrid[:size, :size]
    cx, cy = 192 + rng.integers(-35, 36), 192 + rng.integers(-35, 36)
    angle = np.arctan2(yy - cy, xx - cx)
    edge = float(radius) * (1 + .16 * np.sin(3 * angle) + .10 * np.cos(5 * angle))
    dist = np.hypot(xx - cx, yy - cy)
    alpha = np.clip((edge - dist) / 5 + .5, 0, 1)[:, :, None]
    skin = np.array([220, 165, 138], dtype=np.float32)
    dark = np.array([111, 63, 52], dtype=np.float32)
    img = skin * (1 - alpha) + dark * alpha + rng.normal(0, 6, (size, size, 1))
    return Image.fromarray(np.uint8(np.clip(img, 0, 255)))


@gpu(45)
def segment(seed, radius, threshold):
    im = synthetic(seed, radius)
    array = np.asarray(im, dtype=np.float32) / 255.0
    normalized = (array - np.array([.485, .456, .406], dtype=np.float32)) / np.array(
        [.229, .224, .225], dtype=np.float32
    )
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1).copy()).unsqueeze(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model().to(device)
    try:
        with torch.inference_mode():
            prob = torch.sigmoid(model(tensor.to(device)))[0, 0].cpu().numpy()
    finally:
        model.to("cpu")
    binary = prob >= float(threshold)
    mask = Image.fromarray(np.uint8(binary * 255))
    overlay = array * 255
    overlay[binary] = overlay[binary] * .50 + np.array([25, 210, 178]) * .50
    return im, mask, Image.fromarray(overlay.astype(np.uint8)), (
        f"Device: {device.type.upper()} | Mask area: {binary.mean():.1%} | Threshold: {threshold:.2f}. "
        "Algorithmic output on invented input; not a medical interpretation."
    )


with gr.Blocks(title="Skin Lesion Segmentation Studio") as demo:
    gr.Markdown(
        "# Skin Lesion Segmentation Studio / 皮肤病灶分割研究演示\n"
        "Synthetic input only. U-Net++ / EfficientNet-B3 inference. "
        "**Do not use for clinical diagnosis or patient care.** 本演示仅处理合成图像，不能用于临床。"
    )
    with gr.Row():
        seed = gr.Slider(0, 99, value=42, step=1, label="Synthetic pattern seed")
        radius = gr.Slider(35, 115, value=80, step=5, label="Synthetic shape radius")
        threshold = gr.Slider(.1, .9, value=.35, step=.05, label="Mask threshold")
    go = gr.Button("Run model", variant="primary")
    with gr.Row():
        original = gr.Image(type="pil", label="Synthetic input", interactive=False)
        mask = gr.Image(type="pil", label="Predicted mask", interactive=False)
        overlay = gr.Image(type="pil", label="Overlay", interactive=False)
    status = gr.Textbox(label="Inference details", interactive=False)
    go.click(segment, [seed, radius, threshold], [original, mask, overlay, status])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
