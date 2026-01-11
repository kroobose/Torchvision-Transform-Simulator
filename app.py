"""
Torchvision Transform Simulator - Web Application
A Gradio-based UI to visualize and experiment with torchvision image transforms.
Supports multiple images, multiple transforms (Compose), and animation playback.
"""

import os
import glob
import tempfile
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image
import torch
from torchvision import transforms as T_v1
from torchvision.transforms import v2 as T_v2
from torchvision.transforms import AutoAugmentPolicy

from transforms_registry import (
    ALL_TRANSFORMS,
    TransformDef,
    ParamType,
    get_transform_by_name,
    get_categorized_transforms,
)


# ==============================================================================
# Transform Builder
# ==============================================================================

def build_transform(transform_name: str, params: dict[str, Any], use_v2: bool = True) -> Any:
    """Build a transform instance from name and parameters."""
    T = T_v2 if use_v2 else T_v1
    transform_def = get_transform_by_name(transform_name)

    if transform_def is None:
        raise ValueError(f"Unknown transform: {transform_name}")
    if use_v2 and not transform_def.v2_available:
        raise ValueError(f"Transform {transform_name} is not available in v2")
    if not use_v2 and not transform_def.v1_available:
        raise ValueError(f"Transform {transform_name} is not available in v1")

    kwargs = {}

    if transform_name == "Resize":
        kwargs["size"] = int(params.get("size", 256))
    elif transform_name == "RandomCrop":
        kwargs["size"] = int(params.get("size", 224))
        kwargs["padding"] = int(params.get("padding", 0))
    elif transform_name == "CenterCrop":
        kwargs["size"] = int(params.get("size", 224))
    elif transform_name == "RandomResizedCrop":
        kwargs["size"] = int(params.get("size", 224))
        kwargs["scale"] = (float(params.get("scale_min", 0.08)), float(params.get("scale_max", 1.0)))
        kwargs["ratio"] = (float(params.get("ratio_min", 0.75)), float(params.get("ratio_max", 1.33)))
    elif transform_name in ["RandomHorizontalFlip", "RandomVerticalFlip"]:
        kwargs["p"] = float(params.get("p", 0.5))
    elif transform_name == "Pad":
        kwargs["padding"] = int(params.get("padding", 10))
        kwargs["fill"] = int(params.get("fill", 0))
        kwargs["padding_mode"] = params.get("padding_mode", "constant")
    elif transform_name == "RandomRotation":
        kwargs["degrees"] = float(params.get("degrees", 45))
        kwargs["fill"] = int(params.get("fill", 0))
    elif transform_name == "RandomAffine":
        kwargs["degrees"] = float(params.get("degrees", 30))
        kwargs["translate"] = (float(params.get("translate_x", 0.1)), float(params.get("translate_y", 0.1)))
        kwargs["scale"] = (float(params.get("scale_min", 0.9)), float(params.get("scale_max", 1.1)))
        kwargs["shear"] = float(params.get("shear", 10))
    elif transform_name == "RandomPerspective":
        kwargs["distortion_scale"] = float(params.get("distortion_scale", 0.5))
        kwargs["p"] = float(params.get("p", 0.5))
    elif transform_name == "ElasticTransform":
        kwargs["alpha"] = float(params.get("alpha", 50.0))
        kwargs["sigma"] = float(params.get("sigma", 5.0))
    elif transform_name in ["FiveCrop", "TenCrop"]:
        kwargs["size"] = int(params.get("size", 100))
        if transform_name == "TenCrop":
            kwargs["vertical_flip"] = bool(params.get("vertical_flip", False))
    elif transform_name == "ColorJitter":
        kwargs["brightness"] = float(params.get("brightness", 0.4))
        kwargs["contrast"] = float(params.get("contrast", 0.4))
        kwargs["saturation"] = float(params.get("saturation", 0.4))
        kwargs["hue"] = float(params.get("hue", 0.1))
    elif transform_name == "Grayscale":
        kwargs["num_output_channels"] = int(params.get("num_output_channels", 3))
    elif transform_name == "RandomGrayscale":
        kwargs["p"] = float(params.get("p", 0.1))
    elif transform_name == "GaussianBlur":
        kernel_size = int(params.get("kernel_size", 5))
        if kernel_size % 2 == 0:
            kernel_size += 1
        kwargs["kernel_size"] = kernel_size
        kwargs["sigma"] = (float(params.get("sigma_min", 0.1)), float(params.get("sigma_max", 2.0)))
    elif transform_name == "GaussianNoise":
        kwargs["mean"] = float(params.get("mean", 0.0))
        kwargs["sigma"] = float(params.get("sigma", 0.1))
    elif transform_name == "RandomInvert":
        kwargs["p"] = float(params.get("p", 0.5))
    elif transform_name == "RandomPosterize":
        kwargs["bits"] = int(params.get("bits", 4))
        kwargs["p"] = float(params.get("p", 0.5))
    elif transform_name == "RandomSolarize":
        kwargs["threshold"] = float(params.get("threshold", 128))
        kwargs["p"] = float(params.get("p", 0.5))
    elif transform_name == "RandomAdjustSharpness":
        kwargs["sharpness_factor"] = float(params.get("sharpness_factor", 2.0))
        kwargs["p"] = float(params.get("p", 0.5))
    elif transform_name == "RandomAutocontrast":
        kwargs["p"] = float(params.get("p", 0.5))
    elif transform_name == "RandomEqualize":
        kwargs["p"] = float(params.get("p", 0.5))
    elif transform_name == "RandomChannelPermutation":
        pass
    elif transform_name == "RandomPhotometricDistort":
        kwargs["brightness"] = (1 - float(params.get("brightness_factor", 0.125)), 1 + float(params.get("brightness_factor", 0.125)))
        kwargs["contrast"] = (1 - float(params.get("contrast_factor", 0.5)), 1 + float(params.get("contrast_factor", 0.5)))
        kwargs["saturation"] = (1 - float(params.get("saturation_factor", 0.5)), 1 + float(params.get("saturation_factor", 0.5)))
        kwargs["hue"] = (-float(params.get("hue_factor", 0.05)), float(params.get("hue_factor", 0.05)))
    elif transform_name == "RandomErasing":
        kwargs["p"] = float(params.get("p", 0.5))
        kwargs["scale"] = (float(params.get("scale_min", 0.02)), float(params.get("scale_max", 0.33)))
        kwargs["ratio"] = (float(params.get("ratio_min", 0.3)), float(params.get("ratio_max", 3.3)))
    elif transform_name == "JPEG":
        kwargs["quality"] = int(params.get("quality", 75))
    elif transform_name == "AutoAugment":
        policy_name = params.get("policy", "IMAGENET")
        kwargs["policy"] = getattr(AutoAugmentPolicy, policy_name)
    elif transform_name == "RandAugment":
        kwargs["num_ops"] = int(params.get("num_ops", 2))
        kwargs["magnitude"] = int(params.get("magnitude", 9))
    elif transform_name == "TrivialAugmentWide":
        kwargs["num_magnitude_bins"] = int(params.get("num_magnitude_bins", 31))
    elif transform_name == "AugMix":
        kwargs["severity"] = int(params.get("severity", 3))
        kwargs["mixture_width"] = int(params.get("mixture_width", 3))
        kwargs["chain_depth"] = int(params.get("chain_depth", -1))
        kwargs["alpha"] = float(params.get("alpha", 1.0))

    transform_class = getattr(T, transform_name, None)
    if transform_class is None:
        raise ValueError(f"Transform {transform_name} not found in {'v2' if use_v2 else 'v1'}")

    return transform_class(**kwargs)


def apply_transforms(image: np.ndarray | Image.Image, transform_names: list[str], all_params: dict[str, Any], use_v2: bool = True) -> np.ndarray:
    """Apply multiple transforms to an image in sequence."""
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image.astype(np.uint8))
    else:
        pil_image = image

    if not transform_names:
        return np.array(pil_image)

    T = T_v2 if use_v2 else T_v1
    transforms_list = []

    tensor_required_transforms = {"RandomErasing", "GaussianNoise", "JPEG", "RandomChannelPermutation"}
    needs_tensor = any(t in tensor_required_transforms for t in transform_names) or use_v2

    for transform_name in transform_names:
        transform_def = get_transform_by_name(transform_name)
        if not transform_def:
            continue
        params = {}
        for p in transform_def.params:
            param_key = f"{transform_name}_{p.name}"
            if param_key in all_params:
                params[p.name] = all_params[param_key]
        try:
            transform = build_transform(transform_name, params, use_v2)
            transforms_list.append(transform)
        except ValueError as e:
            print(f"Skipping {transform_name}: {e}")
            continue

    if not transforms_list:
        return np.array(pil_image)

    if needs_tensor:
        if use_v2:
            to_tensor = T_v2.Compose([T_v2.ToImage(), T_v2.ToDtype(torch.float32, scale=True)])
        else:
            to_tensor = T_v1.ToTensor()

        img_tensor = to_tensor(pil_image)
        result = img_tensor
        for transform in transforms_list:
            result = transform(result)
            if isinstance(result, (list, tuple)):
                result = result[0]

        if isinstance(result, torch.Tensor):
            result = result.permute(1, 2, 0).numpy()
            result = (result * 255).clip(0, 255).astype(np.uint8)
        elif isinstance(result, Image.Image):
            result = np.array(result)
    else:
        result = pil_image
        for transform in transforms_list:
            result = transform(result)
            if isinstance(result, (list, tuple)):
                result = result[0]
        if isinstance(result, Image.Image):
            result = np.array(result)
        elif isinstance(result, torch.Tensor):
            result = result.permute(1, 2, 0).numpy()
            result = (result * 255).clip(0, 255).astype(np.uint8)

    return result


def generate_animation_frames(image: np.ndarray | Image.Image, transform_names: list[str], all_params: dict[str, Any], use_v2: bool, num_frames: int = 10) -> list[np.ndarray]:
    """Generate multiple frames showing different random transform results."""
    frames = []
    for _ in range(num_frames):
        frame = apply_transforms(image, transform_names, all_params, use_v2)
        frames.append(frame)
    return frames


def create_gif(frames: list[np.ndarray], duration_ms: int = 500) -> str:
    """Create a GIF from frames and return the file path."""
    if not frames:
        return None

    pil_frames = [Image.fromarray(f) for f in frames]
    temp_file = tempfile.NamedTemporaryFile(suffix=".gif", delete=False)
    temp_path = temp_file.name
    temp_file.close()

    pil_frames[0].save(temp_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
    return temp_path


# ==============================================================================
# Gradio Interface
# ==============================================================================

def build_interface():
    """Build the Gradio interface."""

    categories = get_categorized_transforms()
    transform_choices = []
    for cat_name, transforms in categories.items():
        for t in transforms:
            transform_choices.append(f"[{cat_name}] {t.display_name}")

    display_to_name = {}
    for t in ALL_TRANSFORMS:
        cat = t.category
        display_to_name[f"[{cat}] {t.display_name}"] = t.name

    with gr.Blocks(title="Torchvision Transform Simulator") as app:
        gr.Markdown("""
        # 🎨 Torchvision Transform Simulator

        Visualize torchvision image transforms (v1 and v2).
        Upload **multiple images**, select transforms, and use **Animation Mode** to see random patterns!
        """)

        with gr.Row():
            # Left column - Controls
            with gr.Column(scale=1):
                gr.Markdown("### 📁 Upload Images")

                image_upload = gr.Gallery(
                    label="Upload Images (multiple allowed)",
                    file_types=["image"],
                    columns=3,
                    height=200,
                    interactive=True,
                )

                current_image_idx = gr.Slider(
                    minimum=0, maximum=0, value=0, step=1,
                    label="Current Image Index",
                    visible=False,
                )

                gr.Markdown("### 🔧 Transform Settings")

                transform_multiselect = gr.Dropdown(
                    label="Select Transforms (multiple allowed)",
                    choices=transform_choices,
                    value=[],
                    multiselect=True,
                    interactive=True,
                )

                selected_transforms_display = gr.Markdown("**Selected:** None")

                use_v2_checkbox = gr.Checkbox(label="Use transforms.v2 API", value=True)

                v1_v2_status = gr.Markdown("✅ Ready to apply transforms")

                gr.Markdown("### ⚙️ Transform Parameters")

                param_container = gr.Group()

                with param_container:
                    all_params = {}
                    for t_def in ALL_TRANSFORMS:
                        for p in t_def.params:
                            param_key = f"{t_def.name}_{p.name}"
                            if p.param_type == ParamType.INT:
                                all_params[param_key] = gr.Slider(
                                    minimum=p.min_val, maximum=p.max_val,
                                    value=p.default, step=p.step or 1,
                                    label=f"[{t_def.display_name}] {p.label}",
                                    visible=False,
                                )
                            elif p.param_type == ParamType.FLOAT:
                                all_params[param_key] = gr.Slider(
                                    minimum=p.min_val, maximum=p.max_val,
                                    value=p.default, step=p.step or 0.01,
                                    label=f"[{t_def.display_name}] {p.label}",
                                    visible=False,
                                )
                            elif p.param_type == ParamType.BOOL:
                                all_params[param_key] = gr.Checkbox(
                                    value=p.default,
                                    label=f"[{t_def.display_name}] {p.label}",
                                    visible=False,
                                )
                            elif p.param_type == ParamType.CHOICE:
                                all_params[param_key] = gr.Dropdown(
                                    choices=[str(c) for c in p.choices],
                                    value=str(p.default),
                                    label=f"[{t_def.display_name}] {p.label}",
                                    visible=False,
                                )

                with gr.Row():
                    apply_btn = gr.Button("🚀 Apply", variant="primary")
                    apply_all_btn = gr.Button("🚀 Apply to All", variant="secondary")
                    animation_btn = gr.Button("🎬 Animation", variant="secondary")

                gr.Markdown("### 🎬 Animation Settings")
                num_frames_slider = gr.Slider(minimum=5, maximum=30, value=10, step=1, label="Number of Frames")
                frame_duration_slider = gr.Slider(minimum=100, maximum=1000, value=300, step=50, label="Frame Duration (ms)")

            # Right column - Results
            with gr.Column(scale=2):
                gr.Markdown("### 📸 Results")

                with gr.Tabs():
                    with gr.TabItem("Single Image"):
                        with gr.Row():
                            original_image = gr.Image(label="Original", type="numpy", interactive=False)
                            transformed_image = gr.Image(label="Transformed", type="numpy", interactive=False)
                        single_status = gr.Markdown("")

                    with gr.TabItem("All Images"):
                        transformed_gallery = gr.Gallery(
                            label="Transformed Images",
                            columns=3,
                            height=400,
                        )
                        all_status = gr.Markdown("")

                    with gr.TabItem("Animation"):
                        animation_output = gr.Image(label="Animation (GIF)", type="filepath", interactive=False)
                        animation_status = gr.Markdown("")

        # ==== Event Handlers ====

        def on_gallery_change(gallery_data):
            """Update when gallery changes."""
            if not gallery_data:
                return gr.update(maximum=0, value=0, visible=False), None
            num_images = len(gallery_data)
            return gr.update(maximum=num_images - 1, value=0, visible=num_images > 1), load_gallery_image(gallery_data, 0)

        def load_gallery_image(gallery_data, idx):
            """Load image from gallery at given index."""
            if not gallery_data or idx >= len(gallery_data):
                return None
            img_data = gallery_data[int(idx)]
            if isinstance(img_data, tuple):
                img_path = img_data[0]
            else:
                img_path = img_data
            try:
                img = Image.open(img_path).convert("RGB")
                return np.array(img)
            except:
                return None

        def on_index_change(gallery_data, idx):
            """Load image when index changes."""
            return load_gallery_image(gallery_data, idx)

        def update_transform_params(selected_transforms, use_v2):
            if not selected_transforms:
                updates = [gr.update(visible=False) for _ in all_params]
                updates.append("✅ Ready to apply transforms")
                updates.append("**Selected:** None")
                return updates

            selected_names = [display_to_name.get(t, "") for t in selected_transforms]
            selected_names = [n for n in selected_names if n]

            v2_only = []
            v1_only = []
            for name in selected_names:
                t_def = get_transform_by_name(name)
                if t_def:
                    if not t_def.v1_available:
                        v2_only.append(t_def.display_name)
                    if not t_def.v2_available:
                        v1_only.append(t_def.display_name)

            if v2_only and not use_v2:
                status = f"⚠️ {', '.join(v2_only)} require v2 API!"
            elif v1_only and use_v2:
                status = f"⚠️ {', '.join(v1_only)} only available in v1!"
            else:
                status = f"✅ {len(selected_names)} transform(s) selected"

            updates = []
            for t_def in ALL_TRANSFORMS:
                for p in t_def.params:
                    param_key = f"{t_def.name}_{p.name}"
                    if param_key in all_params:
                        is_visible = (t_def.name in selected_names)
                        updates.append(gr.update(visible=is_visible))

            updates.append(status)

            if selected_names:
                pipeline = " → ".join([f"**{n}**" for n in selected_names])
                selected_display = f"**Pipeline:** {pipeline}"
            else:
                selected_display = "**Selected:** None"
            updates.append(selected_display)

            return updates

        def apply_transform_handler(selected_transforms, use_v2, original_img, *param_values):
            if original_img is None:
                return None, "⚠️ Please upload an image first."

            if not selected_transforms:
                return original_img, "⚠️ Please select at least one transform."

            transform_names = [display_to_name.get(t, "") for t in selected_transforms]
            transform_names = [n for n in transform_names if n]

            if not transform_names:
                return original_img, "⚠️ No valid transforms selected."

            for name in transform_names:
                t_def = get_transform_by_name(name)
                if t_def:
                    if use_v2 and not t_def.v2_available:
                        return original_img, f"⚠️ {t_def.display_name} is not available in v2."
                    if not use_v2 and not t_def.v1_available:
                        return original_img, f"⚠️ {t_def.display_name} is not available in v1."

            params_dict = {}
            param_idx = 0
            for t_def in ALL_TRANSFORMS:
                for p in t_def.params:
                    param_key = f"{t_def.name}_{p.name}"
                    params_dict[param_key] = param_values[param_idx]
                    param_idx += 1

            try:
                result = apply_transforms(original_img, transform_names, params_dict, use_v2)
                pipeline = " → ".join(transform_names)
                info = f"✅ Applied: {pipeline}"
                return result, info
            except Exception as e:
                return original_img, f"❌ Error: {str(e)}"

        def apply_all_handler(gallery_data, selected_transforms, use_v2, *param_values):
            if not gallery_data:
                return [], "⚠️ Please upload images first."

            if not selected_transforms:
                return [], "⚠️ Please select at least one transform."

            transform_names = [display_to_name.get(t, "") for t in selected_transforms]
            transform_names = [n for n in transform_names if n]

            if not transform_names:
                return [], "⚠️ No valid transforms selected."

            params_dict = {}
            param_idx = 0
            for t_def in ALL_TRANSFORMS:
                for p in t_def.params:
                    param_key = f"{t_def.name}_{p.name}"
                    params_dict[param_key] = param_values[param_idx]
                    param_idx += 1

            results = []
            for img_data in gallery_data:
                if isinstance(img_data, tuple):
                    img_path = img_data[0]
                else:
                    img_path = img_data
                try:
                    img = Image.open(img_path).convert("RGB")
                    img_np = np.array(img)
                    result = apply_transforms(img_np, transform_names, params_dict, use_v2)
                    results.append(result)
                except Exception as e:
                    print(f"Error processing image: {e}")

            pipeline = " → ".join(transform_names)
            return results, f"✅ Applied to {len(results)} images: {pipeline}"

        def generate_animation_handler(selected_transforms, use_v2, original_img, num_frames, frame_duration, *param_values):
            if original_img is None:
                return None, "⚠️ Please upload an image first."

            if not selected_transforms:
                return None, "⚠️ Please select at least one transform."

            transform_names = [display_to_name.get(t, "") for t in selected_transforms]
            transform_names = [n for n in transform_names if n]

            if not transform_names:
                return None, "⚠️ No valid transforms selected."

            params_dict = {}
            param_idx = 0
            for t_def in ALL_TRANSFORMS:
                for p in t_def.params:
                    param_key = f"{t_def.name}_{p.name}"
                    params_dict[param_key] = param_values[param_idx]
                    param_idx += 1

            try:
                frames = generate_animation_frames(original_img, transform_names, params_dict, use_v2, int(num_frames))
                gif_path = create_gif(frames, int(frame_duration))
                pipeline = " → ".join(transform_names)
                return gif_path, f"✅ Generated {len(frames)} frames: {pipeline}"
            except Exception as e:
                return None, f"❌ Error: {str(e)}"

        # Connect events
        image_upload.change(fn=on_gallery_change, inputs=[image_upload], outputs=[current_image_idx, original_image])
        current_image_idx.change(fn=on_index_change, inputs=[image_upload, current_image_idx], outputs=[original_image])

        param_outputs = list(all_params.values()) + [v1_v2_status, selected_transforms_display]
        transform_multiselect.change(fn=update_transform_params, inputs=[transform_multiselect, use_v2_checkbox], outputs=param_outputs)
        use_v2_checkbox.change(fn=update_transform_params, inputs=[transform_multiselect, use_v2_checkbox], outputs=param_outputs)

        apply_inputs = [transform_multiselect, use_v2_checkbox, original_image] + list(all_params.values())
        apply_btn.click(fn=apply_transform_handler, inputs=apply_inputs, outputs=[transformed_image, single_status])

        apply_all_inputs = [image_upload, transform_multiselect, use_v2_checkbox] + list(all_params.values())
        apply_all_btn.click(fn=apply_all_handler, inputs=apply_all_inputs, outputs=[transformed_gallery, all_status])

        animation_inputs = [transform_multiselect, use_v2_checkbox, original_image, num_frames_slider, frame_duration_slider] + list(all_params.values())
        animation_btn.click(fn=generate_animation_handler, inputs=animation_inputs, outputs=[animation_output, animation_status])

        app.load(fn=update_transform_params, inputs=[transform_multiselect, use_v2_checkbox], outputs=param_outputs)

    return app


if __name__ == "__main__":
    app = build_interface()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
