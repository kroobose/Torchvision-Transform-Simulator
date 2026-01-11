"""
Transform Registry for Torchvision Transform Simulator.
Contains definitions for all supported transforms with their parameters.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Literal
from enum import Enum


class ParamType(Enum):
    """Parameter types for transform controls."""
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    CHOICE = "choice"
    INT_PAIR = "int_pair"
    FLOAT_PAIR = "float_pair"


@dataclass
class TransformParam:
    """Definition of a transform parameter."""
    name: str
    label: str
    param_type: ParamType
    default: Any
    min_val: Any = None
    max_val: Any = None
    step: Any = None
    choices: list = field(default_factory=list)
    description: str = ""


@dataclass
class TransformDef:
    """Definition of a transform."""
    name: str
    display_name: str
    category: str
    description: str
    params: list[TransformParam] = field(default_factory=list)
    v1_available: bool = True
    v2_available: bool = True
    v1_class_name: str = None  # If different from name
    v2_class_name: str = None  # If different from name


# ==============================================================================
# GEOMETRY TRANSFORMS
# ==============================================================================

GEOMETRY_TRANSFORMS = [
    TransformDef(
        name="Resize",
        display_name="Resize",
        category="Geometry",
        description="Resize the input to the given size.",
        params=[
            TransformParam("size", "Size", ParamType.INT, 256, 32, 1024, 8),
        ],
    ),
    TransformDef(
        name="RandomCrop",
        display_name="Random Crop",
        category="Geometry",
        description="Crop the input at a random location.",
        params=[
            TransformParam("size", "Size", ParamType.INT, 224, 32, 512, 8),
            TransformParam("padding", "Padding", ParamType.INT, 0, 0, 64, 1),
        ],
    ),
    TransformDef(
        name="CenterCrop",
        display_name="Center Crop",
        category="Geometry",
        description="Crop the input at the center.",
        params=[
            TransformParam("size", "Size", ParamType.INT, 224, 32, 512, 8),
        ],
    ),
    TransformDef(
        name="RandomResizedCrop",
        display_name="Random Resized Crop",
        category="Geometry",
        description="Crop a random portion of the input and resize it to a given size.",
        params=[
            TransformParam("size", "Size", ParamType.INT, 224, 32, 512, 8),
            TransformParam("scale_min", "Scale Min", ParamType.FLOAT, 0.08, 0.01, 1.0, 0.01),
            TransformParam("scale_max", "Scale Max", ParamType.FLOAT, 1.0, 0.1, 1.0, 0.01),
            TransformParam("ratio_min", "Ratio Min", ParamType.FLOAT, 0.75, 0.1, 2.0, 0.05),
            TransformParam("ratio_max", "Ratio Max", ParamType.FLOAT, 1.33, 0.5, 3.0, 0.05),
        ],
    ),
    TransformDef(
        name="RandomHorizontalFlip",
        display_name="Random Horizontal Flip",
        category="Geometry",
        description="Horizontally flip the input with a given probability.",
        params=[
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="RandomVerticalFlip",
        display_name="Random Vertical Flip",
        category="Geometry",
        description="Vertically flip the input with a given probability.",
        params=[
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="Pad",
        display_name="Pad",
        category="Geometry",
        description="Pad the input on all sides.",
        params=[
            TransformParam("padding", "Padding", ParamType.INT, 10, 0, 100, 1),
            TransformParam("fill", "Fill Value", ParamType.INT, 0, 0, 255, 1),
            TransformParam("padding_mode", "Padding Mode", ParamType.CHOICE, "constant",
                          choices=["constant", "edge", "reflect", "symmetric"]),
        ],
    ),
    TransformDef(
        name="RandomRotation",
        display_name="Random Rotation",
        category="Geometry",
        description="Rotate the input by a random angle.",
        params=[
            TransformParam("degrees", "Max Degrees", ParamType.FLOAT, 45, 0, 180, 5),
            TransformParam("fill", "Fill Value", ParamType.INT, 0, 0, 255, 1),
        ],
    ),
    TransformDef(
        name="RandomAffine",
        display_name="Random Affine",
        category="Geometry",
        description="Random affine transformation keeping center invariant.",
        params=[
            TransformParam("degrees", "Max Degrees", ParamType.FLOAT, 30, 0, 180, 5),
            TransformParam("translate_x", "Translate X", ParamType.FLOAT, 0.1, 0.0, 0.5, 0.05),
            TransformParam("translate_y", "Translate Y", ParamType.FLOAT, 0.1, 0.0, 0.5, 0.05),
            TransformParam("scale_min", "Scale Min", ParamType.FLOAT, 0.9, 0.5, 1.0, 0.05),
            TransformParam("scale_max", "Scale Max", ParamType.FLOAT, 1.1, 1.0, 2.0, 0.05),
            TransformParam("shear", "Shear", ParamType.FLOAT, 10, 0, 45, 1),
        ],
    ),
    TransformDef(
        name="RandomPerspective",
        display_name="Random Perspective",
        category="Geometry",
        description="Perform a random perspective transformation.",
        params=[
            TransformParam("distortion_scale", "Distortion Scale", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="ElasticTransform",
        display_name="Elastic Transform",
        category="Geometry",
        description="Transform the input with elastic deformations.",
        params=[
            TransformParam("alpha", "Alpha", ParamType.FLOAT, 50.0, 0.0, 200.0, 5.0),
            TransformParam("sigma", "Sigma", ParamType.FLOAT, 5.0, 1.0, 20.0, 0.5),
        ],
    ),
    TransformDef(
        name="FiveCrop",
        display_name="Five Crop",
        category="Geometry",
        description="Crop the image into four corners and the central crop.",
        params=[
            TransformParam("size", "Size", ParamType.INT, 100, 32, 256, 8),
        ],
    ),
    TransformDef(
        name="TenCrop",
        display_name="Ten Crop",
        category="Geometry",
        description="Crop the image into four corners, central crop, and their flipped versions.",
        params=[
            TransformParam("size", "Size", ParamType.INT, 100, 32, 256, 8),
            TransformParam("vertical_flip", "Vertical Flip", ParamType.BOOL, False),
        ],
    ),
]

# ==============================================================================
# COLOR TRANSFORMS
# ==============================================================================

COLOR_TRANSFORMS = [
    TransformDef(
        name="ColorJitter",
        display_name="Color Jitter",
        category="Color",
        description="Randomly change brightness, contrast, saturation and hue.",
        params=[
            TransformParam("brightness", "Brightness", ParamType.FLOAT, 0.4, 0.0, 1.0, 0.05),
            TransformParam("contrast", "Contrast", ParamType.FLOAT, 0.4, 0.0, 1.0, 0.05),
            TransformParam("saturation", "Saturation", ParamType.FLOAT, 0.4, 0.0, 1.0, 0.05),
            TransformParam("hue", "Hue", ParamType.FLOAT, 0.1, 0.0, 0.5, 0.05),
        ],
    ),
    TransformDef(
        name="Grayscale",
        display_name="Grayscale",
        category="Color",
        description="Convert images to grayscale.",
        params=[
            TransformParam("num_output_channels", "Output Channels", ParamType.CHOICE, 3,
                          choices=[1, 3]),
        ],
    ),
    TransformDef(
        name="RandomGrayscale",
        display_name="Random Grayscale",
        category="Color",
        description="Randomly convert image to grayscale with a probability.",
        params=[
            TransformParam("p", "Probability", ParamType.FLOAT, 0.1, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="GaussianBlur",
        display_name="Gaussian Blur",
        category="Color",
        description="Blur image with a randomly chosen Gaussian blur kernel.",
        params=[
            TransformParam("kernel_size", "Kernel Size", ParamType.INT, 5, 3, 31, 2),
            TransformParam("sigma_min", "Sigma Min", ParamType.FLOAT, 0.1, 0.1, 5.0, 0.1),
            TransformParam("sigma_max", "Sigma Max", ParamType.FLOAT, 2.0, 0.5, 10.0, 0.1),
        ],
    ),
    TransformDef(
        name="GaussianNoise",
        display_name="Gaussian Noise",
        category="Color",
        description="Add gaussian noise to images.",
        params=[
            TransformParam("mean", "Mean", ParamType.FLOAT, 0.0, 0.0, 1.0, 0.01),
            TransformParam("sigma", "Sigma", ParamType.FLOAT, 0.1, 0.01, 0.5, 0.01),
        ],
        v1_available=False,  # Only in v2
    ),
    TransformDef(
        name="RandomInvert",
        display_name="Random Invert",
        category="Color",
        description="Invert the colors with a given probability.",
        params=[
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="RandomPosterize",
        display_name="Random Posterize",
        category="Color",
        description="Reduce the number of bits for each color channel.",
        params=[
            TransformParam("bits", "Bits", ParamType.INT, 4, 1, 8, 1),
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="RandomSolarize",
        display_name="Random Solarize",
        category="Color",
        description="Solarize by inverting all pixel values above a threshold.",
        params=[
            TransformParam("threshold", "Threshold", ParamType.FLOAT, 128, 0, 255, 1),
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="RandomAdjustSharpness",
        display_name="Random Adjust Sharpness",
        category="Color",
        description="Adjust the sharpness with a given probability.",
        params=[
            TransformParam("sharpness_factor", "Sharpness Factor", ParamType.FLOAT, 2.0, 0.0, 5.0, 0.1),
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="RandomAutocontrast",
        display_name="Random Autocontrast",
        category="Color",
        description="Autocontrast the pixels with a given probability.",
        params=[
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="RandomEqualize",
        display_name="Random Equalize",
        category="Color",
        description="Equalize the histogram with a given probability.",
        params=[
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
        ],
    ),
    TransformDef(
        name="RandomChannelPermutation",
        display_name="Random Channel Permutation",
        category="Color",
        description="Randomly permute the channels of an image.",
        params=[],
        v1_available=False,  # Only in v2
    ),
    TransformDef(
        name="RandomPhotometricDistort",
        display_name="Random Photometric Distort",
        category="Color",
        description="Randomly distorts the image as used in SSD detector.",
        params=[
            TransformParam("brightness_factor", "Brightness", ParamType.FLOAT, 0.125, 0.0, 0.5, 0.01),
            TransformParam("contrast_factor", "Contrast", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.05),
            TransformParam("saturation_factor", "Saturation", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.05),
            TransformParam("hue_factor", "Hue", ParamType.FLOAT, 0.05, 0.0, 0.5, 0.01),
        ],
        v1_available=False,  # Only in v2
    ),
]

# ==============================================================================
# MISCELLANEOUS TRANSFORMS
# ==============================================================================

MISC_TRANSFORMS = [
    TransformDef(
        name="RandomErasing",
        display_name="Random Erasing",
        category="Misc",
        description="Randomly erase a rectangle region in the input image.",
        params=[
            TransformParam("p", "Probability", ParamType.FLOAT, 0.5, 0.0, 1.0, 0.1),
            TransformParam("scale_min", "Scale Min", ParamType.FLOAT, 0.02, 0.01, 0.5, 0.01),
            TransformParam("scale_max", "Scale Max", ParamType.FLOAT, 0.33, 0.1, 1.0, 0.01),
            TransformParam("ratio_min", "Ratio Min", ParamType.FLOAT, 0.3, 0.1, 2.0, 0.05),
            TransformParam("ratio_max", "Ratio Max", ParamType.FLOAT, 3.3, 1.0, 5.0, 0.1),
        ],
    ),
    TransformDef(
        name="JPEG",
        display_name="JPEG Compression",
        category="Misc",
        description="Apply JPEG compression and decompression.",
        params=[
            TransformParam("quality", "Quality", ParamType.INT, 75, 1, 100, 1),
        ],
        v1_available=False,  # Only in v2
    ),
]

# ==============================================================================
# AUTO-AUGMENTATION TRANSFORMS
# ==============================================================================

AUTOAUG_TRANSFORMS = [
    TransformDef(
        name="AutoAugment",
        display_name="AutoAugment",
        category="AutoAug",
        description="AutoAugment data augmentation based on learned policies.",
        params=[
            TransformParam("policy", "Policy", ParamType.CHOICE, "IMAGENET",
                          choices=["IMAGENET", "CIFAR10", "SVHN"]),
        ],
    ),
    TransformDef(
        name="RandAugment",
        display_name="RandAugment",
        category="AutoAug",
        description="RandAugment with reduced search space.",
        params=[
            TransformParam("num_ops", "Num Operations", ParamType.INT, 2, 1, 5, 1),
            TransformParam("magnitude", "Magnitude", ParamType.INT, 9, 1, 30, 1),
        ],
    ),
    TransformDef(
        name="TrivialAugmentWide",
        display_name="TrivialAugment Wide",
        category="AutoAug",
        description="Dataset-independent tuning-free data augmentation.",
        params=[
            TransformParam("num_magnitude_bins", "Magnitude Bins", ParamType.INT, 31, 10, 50, 1),
        ],
    ),
    TransformDef(
        name="AugMix",
        display_name="AugMix",
        category="AutoAug",
        description="AugMix data augmentation for robustness.",
        params=[
            TransformParam("severity", "Severity", ParamType.INT, 3, 1, 10, 1),
            TransformParam("mixture_width", "Mixture Width", ParamType.INT, 3, 1, 5, 1),
            TransformParam("chain_depth", "Chain Depth", ParamType.INT, -1, -1, 5, 1),
            TransformParam("alpha", "Alpha", ParamType.FLOAT, 1.0, 0.1, 5.0, 0.1),
        ],
    ),
]

# ==============================================================================
# ALL TRANSFORMS
# ==============================================================================

ALL_TRANSFORMS = GEOMETRY_TRANSFORMS + COLOR_TRANSFORMS + MISC_TRANSFORMS + AUTOAUG_TRANSFORMS


def get_transform_by_name(name: str) -> TransformDef | None:
    """Get a transform definition by its name."""
    for t in ALL_TRANSFORMS:
        if t.name == name:
            return t
    return None


def get_transforms_by_category(category: str) -> list[TransformDef]:
    """Get all transforms in a given category."""
    return [t for t in ALL_TRANSFORMS if t.category == category]


def get_all_transform_names() -> list[str]:
    """Get list of all transform names."""
    return [t.name for t in ALL_TRANSFORMS]


def get_categorized_transforms() -> dict[str, list[TransformDef]]:
    """Get transforms organized by category."""
    categories = {}
    for t in ALL_TRANSFORMS:
        if t.category not in categories:
            categories[t.category] = []
        categories[t.category].append(t)
    return categories
