# Torchvision Transform Simulator

A web application to visualize and experiment with all torchvision image transforms, supporting both v1 and v2 APIs.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7+-red.svg)
![Gradio](https://img.shields.io/badge/Gradio-6.0+-orange.svg)

## Features

- **30+ Transforms** - Geometry, Color, Miscellaneous, and Auto-Augmentation transforms
- **Multiple Image Support** - Upload and process multiple images at once
- **Multi-Transform Pipelines** - Select multiple transforms to apply in sequence (Compose)
- **v1/v2 API Toggle** - Switch between `torchvision.transforms` and `torchvision.transforms.v2`
- **Animation Mode** - Generate GIF animations showing random transform variations
- **Dynamic Parameters** - Interactive sliders for all transform parameters

## Supported Transforms

### Geometry
Resize, RandomCrop, CenterCrop, RandomResizedCrop, FiveCrop, TenCrop, RandomHorizontalFlip, RandomVerticalFlip, Pad, RandomRotation, RandomAffine, RandomPerspective, ElasticTransform

### Color
ColorJitter, Grayscale, RandomGrayscale, GaussianBlur, GaussianNoise*, RandomInvert, RandomPosterize, RandomSolarize, RandomAdjustSharpness, RandomAutocontrast, RandomEqualize, RandomChannelPermutation*, RandomPhotometricDistort*

### Miscellaneous
RandomErasing, JPEG*

### Auto-Augmentation
AutoAugment, RandAugment, TrivialAugmentWide, AugMix

\* *v2 API only*

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (Python package manager)

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/torchvision-transform-simulator.git
cd torchvision-transform-simulator

# Install dependencies with uv
uv sync
```

## Usage

```bash
# Start the application
uv run python app.py
```

Open your browser at: **http://localhost:7860**

### Basic Usage

1. **Upload Images** - Drag and drop or click to upload one or more images
2. **Select Transforms** - Choose transforms from the dropdown (multiple selection allowed)
3. **Adjust Parameters** - Use sliders to configure transform parameters
4. **Apply** - Click "Apply" for single image or "Apply to All" for batch processing

### Animation Mode

For transforms with random elements (RandomErasing, RandomRotation, etc.):

1. Select transforms with random behavior
2. Adjust "Number of Frames" and "Frame Duration" in Animation Settings
3. Click "Animation" to generate a GIF showing different random variations

## Screenshots

### Main Interface
Upload images, select transforms, and see results side-by-side.

### Multi-Transform Pipeline
Select multiple transforms to create a processing pipeline.

### Animation Mode
Generate GIF animations to visualize random transform variations.

## Dependencies

- `torch==2.7.1`
- `torchvision==0.22.1`
- `numpy<2`
- `gradio>=4.0`
- `pillow>=10.0`

## License

MIT License
