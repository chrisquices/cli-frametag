<br />
<div align="center">
    <img src="./src/img/logo.svg" alt="Logo" height="100">
</div>


<h1 align="center">FrameTag</h1>

<p align="center">
    A standalone command-line tool that tags images, videos, and animations locally and returns confidence scores as JSON.
    <br />
    <br />
    <br />
    <a href="https://isocpp.org/">
        <img height="32" src="https://img.shields.io/badge/C%2B%2B-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++ Badge" />
    </a>
    <a href="https://onnxruntime.ai/">
        <img height="32" src="https://img.shields.io/badge/ONNX_Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime Badge" />
    </a>
    <a href="https://ffmpeg.org/">
        <img height="32" src="https://img.shields.io/badge/FFmpeg-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" alt="FFmpeg Badge" />
    </a>
    <a href="https://developer.apple.com/metal/">
        <img height="32" src="https://img.shields.io/badge/Metal-111111?style=for-the-badge&logo=apple&logoColor=white" alt="Metal Badge" />
    </a>
</p>

---

## Overview

FrameTag runs offline as a single executable. You can copy it between supported Macs and run it from a terminal or script.

PixAI tags still images and representative frames from videos and animations. WD EVA02 tags additional distinct frames.

The frame budget grows with clip length up to three minutes, reaching **12 PixAI frames and 36 WD frames**. Longer videos use the same limits across the full timeline. A 99% similarity check compares small regions to preserve local changes. A static clip may need only one prediction.

### Supported formats

| Media | Common formats |
| --- | --- |
| Images | JPEG (JPG), PNG, WebP, HEIC, HEIF, AVIF, TIFF, BMP |
| Images (Animated) | GIF, APNG, animated WebP |
| Videos | MP4, MOV, M4V, MKV, WebM, AVI, MPEG-TS |

Video support also depends on the codec. The built-in FFmpeg decoder supports H.264, HEVC (H.265), AV1, VP8, VP9, and ProRes, among others.

---

## Requirements

### Running FrameTag

- A Mac with Apple silicon (`arm64`) running macOS 14 or later
- About 1.66 GB of disk space for the executable

The executable includes both FP16 models, their tag vocabularies, ONNX Runtime, and FFmpeg.

### Building from source

To [build the binary](#building-the-binary), you also need the following.

- Xcode Command Line Tools
- Python 3.12 with `pip` and `venv`
- `pkg-config`
- Internet access to download any missing dependencies or model weights

---

## Download

[Download FrameTag for macOS (Apple silicon)](https://github.com/chrisquices/cli-frametag/releases/latest/download/frametag)

---

## Usage

Open a terminal in `dist/` or wherever you copied `frametag`. Pass one local file per command.

```bash
./frametag image.jpg
./frametag animation.gif --threshold 70
./frametag image.jpg --categories general,character,copyright
./frametag image.jpg --categories character,rating --grouped
./frametag "my video.mp4" > tags.json
```

### Parameters

| Parameter | Description |
| --- | --- |
| `FILE` | Path to an image, video, or animation. Quote paths containing spaces. |
| `--threshold N` | Minimum PixAI confidence as a whole percentage from 0 to 100. Defaults to 50. WD EVA02 stays at 80%. |
| `--categories LIST` | Include only the listed categories, separated by commas. Defaults to all six. |
| `--grouped` | Group tags by category. The default JSON is flat. |
| `--help` | Show usage and exit. |
| `--version` | Print the installed version and exit. |

Categories follow PixAI's order of `general`, `character`, `copyright`, `style`, `meta`, and `rating`. The `style` category contains artist names. Both models use `rating:g` (general), `rating:s` (sensitive), `rating:q` (questionable), and `rating:e` (explicit).

### Device

FrameTag uses Metal when available. To run on the CPU alone, set `FRAMETAG_DEVICE` for that command.

```bash
FRAMETAG_DEVICE=cpu ./frametag image.jpg
```

### Output

FrameTag writes JSON to `stdout` and sends progress, timings, and errors to `stderr`. Use `> tags.json` to save just the results.

```json
{
  "tags": {
    "outdoors": 0.98,
    "sunset": 0.87
  }
}
```

Each normalized booru tag appears once, sorted by its highest qualifying score across all frames and models. Shared tags use PixAI's category.

With `--categories general,character --grouped`, only those two categories appear. A selected category stays empty if no tags meet the threshold.

```json
{
  "tags": {
    "general": {
      "outdoors": 0.98,
      "sunset": 0.87
    },
    "character": {}
  }
}
```

---

## Updating

Replace `frametag` with the newer executable. Both models and their vocabularies update together. Saved JSON files remain unchanged.

---

## Building the Binary

Run these commands from the project root.

```bash
python3.12 -m venv .build/venv
.build/venv/bin/python -m pip install -r tools/requirements.txt
.build/venv/bin/python tools/fetch_fp16.py
.build/venv/bin/python tools/build.py
```

The fetch script downloads only the FP16 weights. Keep the supplied vocabularies in `src/models/pixai-tagger-v1.0/tags.json` and `src/models/wd-eva02-large-tagger-v3/selected_tags.csv`.

The build checks the model files and vocabularies against `src/models/models.sha256`, embeds them, and statically links FFmpeg and ONNX Runtime. It verifies the ad hoc signature before writing `dist/frametag`.
