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

The frame budget grows with clip length up to three minutes, reaching **12 PixAI frames and 36 WD frames**. A 99% similarity check compares small regions to preserve local changes. A static clip may need only one prediction.

For longer videos, FrameTag spreads candidate timestamps across the full timeline, seeks to nearby keyframes and decodes forward. Short clips and animations are decoded sequentially. If seeking fails, FrameTag restarts from the beginning. It skips isolated damaged frames, reports them on `stderr` and returns an error if no frames can be decoded.

### Supported formats

| Media | Common formats |
| --- | --- |
| Images | JPEG (JPG), PNG, WebP, HEIC, HEIF, AVIF, TIFF, BMP |
| Images (Animated) | GIF, APNG, animated WebP, animated AVIF |
| Videos | MP4, MOV, M4V, MKV, WebM, AVI, MPEG-TS |

FrameTag tags the first page of a multi-page TIFF or other non-animated image container.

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

After downloading, run `chmod +x frametag` in the download folder. The executable is ad hoc signed and has no Apple notarization. If macOS blocks a trusted download, use **System Settings → Privacy & Security → Open Anyway**.

---

## Usage

Open a terminal in `dist/` or wherever you copied `frametag`. Pass one or more local files or folders.

```bash
./frametag image.jpg
./frametag animation.gif --threshold 70
./frametag image.jpg --categories general,character,copyright
./frametag image.jpg --categories character,rating --grouped
./frametag "my video.mp4" --parallel 2 > tags.json
./frametag first.jpg second.png clip.mp4 > tags.jsonl
./frametag ./photos --recursive --parallel 5 > photos.jsonl
```

### Parameters

| Parameter | Description |
| --- | --- |
| `PATH ...` | Files or folders in the order you want to process them. Quote paths containing spaces. |
| `--recursive` | Include subfolders. The default scans only the top level. |
| `--parallel N` | Run up to `N` inference workers. Requires an integer from 1 to 5. Defaults to 1 when omitted. |
| `--threshold N` | Minimum confidence as a whole percentage from 0 to 100. Defaults to 50. WD uses the higher of 80 and this value. |
| `--categories LIST` | Include only the listed categories, separated by commas. Defaults to all six. |
| `--grouped` | Group tags by category. The default JSON is flat. |
| `-h`, `--help` | Show usage and exit. |

Categories follow PixAI's order of `general`, `character`, `copyright`, `style`, `meta`, and `rating`. The `style` category contains artist names. Both models use `rating:g` (general), `rating:s` (sensitive), `rating:q` (questionable), and `rating:e` (explicit).

### Device

Each worker processes one image or frame at a time and reuses its model session. FrameTag decodes the next image while the current one is being tagged, even with one worker. With `--parallel N`, up to `N` workers can tag consecutive images or distinct frames from the same video. Results stay in input order.

At startup, FrameTag estimates available RAM and budgets 2.5 GiB per worker plus 0.5 GiB of headroom. If necessary, it reduces the worker count to a minimum of one and reports the change on `stderr`. With 3 GiB available, `--parallel 5` uses one worker.

Actual memory use and speed depend on the media and hardware. A single still image always uses one worker.

FrameTag uses Metal when available. To run on the CPU alone, set `FRAMETAG_DEVICE` for that command.

```bash
FRAMETAG_DEVICE=cpu ./frametag image.jpg
```

### Output

FrameTag writes results to `stdout` and reports progress, decoding and inference times, throughput, and peak memory on `stderr`. A single file returns one JSON object.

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

### Multiple files and folders

Multiple paths or a folder produce JSON Lines, one object per file. FrameTag sorts folder contents naturally, so `IMG_9.jpg` comes before `IMG_10.jpg`. It skips unsupported extensions, symbolic links and macOS metadata files beginning with `._`. A folder with one matching file still returns its path.

```jsonl
{"file":"first.jpg","tags":{"outdoors":0.98,"sunset":0.87}}
{"file":"missing.png","error":"No such file or directory"}
{"file":"clip.mp4","tags":{"water":0.93}}
```

FrameTag continues after file errors and exits with `1` if any file failed. A successful run exits with `0`. Invalid arguments exit immediately with `2`. A failed single-file command writes only to `stderr`.

---

## Updating

GitHub Actions updates the [same download](https://github.com/chrisquices/cli-frametag/releases/latest/download/frametag) after a push to `main` passes the build and tests. Replace your copy of `frametag` to update both models and their vocabularies.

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

### Tests

Run `python3 tests/test_frametag.py` to check the CLI and frame selection without model weights.

After building, run `.build/venv/bin/python tests/test_video.py` to test video decoding and both embedded models. The tests generate temporary media using `ffmpeg` with `libx264`, `ffprobe` and `img2webp` (`brew install ffmpeg webp`).
