<h1 align="center">FrameTag</h1>

<br />

<div align="center">
    <img src="./src/img/logo.svg" alt="FrameTag" height="100">
</div>

<br />

<p align="center">
    Tag local images, animations and videos.
    <br />
    <br />
    <br />
    <img height="32" src="https://img.shields.io/badge/C%2B%2B-00599C?style=for-the-badge&amp;logo=cplusplus&amp;logoColor=white" alt="C++" />
    <img height="32" src="https://img.shields.io/badge/ONNX_Runtime-222222?style=for-the-badge&amp;logo=onnx&amp;logoColor=white" alt="ONNX Runtime" />
    <img height="32" src="https://img.shields.io/badge/FFmpeg-007808?style=for-the-badge&amp;logo=ffmpeg&amp;logoColor=white" alt="FFmpeg" />
</p>

<br />

<p align="center">
    <a href="#1-what-is-frametag">What is FrameTag?</a> ·
    <a href="#2-requirements">Requirements</a> ·
    <a href="#3-installation">Installation</a> ·
    <a href="#4-usage">Usage</a> ·
    <a href="#5-building-the-binary">Building the Binary</a>
</p>

<br />

## 1. What is FrameTag?

FrameTag identifies subjects, characters and visual styles in local media. PixAI processes still images. For video and animation, FrameTag samples frames and combines predictions from PixAI and WD. Both models run offline.

In command-line mode, each file produces one JSON line. Success returns `result.tags` and a null `error`. For directory inputs, `result.file` identifies the path. Failure returns a null `result` and an `error` with `id`, `message` and the file path when available. Progress and diagnostics go to standard error. Set `FRAMETAG_DEVICE=cpu` to disable Metal.

---

## 2. Requirements

### 2.1 Running FrameTag

- Apple silicon Mac running macOS 14 or later.
- About 1.66 GB of disk space for the executable, including both models.

### 2.2 Building from source

- Xcode Command Line Tools and Python 3.12 with pip and venv.
- Internet access for the initial download of model weights and build dependencies.

---

## 3. Installation

Run `./build.sh` from the project folder. Copy `dist/frametag` to a directory on your PATH to use it from anywhere.

```bash
chmod +x ./dist/frametag
./dist/frametag --help
```

---

## 4. Usage

### 4.1 Commands

Build FrameTag.

```bash
./build.sh
```

Supply one file or directory with explicit tagging options.

**Warm worker**

Use `--worker true --idle-timeout-seconds 5` to process one task at a time in the same process. Wait for `ready`, then send one JSON object per line on stdin. The first request has 10 seconds to arrive. After each task, the worker waits the specified number of idle seconds. Set `0` to exit after the first task. Closing stdin ends the worker after pending input.

```json
{"id":"42","options":{"input":"image.jpg","threshold":50,"categories":"all","recursive":false,"grouped":false}}
```

Use a nonempty string `id` (up to 512 bytes) and put all task flags in `options`, without the leading dashes. Keys can be sent in any order. Each line is limited to 64 KiB. Worker tasks cannot read another stdin stream.

Read JSON Lines on stdout. Each `result.event` is `ready`, `progress` (percent), `output` (the original result in `data`) or `completed` (exit code in `exit_code`). Errors carry `error.event` set to `error`. Use `task_id` to associate events with the request and wait for `completed` before sending the next one.

```bash
./dist/frametag
```

Show usage and exit.

```bash
./dist/frametag --help
```

Print the CLI contract as JSON.

```bash
./dist/frametag --describe
```

Start a persistent JSON Lines worker with an explicit idle timeout.

```bash
./dist/frametag --worker true --idle-timeout-seconds 5
```

<details>
<summary><strong>worker parameters</strong></summary>

- `--worker` (boolean) — Start a persistent JSON Lines worker.
- `--idle-timeout-seconds` (integer) — Idle seconds before the worker exits or MCP unloads its models. Set to 0 for immediate release after each task.

</details>

Start the `frametag` MCP tool over stdio.

Configure your client with the absolute path to the executable and the arguments below. Models load on demand. The idle timeout unloads them between calls without disconnecting the client. Use `0` to unload after every call.

Pass the same five tagging options as JSON. Each request fits on one line of up to 64 KiB. A single file returns the usual `result.tags` and `error` in both text and structured content.

For a folder, each call returns up to 25 entries in `result.files`. Repeat the call with `result.next_cursor` as `cursor` until it is null. Each instance handles one call at a time and returns `busy` for overlapping calls. Cancel a running call through your MCP client.

```bash
./dist/frametag --mcp --idle-timeout-seconds 5
```

<details>
<summary><strong>mcp parameters</strong></summary>

- `--idle-timeout-seconds` (integer) — Idle seconds before the worker exits or MCP unloads its models. Set to 0 for immediate release after each task.

</details>

### 4.2 Parameters

<details>
<summary><strong>Parameters</strong></summary>

- `--input` (string) — Path to one media file or directory.
- `--threshold` (integer) — Minimum confidence in percent (integer, 0–100).
- `--categories` (string) — Use all or a comma-separated list of general, character, copyright, style, meta and rating.
- `--recursive` (boolean) — Include subdirectories when scanning folders.
- `--grouped` (boolean) — Group tags by category instead of returning a flat list.

</details>

### 4.3 Examples

<details>
<summary><strong>Tag a single image</strong></summary>

```bash
./dist/frametag \
    --input image.jpg \
    --threshold 50 \
    --categories all \
    --recursive false \
    --grouped false
```

</details>

<details>
<summary><strong>Group character and rating tags for a video</strong></summary>

```bash
./dist/frametag \
    --input 'my video.mp4' \
    --threshold 50 \
    --categories character,rating \
    --recursive false \
    --grouped true
```

</details>

<details>
<summary><strong>Scan a folder and its subfolders</strong></summary>

```bash
./dist/frametag \
    --input ./photos \
    --threshold 70 \
    --categories all \
    --recursive true \
    --grouped false
```

</details>

<details>
<summary><strong>Start a worker with a five-second idle timeout</strong></summary>

```bash
./dist/frametag --worker true --idle-timeout-seconds 5
```

</details>

---

## 5. Building the Binary

Build FrameTag.

```bash
./build.sh
```

---

[Back to top ↑](#1-what-is-frametag)
