# Install LLama.cpp

## System

```bash
nvidia-smi
```

NVIDIA Corporation GB203 [GeForce RTX 5070 Ti] (rev a1)


## Libs

```bash
sudo apt update
sudo apt install -y git build-essential cmake openssl libssl-dev pkg-config
```

## CUDA Toolkit

RTX 50-series (Blackwell) requires upgrading to CUDA 12.8+ (120 / 120a), 
to check it

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv # Remove the decimal point from the output—for example, `12.0` becomes `120`.
```

To check the actual CUDA toolkit

```bash
nvcc --version
```

### Install additional newest [CUDA Toolkit](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#ubuntu-installation)

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install cuda-toolkit-13-5
```

Add environment variable

```bash
export PATH=${PATH}:/usr/local/cuda-13.5/bin
```


## Compile NVIDIA support

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
mkdir build
cd ..
cmake -B build -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.5 \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --config Release -j
ldd build/bin/libggml-cuda.so.1 | grep -Ei 'cudart|cublas'   # must show .so.13 
```


## Compile VULKAN support

Install development libs on Ubuntu

```bash
sudo apt update
sudo apt install -y libvulkan-dev glslc vulkan-tools spirv-headers glslang-tools glslang-dev
```

Re-build llama.cpp

```bash
cd llama.cpp
rm -rf build
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j
```


## Run models with `llama-server`

Several parameters are required to properly load and run a LLM with `llama.cpp`, list them at http://localhost:9931/v1/models.
See [OpenAI-API-ref](https://developers.openai.com/api/reference/overview)

Here is a quick reference list of the most useful parameters specifically for `llama-server`.

### Network & Access

| Parameter | Description |
|---|---|
| `--host <ip>` | Sets the listen IP address. Use `127.0.0.1` for local-only access or `0.0.0.0` to allow access from other devices on the network. |
| `--port <num>` | Sets the HTTP port for the Web UI and OpenAI-compatible API. Default: `8080`. |
| `--api-key <key>` | Requires clients to send a matching Bearer token in the Authorization header. |
| `--no-webui` | Disables the browser-based Web UI and runs as a headless API server. |
| `--path <dir>` | Serves custom static Web UI files from a local folder instead of the embedded interface. |
| `--timeout <sec>` | Sets the maximum read/write timeout in seconds. Default: `600`. |

### Concurrency & Slot Management

| Parameter | Description |
|---|---|
| `-np <n>` / `--parallel` | Sets the number of concurrent processing slots. It divides the total context (`-c`) across slots; use `1` for single-user mode to save VRAM. |
| `-cb` / `--cont-batching` | Processes concurrent requests together through continuous batching. |
| `--slot-save-path <dir>` | Sets a directory where KV cache states can be saved and restored to speed up repeated system prompts. |
| `--cache-reuse <n>` | Reuses overlapping KV cache prefixes when at least `<n>` tokens match, saving prompt-processing time. |

### Multi-Model & Router Mode

| Parameter | Description |
|---|---|
| `--models-dir <dir>` | Automatically discovers multiple `.gguf` models in the specified directory. |
| `--models-max <n>` | Caps the number of models that can remain loaded in memory in router mode. |
| `--sleep-idle-seconds <sec>` | Unloads inactive models from VRAM after the specified number of seconds. |
| `-a <name>` / `--alias` | Overrides the model name reported by the `/v1/models` API. |

### Model, VRAM & Chat Formatting

| Parameter | Description |
|---|---|
| `-m <path>` / `-hf <repo>:<quant>` | Loads a local `.gguf` model or downloads one directly from Hugging Face. |
| `-models-dir <path>` | It runs each model in a separate child process that can be loaded and unloaded on demand |
|  `--n-cpu-moe <N>` |  Keep the Mixture of Experts (MoE) weights of the first N layers in the CPU. |
| `-ngl <n>` / `--n-gpu-layers` | Offloads model layers to GPU VRAM. Use `99` or `-1` for full GPU offload. |
| `-n` / `--predict` / `--n-predict N`   |     number of tokens to predict (default: -1, -1 = infinity). |
| `-c <n>` / `--ctx-size` | Sets the total KV cache context size across all slots. |
| `-fa on` / `--flash-attn` | Enables Flash Attention to reduce KV cache VRAM usage and speed up prompt ingestion. |
| `-ctk <type>` / `-ctv <type>` | Quantizes Key/Value caches, for example with `q8_0`, to reduce VRAM usage. |
| `--jinja` | Enables Jinja chat templates for multi-turn conversations and OpenAI-compatible tool/function calling. |
| `--metrics` | Enables the Prometheus-compatible `/metrics` endpoint for throughput and token-speed monitoring. |
| `--sleep-idle-seconds` |  automatically unloads the model and frees its VRAM, then reloads it automatically on your next request. |


# Strata-Server

[Strata](https://github.com/niko1221/strata) allows to run big AI models on any consumer hardware: 
one-click install for Windows / Linux / Mac. Strata inference engine supports all Intel, AMD, Nvidia and Apple hardware.

This engine is specifically optimized for few models, 
e.g.: Qwen4-35B-A3B, Qwen3.8-Flash-Next, Tencent Hy4-Flash, Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B and Inkling-2-Mini.

Qwen4-35B-A3B appears to be much faster than the one ran by llama.cpp, VRAM consumption is almost the same.

See build notes at [strata-server.md](./strata-server.md)
