# Installing Strata on Linux

[Strata](https://github.com/niko1221/strata) allows to run big AI models on any consumer hardware: 
one-click install for Windows / Linux / Mac. Strata inference engine supports all Intel, AMD, Nvidia and Apple hardware. 

These instructions follow the actual build path used on this machine (CUDA 13.5, compute
capability 120), with the `setup.sh` script handling everything afterwards.

## System details (reference machine)

| Item | Details |
|------|---------|
| GPU | NVIDIA GeForce RTX 5070 Ti (16 GB VRAM, sm_120 / compute capability 120) |
| Driver | NVIDIA-SMI 620.73.04 (KMD 620.73.04, CUDA UMD 13.5) |
| CUDA toolkit | `/usr/local/cuda-13.5` |
| CMake | 4.2.3 |
| Python | 3.12.10 (system python3, used by `setup.sh`'s venv) |
| RAM | 29 GiB total (8 GiB swap) |

## Prerequisites

- An NVIDIA GPU and driver installed (for AMD Radeon cards, see `docs/AMD_HIP.md` instead).
- CUDA toolkit installed (here: `/usr/local/cuda-13.5`).
- CMake installed.
- Python 3.10+ with `venv` and `pip` (Debian/Ubuntu: `sudo apt install python3-venv python3-pip`).

## Step 1 — Build the engine manually

Configure the build with CUDA enabled, pointing CMake at the CUDA toolkit and setting the
architecture for the GPU (sm_120):

```sh
cmake -S engine -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.5 \
  -DCMAKE_CUDA_ARCHITECTURES=120
```

Then build the `strata` target:

```sh
cmake --build build --target strata -j8
```

## Step 2 — Run the setup script (build, but don't start)

```sh
./setup.sh --build --no-start
```

The script creates the Python virtual environment (`.venv`) in `terminal/`, installs any
missing Python packages via apt/dnf (it will ask for sudo if needed), and follows its own
prompts. On NixOS (or with `STRATA_UV=1`) it uses `uv` instead of the standard venv.

## Step 3 — Run the server

```sh
./setup.sh
```

First runs install everything and start the model; later runs just start it.

## Web GUI

Once the server is running, a web GUI is served at:

```
http://127.0.0.1:8080/
```

- The same port also exposes the OpenAI-compatible API (`http://127.0.0.1:8080/v1`),
  which is what the model endpoint (`qwen4-35b`) is served from.
- The GUI is reachable from the localhost only; open it in any browser on this machine.
- A quick health check: `curl http://127.0.0.1:8080/v1/models` returns the loaded model list.

### Changing the port

The port is configurable:

- **Config file:** `terminal/strata-qwen4-35b-a3b-compact.json` has `"port": 8080` — change
  it to any free port (e.g. `90`).
- **Launch flag:** `strata launch --port N` (see `docs/TERMINAL_LAUNCH.md`); `--access`
  controls who can reach it (`local|lan|cloudflare|tailscale`).
- **Direct server run:** `python -m serve.server --engine strata --config strata.json --port N`.

Note: a different `--port` runs the server beside the first one, but two big models may not
fit in graphics memory together.

### Customizing the data folder

Setup remembers the data folder in its settings file — on Linux:
`~/.config/strata/settings.json`, under the `data_dir` entry (this machine:
`/home/max/workspace/Strata-data`).

- Choose another place with `--data-dir DIR` (model files, packs, MTP layer) or
  `--models-dir DIR` (the GGUF files only).
- Setup also remembers the folder after you moved or reinstalled Strata.
- Delete the `data_dir` entry (or the folder) to reset to the default location.

## Notes

- If the setup script fails half-way and leaves a `.venv` without pip, it deletes it and
  starts over — just run `./setup.sh` again.
- Adjust `-DCMAKE_CUDA_ARCHITECTURES` to match your GPU (e.g. `89` for Ada Lovelace,
  `90` for Hopper); `120` is Blackwell.
- Point `-DCMAKE_CUDA_COMPILER` and `-DCUDAToolkit_ROOT` at wherever your CUDA toolkit
  lives.