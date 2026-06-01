# HiSLM — Day 1 Report
**Project:** Hierarchical Small Language Model Inference for Heterogeneous IoT Edge Devices
**Date:** Day 1
**Hardware:** Jetson AGX Orin 32GB (Master Node) + Jetson Orin NX 8GB (Worker Node — pending)
**Researcher:** Devansh Singh | Supervisor: Dr. Amogth Tarachand | Collaborator: Aditya Srivastava

---

## 1. Objectives for Day 1

- Validate AGX Orin hardware and system environment
- Confirm CUDA, GPU, and memory readiness
- Set up Python virtual environment
- Install a working GPU-enabled PyTorch build
- Verify GPU compute with tensor operations

---

## 2. Hardware & System Verification

All core system parameters verified successfully.

| Component | Value |
|-----------|-------|
| JetPack | 6.2.1 |
| L4T | r36.4 |
| CUDA | 12.6 |
| Kernel | 5.15.148-tegra |
| Python | 3.10.12 |
| RAM | ~30GB total / ~27GB available |
| Swap | ~15GB |
| GPU | GR3D active via tegrastats |
| CPU Temp | ~42°C |
| GPU Temp | ~38°C |

**Result:** System thermally stable. All hardware verified operational.

---

## 3. APT Package Manager Issue

**Problem encountered** while running:
```bash
sudo apt install -y git cmake build-essential libcurl4-openssl-dev
```

APT failed on several NVIDIA L4T packages:
```
nvidia-l4t-bootloader
nvidia-l4t-kernel
nvidia-l4t-kernel-headers
nvidia-l4t-jetson-io
nvidia-l4t-kernel-dtbs
```

**Root cause identified:**
```
ERROR: 3701--0004--1--jetson-agx-orin-d315ao does not match any known boards
```

The device uses a **custom carrier board (BSP)** — `jetson-agx-orin-d315ao`. NVIDIA's standard bootloader update scripts do not recognize this board ID and fail.

**Resolution:**
- Do not attempt to reflash or force bootloader updates
- Existing kernel and runtime remain fully functional
- `git 2.34.1` and `cmake 3.22.1` confirmed already present — APT install was not strictly needed
- Research work proceeds normally on existing system state

---

## 4. PyTorch Installation — Diagnosis & Resolution

### 4.1 Initial State

A pre-existing PyTorch install was found:
```
torch 2.12.0+cu130
```
This failed with `CUDA initialization failed — Driver too old` because it was built for CUDA 13 while the system runs CUDA 12.6. Removed.

### 4.2 Torch 2.4 Attempt

Installed wheel: `torch-2.4.0a0+3bcc3cddb5.nv24.07`

Failed with:
```
ImportError: libcudnn.so.8: cannot open shared object file
```

System has cuDNN 9 (`libcudnn9-cuda-12`), but torch 2.4 requires cuDNN 8. Incompatible. Removed.

### 4.3 Torch 2.5 — Root Cause Analysis

Installed wheel: `torch-2.5.0a0+872d972e41.nv24.08`

Failed with:
```
ImportError: libcusparseLt.so.0: cannot open shared object file
```

Initial assumption: library missing. Investigation proved otherwise:
```bash
sudo find / -name "libcusparseLt.so*" 2>/dev/null
# → /home/nvidia/.local/lib/python3.10/site-packages/nvidia/cusparselt/lib/libcusparseLt.so.0
```

**Root cause:** Library exists but dynamic linker cannot find it. `LD_LIBRARY_PATH` not set.

### 4.4 Fix Applied

```bash
export LD_LIBRARY_PATH=/home/nvidia/.local/lib/python3.10/site-packages/nvidia/cusparselt/lib:$LD_LIBRARY_PATH
```

Made permanent by appending to venv activate script:
```bash
echo 'export LD_LIBRARY_PATH=/home/nvidia/.local/lib/python3.10/site-packages/nvidia/cusparselt/lib:$LD_LIBRARY_PATH' >> ~/HiSLM/venv/bin/activate
```

---

## 5. Verification Results

### 5.1 PyTorch + CUDA

```python
import torch
print(torch.__version__)       # 2.5.0a0+872d972e41.nv24.08
print(torch.cuda.is_available())   # True
print(torch.cuda.get_device_name(0))  # Orin
```

✅ CUDA available. GPU detected as `Orin`.

### 5.2 GPU Tensor Compute

```python
x = torch.randn(1000, 1000).cuda()
y = torch.randn(1000, 1000).cuda()
z = torch.matmul(x, y)
print('GPU matmul OK:', z.shape)   # torch.Size([1000, 1000])
print('Device:', z.device)         # cuda:0
```

✅ GPU matrix multiplication successful on `cuda:0`.

---

## 6. Environment Summary

| Item | State |
|------|-------|
| Virtual env | `~/HiSLM/venv` — active |
| PyTorch | 2.5.0a0 (NVIDIA wheel, nv24.08) |
| CUDA | 12.6 — verified |
| cuDNN | 9 (libcudnn9-cuda-12) |
| cuSPARSELt | Present, LD_LIBRARY_PATH fixed |
| GPU compute | Verified (matmul on cuda:0) |

---

## 7. Progress Tracker

| Task | Status |
|------|--------|
| AGX Orin hardware validation | ✅ Done |
| JetPack / L4T / CUDA verification | ✅ Done |
| Memory & GPU monitoring | ✅ Done |
| APT issue root cause analysis | ✅ Done |
| Virtual environment setup | ✅ Done |
| PyTorch 2.5 + CUDA 12.6 working | ✅ Done |
| GPU tensor compute verified | ✅ Done |
| llama.cpp build | ⬜ Day 2 |
| Model deployment (Phi-3 / Qwen2.5-3B) | ⬜ Pending |
| Baseline benchmarking | ⬜ Pending |
| Distributed inference setup | ⬜ Pending |
| LoRA fine-tuning | ⬜ Pending |

---

## 8. Day 2 Plan

**Primary objective:** Build llama.cpp with CUDA support.

```bash
cd ~/HiSLM
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
mkdir build && cd build
cmake .. -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87
make -j$(nproc)
```

> `DCMAKE_CUDA_ARCHITECTURES=87` — correct for Orin (sm_87). Build time: ~5–10 min.

After successful build: download quantized model (Qwen2.5-3B GGUF or Phi-3 Mini) and run baseline inference benchmark.

---

*Report generated end of Day 1 | HiSLM Research Project*