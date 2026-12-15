# Milestone 0: portable whisper-server with Vulkan

Question: can one whisper.cpp build with the Vulkan backend replace the ROCm (HIP) container on AMD and run on any
recent Linux? Measured on one machine: Ryzen 7 7800X3D (with an integrated Radeon), Radeon RX 7900 GRE 16 GB,
Ubuntu 22.04, kernel 6.8, Mesa RADV 23.2.1 and AMD's packaged Vulkan driver (vulkan-amdgpu-pro 24.10) both installed.

## Build

`build_linux.sh` builds whisper.cpp v1.9.5 plus a46fadb (the DTW fix) in a throwaway `ubuntu:22.04` container with
the LunarG Vulkan SDK 1.4.363.1 tarball (sha256 checked), with `-DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON
-DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF -DGGML_VULKAN=ON` and RUNPATH `$ORIGIN`. A rerun takes about 40 s and
gives identical files. The result is 20 files, 68 MB.

What the binaries need from the system:

- glibc 2.34 or newer (no file needs more);
- a GCC 12 C++ runtime: `GLIBCXX_3.4.30` and `CXXABI_1.3.13` (whisper-server, libggml-vulkan). A system with a new
  enough glibc but an older libstdc++ would not start it, so the app must ship libstdc++ or build against an older one;
  superseded: the app does not ship libstdc++, which the Vulkan driver takes from the system ([PLAN.md](../../../PLAN.md), section 7);
- `libgomp.so.1` (the ggml-cpu modules), not bundled;
- `libvulkan.so.1`, any loader version: ggml-vulkan loads every Vulkan function through the dispatcher, and the
  host's loader 1.3.204 works.

[`.github/workflows/whisper-vulkan.yml`](../../../.github/workflows/whisper-vulkan.yml) is a GitHub Actions recipe for the same build on Windows (MSVC) and Linux, at whisper.cpp master
140136e (it carries the fix for older AMD GPUs on Windows); [`WINDOWS_TEST.md`](../../../tests/windows/WINDOWS_TEST.md) is the test guide for a Windows
machine. Neither has run yet.
Superseded: both have run since ([PLAN.md](../../../PLAN.md), section 9, Milestone 0's status).

## What the device setup showed

- **With no variable set, the server crashes on the first request.** AMD's implicit switchable-graphics layer hides
  RADV, so ggml sees only AMD's driver, which aborts inside `amdvlk64.so` while compiling ggml's cooperative-matrix
  (KHR_coopmat) matrix shader. A gdb backtrace taken during the build shows that; the timed run's own logs show only
  the abort and curl's empty reply. `GGML_VK_DISABLE_COOPMAT=1` avoids it; so does choosing RADV
  (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json`). NeMo-Speech.cpp, which also uses ggml-vulkan,
  aborts the same way on that driver. The app's engine launcher must therefore choose the driver and the device
  itself, and fall back to the coopmat switch.
- **Device order is not stable.** ggml does not prefer the discrete GPU. Mesa's device-select layer puts the boot VGA
  device first; without it RADV lists the iGPU first. `GGML_VK_VISIBLE_DEVICES` and `-dev` count positions in that
  list. `MESA_VK_DEVICE_SELECT=1002:744c MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1` picks by PCI id, but only where
  Mesa's layer is installed.
- **Failure is silent.** A bad device index or no usable Vulkan device still answers HTTP 200, on the CPU. The
  server's log line `whisper_model_load: VulkanN total size` is the only sign; `bench_whisper.sh` stops when it is
  missing.
- RADV 23.2 exposes no matrix cores on this GPU; AMD's driver does, but they must be switched off (above). Neither
  Vulkan row is therefore like for like with the HIP row, nor with the Mesa 25.2 container figure of
  `../2026-12-08_backend_probe`.
- The VAD model always runs on the CPU.
- On the iGPU the model lives in shared memory (GTT): about 3.7 GB for large-v3.

## Measurements

`../2026-12-08_m0_measure/m0_measure.sh` runs `bench_whisper.sh` on the 12-minute French sample (736 s), one
configuration at a time on an idle machine: HIP (the ROCm image), RADV and AMD's driver on the dGPU, RADV on the
iGPU, and the CPU, each with large-v3, large-v3-turbo and large-v3-turbo q8_0. The second request is the headline;
the first includes compiling the GPU pipelines. Results: PLAN.md section 3.6.

## Files

- `build_linux.sh`: the portable build
- `bench_whisper.sh`: times one configuration (binary, or the ROCm image with `HIP_IMAGE`), records the device, VRAM
  and GTT, and the words with a DTW time
- `WINDOWS_TEST.md`, now `../../../tests/windows/WINDOWS_TEST.md`: the Windows test guide; the build recipe is `../../../.github/workflows/whisper-vulkan.yml`
