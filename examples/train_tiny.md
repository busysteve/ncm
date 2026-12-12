# How to run train_tiny

`train_tiny` is the acceptance example in [`train_tiny.cpp`](train_tiny.cpp). It prints parameter counts for `tiny`, `small`, `medium`, and `base`, trains `presets::tiny` for eight codec steps and eight generator steps, writes `ncm-tiny/codec.bin` and `ncm-tiny/model.bin`, and generates one sequence of 32 bytes. The losses only have to be finite. It takes no arguments. It is a separate program from `ncm_tests`.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh cuda 75
# or: ./build.sh opencl, ./build.sh amd, ./build.sh arc, ./build.sh agx, ./build.sh cpu
./build/train_tiny
```

`./build.sh` already runs this program. Run it from the repository root so `ncm-tiny/` is created there. That directory is listed in `.gitignore`.

For the CUDA backend, the architecture defaults to `86`. Pass the GPU you have as the second argument, as in `./build.sh cuda 75`. `CMAKE_CUDA_ARCHITECTURES` is used when that argument is omitted. For ROCm, `CMAKE_HIP_ARCHITECTURES` defaults to `gfx1152`. Set it before `./build.sh amd`. For Arc, `./build.sh arc` uses `icpx` and JIT SPIR-V. There is no architecture flag. For Apple AGX, `./build.sh agx` uses Metal and exits on a non-Apple host. For CPU, `./build.sh cpu` builds against `../nnCPU` with no GPU required.

## What it trains on

The corpus is this paragraph, compiled into the binary:

```
A next concept model reads bytes, then predicts codes from coarse to fine. The same bytes come back, so the next code is a little easier.
```

Ids are the raw bytes. The codec vocab is 256.

## Training

The run uses `presets::tiny`. The schedule is fixed, and the learning rate stays at the peak because `min_lr` equals `learning_rate`:

| Setting | Value |
|---|---|
| Codec steps | 8 |
| Generator steps | 8 |
| Sequence length | 32 |
| Batch size | 4 |
| Learning rate | 3e-3 |
| Warmup | 0 |
| Weight decay | 0.1 |
| Gradient clip | 1 |
| Gradient accumulation | 1 |
| Checkpoints | `ncm-tiny/codec.bin`, `ncm-tiny/model.bin` |

AdamW uses beta1 `0.9`, beta2 `0.95`, and epsilon `1e-8`. The codec is set to `eval` before the generator trains. The sample uses temperature `0.8` and `top_k` 16.

`medium` and `base` are constructed only long enough to count their parameters. The host nearest-code search for `base` is much larger than this example.
