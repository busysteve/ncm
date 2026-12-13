# ncm

A C++17 library for a next-concept model, built beside [`nnCUDA`](../nnCUDA). This tree is the multiscale codec, the concept generator, byte windows, presets, the two trainers, and checkpoints.

The model follows the two-stage setup in Kumbong et al., Next-Concept Prediction (arXiv:2610.14162). Stage one trains a residual vector-quantized autoencoder. Stage two freezes it and trains a transformer to predict every code of the next level from the coarser reconstruction. This is not a port of that paper's training code. The widths below are library presets.

Public headers live under `include/ncm/` and do not include CUDA, HIP, OpenCL, Metal, or SYCL headers. The `ncm` target links `nn`. That library is the CUDA tree [`nnCUDA`](../nnCUDA), the CUDA and CPU tree [`nnCUDA_CPU`](../nnCUDA_CPU), the OpenCL tree [`nnCL`](../nnCL), the ROCm tree [`nnROCm`](../nnROCm), the Intel Arc tree [`nnArc`](../nnArc), the Apple AGX tree [`nnAGX`](../nnAGX), or the multithreaded CPU tree [`nnCPU`](../nnCPU).

## Requirements

- C++17 and CMake 3.24 or newer
- One backend checkout next to this tree:
  - CUDA: `../nnCUDA`, plus the CUDA Toolkit and cuDNN that `nn` needs. The architecture defaults to `86`. Pass it as `./build.sh cuda 75`. `CMAKE_CUDA_ARCHITECTURES` is used when that argument is omitted. If the default GCC is newer than 15, `./build.sh` uses `g++-15` when that compiler is installed.
  - CUDA/CPU: `../nnCUDA_CPU`, plus the same CUDA Toolkit and cuDNN. `./build.sh cuda_cpu` takes the same architecture argument, as in `./build.sh cuda_cpu 75`. The default keeps every layer on CUDA.
  - OpenCL: `../nnCL`, plus an OpenCL ICD and a GPU. Do not set `RUSTICL_ENABLE`.
  - ROCm: `../nnROCm`, plus hipBLAS and rocBLAS. `CMAKE_HIP_ARCHITECTURES` defaults to `gfx1152`. The HIP compiler is `amdclang++`, not `hipcc`.
  - Arc: `../nnArc`, plus Intel oneAPI DPC++ (`icpx`) and oneMKL SYCL BLAS. Kernels are JIT SPIR-V. There is no architecture flag. `./build.sh arc` exits if `icpx` is missing.
  - AGX: `../nnAGX`, plus Apple Metal. `./build.sh agx` exits on a non-Apple host. The Mac needs Xcode or the Metal command-line tools.
  - CPU: `../nnCPU`, multithreaded C++17 CPU backend with no GPU toolkit or external BLAS required. Set `NN_NUM_THREADS` to control the worker thread count.

`./build.sh cuda` configures against `../nnCUDA`. The optional second argument is the CUDA architecture, as in `./build.sh cuda 75`, and the default is `86`. `./build.sh cuda_cpu` configures against `../nnCUDA_CPU` and takes that same architecture argument. `./build.sh opencl` configures against `../nnCL`. `./build.sh amd` configures against `../nnROCm`. `./build.sh arc` configures against `../nnArc`. `./build.sh agx` configures against `../nnAGX`. `./build.sh cpu` configures against `../nnCPU`. With no argument, `NN_SOURCE` is used when it is set; otherwise OpenCL is chosen when `../nnCL` is present and `nvcc` is not, or CPU when `../nnCPU` is present and `nvcc` is not. A build directory configured for a different sibling is cleared first. `add_subdirectory(... EXCLUDE_FROM_ALL)` builds `nn` only as a dependency of `ncm`, so that project's tests are not part of `all`.

```bash
./build.sh cuda
# or: ./build.sh cuda_cpu
# or: ./build.sh opencl
# or: ./build.sh amd
# or: ./build.sh arc
# or: ./build.sh agx
# or: ./build.sh cpu
```

Pass the GPU architecture when the default cubin would not run. An RTX 2060 is `75`:

```bash
./build.sh cuda 75
# or: ./build.sh cuda_cpu 75
```

The script configures `build/`, builds `ncm_tests`, `train_tiny`, `generate`, `train_data`, `chat`, and `finetune`, then runs `ncm_tests` and `train_tiny`. To build one target after configuring:

```bash
cmake --build build -j --target ncm_tests
./build/ncm_tests
cmake --build build -j --target train_tiny
./build/train_tiny
cmake --build build -j --target generate
./build/generate
cmake --build build -j --target train_data
cmake --build build -j --target chat
cmake --build build -j --target finetune
```

`train_tiny` is the acceptance example. It trains `presets::tiny` for eight codec steps and eight generator steps, checks that both losses are finite, writes `ncm-tiny/codec.bin` and `ncm-tiny/model.bin`, and generates one sequence. It does not require the loss to fall. Run it from the repository root. `generate` loads that directory. Walkthroughs: [train_tiny](examples/train_tiny.md), [generate](examples/generate.md).

`train_data` trains both stages from a JSON dialogue file or a ChatML file and writes `codec.bin` and `model.bin`. `--layers`, `--d-model`, `--heads`, and `--d-ff` replace those fields of the generator. `--resume-codec` and `--resume-model` continue those checkpoints in `--out`. `chat` continues a `User:` / `Assistant:` transcript from that directory, or a ChatML transcript with `--chatml`, and picks the reply by minimum Bayes risk over `--candidates` samples. `finetune` keeps training it on more JSON or ChatML and writes a new directory. Walkthroughs: [train_data](examples/train_data.md), [chat](examples/chat.md), [finetune](examples/finetune.md). Program and library details are in [USAGE.md](USAGE.md). Terms are in [docs/glossary.md](docs/glossary.md). The source layout is in [docs/code-structure.md](docs/code-structure.md). The codec step and one generator level are in [docs/architecture.md](docs/architecture.md).

## Layout

```
include/ncm/hierarchy.hpp   code spans, resize, nearest code
include/ncm/codec.hpp       residual VQ-VAE codec
include/ncm/model.hpp       concept generator
include/ncm/data.hpp        byte windows
include/ncm/dialogue.hpp    JSON exchanges, prose, and ChatML documents
include/ncm/presets.hpp     tiny, small, medium, base, AdamW groups
include/ncm/train.hpp       learning-rate schedule and both trainers
include/ncm/generate.hpp    bytes from token ids, reply suffix, MBR pick
src/codec.cpp               quantize, straight-through step, codec checkpoint
src/model.cpp               level forward, corruption, sample, prompted complete
src/trunk.cpp               transformer blocks, final norm, optional head
src/presets.cpp             preset configs and adamw_groups
src/data.cpp                wrapped byte windows
src/dialogue.cpp            JSON dialogue parser and ChatML documents
src/train.cpp               warmup/cosine schedule and the fit loops
src/checkpoint.cpp          little-endian NCM1 file
src/generate.cpp            bytes_from_ids, continuation, ChatML reply cut, reply room, chrF, MBR
examples/train_tiny.cpp     acceptance train and generate
examples/generate.cpp       load ncm-tiny and sample
examples/train_data.cpp     train both stages from JSON, or resume either checkpoint
examples/chat.cpp           talk to a checkpoint
examples/finetune.cpp       continue a checkpoint on more JSON
examples/harbor.json        two short exchanges
tests/test_ncm.cpp          hierarchy, presets, dialogue, steps, checkpoints, sample
```

## Two stages

A byte is the token. The codec vocab is 256 for every preset. The encoder maps a window to a latent `z` of shape `(batch, seq_len, embed_dim)`. Each level has its own codebook and a length `ell_k`, with `ell_1 < … < ell_K = seq_len`. The level quantizes a downsampled residual, and the reconstruction operator repeats the chosen code back to length `seq_len`. Those repeats accumulate into `z_hat`. The residual is `z - z_hat`. Nested dropout keeps a sampled prefix of the levels. The codec loss is token cross-entropy at that cutoff, plus the commitment term, plus the codebook term.

Stage two freezes the codec. The generator predicts every code of level `k` in one forward, conditioned on the resized reconstruction of the earlier levels. Levels do not attend to each other, so one forward and an immediate backward per level is the same update as one block-diagonal pass. Inside a level the attention is bidirectional. RoPE positions start again at each level. Conditioning codes are corrupted during training. The labels stay clean. Generation walks the levels from coarse to fine, samples every code in the level, then the codec decoder reads tokens from `z_hat`.

Nearest-code search, the length resize, the residual add, and the generator query add run on the host. Independent indexes of a large loop share a thread pool. Embeddings, transformer blocks, the loss, and AdamW run in `nn`. Host search is `O(batch * positions * codebook_size * embed_dim)` per level. Levels, microbatches, cutoff draws, and corruption draws stay on the calling thread, on the one shared context. `presets::base` is a shape, not the example `./build.sh` runs.

## Presets

`ncm::presets::tiny`, `small`, `medium`, and `base` return a codec config and a generator config. `vocab_size` defaults to 256 and must be at least 2. Commitment cost is 0.25. Level-weight alpha is 0, so each code position has an equal share of the generator loss. The decoder and the generator use RoPE and RMSNorm. The encoder uses learned absolute positions and LayerNorm. Bias is off. The activation is SwiGLU. Attention is bidirectional.

| Preset | Seq | Embed | Codebook | Levels | Enc / dec | Codec heads | Codec `d_ff` | Nested dropout |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| tiny | 32 | 64 | 64 | 4, 8, 16, 32 | 1 / 1 | 4 | 128 | 0.5 |
| small | 128 | 256 | 512 | 8, 16, 32, 48, 64, 96, 128 | 2 / 2 | 8 | 512 | 0.3 |
| medium | 512 | 512 | 2048 | 8, 16, 32, 64, 128, 192, 256, 384, 512 | 3 / 2 | 8 | 1024 | 0.3 |
| base | 1024 | 384 | 4096 | 8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024 | 4 / 2 | 6 | 1024 | 0.3 |

| Preset | Layers | `d_model` | Heads | `d_ff` | Dropout | Corruption | RoPE theta | Codec parameters | Model parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny | 2 | 64 | 4 | 128 | 0 | 0.1 | 1e4 | 135744 | 100928 |
| small | 6 | 256 | 8 | 512 | 0.1 | 0.1 | 1e4 | 3739392 | 4887552 |
| medium | 8 | 512 | 8 | 1024 | 0.1 | 0.1 | 1e4 | 23340544 | 30684160 |
| base | 12 | 768 | 12 | 2048 | 0.1 | 0.05 | 1e5 | 28910208 | 120646656 |

`train_tiny` prints these counts from `parameter_count`. Tiny, small, and medium generators have `d_model == embed_dim`, so they have no projection. Base projects 384 to 768. Float32 storage is four bytes per parameter: 0.54 MB and 0.40 MB for tiny, 14.96 MB and 19.55 MB for small, 93.36 MB and 122.74 MB for medium, and 115.64 MB and 482.59 MB for base, codec then generator. Gradients are a second buffer of the same size. AdamW keeps a first and second moment on top of that, and those moments are not in the checkpoint.

Released under [CC0](LICENSE).
