# Code structure

`ncm` is the hierarchy, the codec, the concept generator, and the two training loops. `nn` is the tensors, the embeddings, the transformer blocks, the loss, and AdamW. Public headers under `include/ncm/` do not include CUDA, HIP, OpenCL, Metal, or SYCL headers. The static library `ncm` links the CMake target `nn`.

`./build.sh` selects the sibling that supplies `nn`. The marker is a file in that sibling:

| Command | Sibling | Marker |
|---|---|---|
| `./build.sh cuda [N]` | `../nnCUDA` | none of the files below. `N` is the CUDA architecture, default `86` |
| `./build.sh cuda_cpu [N]` | `../nnCUDA_CPU` | `include/nn/place.hpp`. `N` is the CUDA architecture, default `86` |
| `./build.sh opencl` | `../nnCL` | `src/kernels.cl` |
| `./build.sh amd` | `../nnROCm` | `src/elementwise.hip` |
| `./build.sh arc` | `../nnArc` | `src/elementwise.cpp` |
| `./build.sh agx` | `../nnAGX` | `src/kernels.metal` |
| `./build.sh cpu` | `../nnCPU` | `src/thread_pool.cpp` and not `include/nn/place.hpp` |

`add_subdirectory` builds that sibling as `nn_build` with `EXCLUDE_FROM_ALL`, so its tests stay out of this project's `all`. The code structure of `nn` is in that sibling's `docs/code-structure.md`.

## Modules

```mermaid
graph TD
    Examples["examples/*.cpp"] --> Lib["libncm.a"]
    Lib --> Codec
    Lib --> Model
    Lib --> Train
    Lib --> NN["libnn.a"]

    subgraph Modules["include/ncm and src"]
        Hier["hierarchy.hpp / hierarchy.cpp<br/>spans, resize, nearest"]
        Codec["codec.hpp / codec.cpp<br/>Codec"]
        Model["model.hpp / model.cpp<br/>ConceptModel"]
        Data["data.hpp / data.cpp<br/>Corpus"]
        Dialogue["dialogue.hpp / dialogue.cpp<br/>JSON exchanges"]
        Presets["presets.hpp / presets.cpp<br/>tiny, small, medium, base"]
        Train["train.hpp / train.cpp<br/>CodecTrainer, ConceptTrainer"]
        Gen["generate.hpp / generate.cpp<br/>bytes, reply suffix, MBR"]
        Trunk["src/trunk.cpp<br/>blocks, norm, head"]
        Ckpt["src/checkpoint.cpp<br/>NCM1"]
    end

    Codec --> Hier
    Codec --> Trunk
    Codec --> Ckpt
    Model --> Codec
    Model --> Hier
    Model --> Trunk
    Train --> Data
    Train --> Codec
    Train --> Model
    Codec --> NN
    Model --> NN
    Train --> NN
```

| Header | Source | Owns |
|---|---|---|
| `include/ncm/hierarchy.hpp` | inline and `src/hierarchy.cpp` | `code_at`, `token_span`, `level_weights`, resize, nearest code |
| `include/ncm/codec.hpp` | `src/codec.cpp` | Residual codebook stack and the codec step |
| `include/ncm/model.hpp` | `src/model.cpp` | One generator forward per level, `sample`, and `complete` |
| `include/ncm/data.hpp` | `src/data.cpp` | Wrapped byte windows |
| `include/ncm/dialogue.hpp` | `src/dialogue.cpp` | JSON exchanges, prose, ChatML documents, and the rendered bytes |
| `include/ncm/presets.hpp` | `src/presets.cpp` | Preset configs, `named`, `parameter_count`, `adamw_groups` |
| `include/ncm/train.hpp` | `src/train.cpp` | `learning_rate_at` and both `fit` loops |
| `include/ncm/generate.hpp` | `src/generate.cpp` | `bytes_from_ids`, `continuation`, `chatml_continuation`, `reply_room`, `chrf`, `mbr_select`, `mbr_complete` |

`src/trunk.hpp` is private. A trunk is `nn::TransformerBlock`s, a final norm, and an optional `nn::Linear` head. The block spec sets `causal` false and bias false. `use_rope` selects RMSNorm. Otherwise the norm is LayerNorm. One `backward` consumes the one cached `forward`.

`Codec` and `ConceptModel` keep their state in a `unique_ptr` to an implementation class. The header declares the destructor and the moves. The source defaults them.

## What runs where

`nn` owns every parameter tensor except the bookkeeping around the generator query, which is still an `nn::Tensor`. Device code gathers embeddings, runs the blocks, computes `sequence_cross_entropy`, and applies AdamW. Embedding backward scatters into the selected rows.

The host owns the parts `nn` does not expose as layers: choosing the nearest code, repeating a code out to `seq_len`, averaging a span down to `ell_k`, adding the residual, adding the per-level query, and argmax. Independent indexes of those loops share one process-wide pool in `src/parallel.cpp` when the loop has at least two indexes and on the order of 32768 arithmetic operations. A shorter loop stays on the caller. A loop entered from a worker stays on that worker, so the pool never waits on itself. Each upsample adjoint sums one code's token span from low index to high and writes only that row. Codec training builds `z_hat` from `Embedding::forward_indices(...).to_host()` so the decoder sees the gathered activation and the backward still has a tape. `encode` and the generator read float32 codebook rows on the host. The codec is frozen there. `nn` calls, level order, microbatches, `sample_cutoff`, and `corrupt_codes` stay on the calling thread.
