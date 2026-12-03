# How to run generate

`generate` loads a codec and a concept model and writes one sampled string. The default directory is `ncm-tiny`, which [`train_tiny`](train_tiny.md) writes. One argument selects another directory. The files are `codec.bin` and `model.bin`.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh opencl
# or: ./build.sh cuda 75
cmake --build build -j --target generate
```

On CUDA the second argument is the GPU architecture. `75` is an RTX 2060. The default is `86`, or `CMAKE_CUDA_ARCHITECTURES` when that argument is omitted.

```bash
./build/generate
./build/generate ncm-tiny
```

Run it from the directory that contains `ncm-tiny`, or pass a path. The sample uses batch size 1, temperature `0.8`, and `top_k` 16. The first printed line is `generated_bytes`, then the bytes. A short run has not learned the paragraph, so the bytes are not expected to be readable text.

The loader checks the `NCM1` kind. A model file passed as the codec throws `checkpoint`.
