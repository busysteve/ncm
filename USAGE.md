# Usage

Programmer's guide to namespace `ncm`. Terms are defined in [docs/glossary.md](docs/glossary.md). Headers under `include/ncm/` are C++17 and do not include CUDA, HIP, OpenCL, Metal, or SYCL headers. Link the CMake target `ncm`. It links `nn` publicly, so a program that links `libncm.a` by hand also needs `nn` and the backend libraries that tree was built against.

`validate` throws `std::invalid_argument` whose message is the field name: `vocab_size`, `seq_len`, `embed_dim`, `codebook_size`, `levels`, `num_heads`, `d_ff`, `dropout`, `commitment_cost`, `nested_dropout`, `rope_theta`, `rms_eps`, `corruption`, `alpha`, `weight_decay`, `batch`, `context`, `codec`, `top_k`, `temperature`, `text`, `layers`, `num_layers`, `byte`, `latent`, `grad_scale`, `level`, `code`, `learning_rate`, `min_lr`, `batch_size`, `max_steps`, `start_step`, `grad_accum_steps`, `warmup_steps`, `log_every`, `ckpt_every`, or `grad_clip_norm`. A bad checkpoint, a non-finite loss, a non-finite gradient, or a non-finite latent throws `std::runtime_error` with message `checkpoint`, `non-finite loss`, `non-finite grad`, or `non-finite latent`. `nn` errors propagate as `nn::Error`.

Destroy an `AdamW` before the module it updates. Destroy modules before the `nn::Context`. `Codec` and `ConceptModel` are move-only. Declare the destructor and the moves in the usual way: the header declares them and the source defaults them.

## Byte windows

Header: `ncm/data.hpp`

```cpp
ncm::Corpus corpus("raw bytes, wrapped when the window passes the end");
nn::IndexTensor batch = corpus.batch(ctx, /*batch_size=*/4, /*seq_len=*/32, rng);
```

An empty string throws `text`. Each id is the raw byte, `0..255`, so a codec trained on a `Corpus` uses `vocab_size` 256. The window start is uniform over the string, and the read wraps. `batch_size < 1` throws `batch`. `seq_len < 1` throws `seq_len`.

`ncm::bytes_from_ids` turns ids back into a string. An id outside `0..255` throws `byte`.

## Codec

Header: `ncm/codec.hpp`

```cpp
ncm::CodecConfig config = ncm::presets::tiny().codec;
ncm::Codec codec(ctx, config, /*seed=*/1);
codec.train();
codec.zero_grad();
ncm::CodecStep result = codec.step(batch, rng, /*grad_scale=*/1.f, /*backward=*/true);
```

`validate` requires `vocab_size >= 2`, `codebook_size >= 2`, a positive `embed_dim`, and a strictly increasing `levels` whose last entry is `seq_len`. `enc_layers` and `dec_layers` may be 0. A negative count throws `layers`. With RoPE on, the head dimension `embed_dim / num_heads` must be even, or `validate` throws `num_heads`. `nested_dropout` is a probability in `[0, 1]`. Zero always uses every level. One always drops at least the finest level when two or more levels exist. Otherwise a uniform draw in `1 .. K-1` is the cutoff with that probability, and `K` is the cutoff the rest of the time.

`step` returns the unscaled losses. `loss` is `recon + vq`. `recon` is the mean token cross-entropy. `vq` is `(commitment_cost + 1) * mean((z - z_hat)^2)`. `cutoff` is the number of levels used on that call. The caller calls `zero_grad` once per optimizer step. `step` accumulates. `grad_scale` is `1 / grad_accum_steps` when the trainer splits one optimizer step into several windows. The returned losses ignore that scale. The parameter gradient is scaled by it.

`encode` returns one vector of code ids per level, row-major `(batch, ell_k)`, using every level and no dropout tape. `decode` argmaxes token ids from a host `z_hat` of length `batch * seq_len * embed_dim`. `add_level` gathers that level's codes on the host and adds their repeat to `z_hat`.

The encoder is a token embedding, a learned position embedding, LayerNorm transformer blocks (`use_rope` false, `causal` false), and a final LayerNorm. Each codebook is an `nn::Embedding` re-initialized `N(0, 1)`. The decoder is RoPE blocks when `rope` is true, a final RMSNorm, and a bias-free linear map to the text vocab. Nearest code breaks ties toward the smaller index.

On the backward, the decoder gradient is copied onto the encoder latent. The encoder also receives `commitment_cost * (2 / N) * (z - z_hat)`, and each selected code receives `(2 / N) * (z_hat - z)`, with `N = batch * seq_len * embed_dim`. Both are multiplied by `grad_scale`. The code gradient is summed onto the code vectors with the upsample adjoint, then scattered through `nn::Embedding::backward`.

## Concept model

Header: `ncm/model.hpp`

```cpp
ncm::ModelConfig model_config = ncm::presets::tiny().model;
ncm::require_pair(codec.config(), model_config);
ncm::ConceptModel model(ctx, model_config, /*seed=*/1);
codec.eval();
model.train();
model.zero_grad();
ncm::ModelStep model_step = model.step(batch, codec, rng, /*grad_scale=*/1.f, /*backward=*/true);
```

`require_pair` throws `codec` unless `seq_len`, `embed_dim`, `codebook_size`, and `levels` match. `step` reads the codec and does not update it. Leave the codec in `eval` so its dropout stays off.

Level `k` is predicted from the cumulative reconstruction of levels `0 .. k-1`. That vector is downsampled to length `ell_k`. When `embed_dim != d_model`, a bias-free linear map projects it. A learned query row for that level is added at every position, so level 0 is not a zero input. The trunk is bidirectional RoPE blocks, a final RMSNorm, and a bias-free linear map to `codebook_size`. The cross-entropy uses the clean codes. After the forward, each conditioning code is replaced with a different code from the same book with probability `corruption`, and that corrupted code is what `add_level` writes into `z_hat` for the next level.

The level weight is `w_k = ell_k^(-alpha) / sum_j ell_j^(1 - alpha)`. Alpha 0 gives every code an equal share. Alpha 1 gives every level an equal share. `sequence_cross_entropy` returns a mean, so the backward scales that gradient by `grad_scale * w_k * ell_k`. The reported loss is `sum_k (w_k * ell_k) * mean_nll_k`.

`sample` puts the model and the codec in `eval`. `temperature` 0 is argmax. A positive temperature draws from the softmax. `top_k` keeps the `k` largest scores, and a tie at the cutoff stays in the set. The result is row-major token ids, `batch_size * seq_len`.

## Trainers

Header: `ncm/train.hpp`

```cpp
nn::AdamW opt(ncm::adamw_groups(codec.parameters(), /*weight_decay=*/0.1f),
              /*lr=*/3e-4f, /*beta1=*/0.9f, /*beta2=*/0.95f, /*eps=*/1e-8f);
ncm::TrainConfig config;
config.learning_rate = 3e-4f;
config.min_lr = 3e-5f;
config.batch_size = 4;
config.max_steps = 100;
config.warmup_steps = 10;
config.grad_clip_norm = 1.f;
config.checkpoint_path = "codec.bin";
ncm::CodecTrainer trainer(ctx, codec, opt, corpus, config);
int last = trainer.fit(rng);
```

`learning_rate_at` is the schedule `fit` uses. `step` is 1-based. Warmup is linear, and the value at `warmup_steps` is exactly `learning_rate`. After that the cosine falls to `min_lr`, and the value at `max_steps` is exactly `min_lr`. `min_lr == learning_rate` holds the rate constant.

`fit` calls `zero_grad` once, then runs `grad_accum_steps` windows with scale `1 / grad_accum_steps`, clips, and calls `opt.step`. `grad_clip_norm` 0 skips the clip. With `abort_on_non_finite` still set, that path measures the norm against the float maximum and throws `non-finite grad` when the norm is not finite. A non-finite loss throws `non-finite loss`. `CodecTrainer` logs

```
step %d loss %.6f recon %.6f lr %.8g grad_norm %.6f
```

`loss` is the mean of the unscaled codec losses. `recon` is the mean of the reconstruction terms. `ConceptTrainer` logs

```
step %d loss %.6f lr %.8g grad_norm %.6f
```

and calls `codec.eval()` once. It does not step the codec. A periodic checkpoint, a stop, or the last step writes `checkpoint_path` when that path is set. `ckpt_every` 0 writes only at the end and on stop. A set `stop_flag` returns the step it observed after saving. The log line is `stop step %d`.

`adamw_groups` builds contiguous decay groups in `parameters()` order. A rank-2 tensor decays unless its name contains `norm` or `ln`, or ends in `.bias`. A negative or non-finite weight decay throws `weight_decay`.

## Checkpoint

`Codec::save` and `ConceptModel::save` write a little-endian file. The magic is the four bytes `NCM1`. The next `uint32` is version 1. The next `uint32` is kind 1 for a codec and kind 2 for a model. Then the config fields, then the named float32 parameters. Moments are not stored. `load` throws `checkpoint` on a bad magic, a bad version, a kind mismatch, a missing name, an extra name, a length mismatch, or trailing bytes. The parent directory must already exist.

Codec fields, in order:

| Type | Field |
|---|---|
| int32 | `vocab_size`, `seq_len`, `embed_dim`, `codebook_size` |
| int32 | `enc_layers`, `dec_layers`, `num_heads`, `d_ff` |
| float32 | `dropout`, `commitment_cost`, `nested_dropout` |
| int32 | `rope`, 1 or 0 |
| float32 | `rope_theta`, `rms_eps` |
| int32, then int32[] | level count, then each `ell_k` |
| uint32 | parameter count |
| record | `uint32` name length, name bytes, `int64` numel, float32 values |

Model fields, in order:

| Type | Field |
|---|---|
| int32 | `codebook_size`, `seq_len`, `embed_dim`, `d_model` |
| int32 | `num_layers`, `num_heads`, `d_ff` |
| float32 | `dropout`, `rope_theta`, `rms_eps`, `corruption`, `alpha` |
| int32, then int32[] | level count, then each `ell_k` |
| uint32 | parameter count |
| record | same parameter record as the codec |

Parameter names follow the `nn` layers, with a prefix. Codec prefixes are `tok_emb.`, `pos_emb.`, `enc.`, `codebook.<level>.`, and `dec.`. Model prefixes are `query.weight`, `project.` when the widths differ, and `block.`.
