# Usage

Programmer's guide to namespace `ncm`. Terms are defined in [docs/glossary.md](docs/glossary.md). Headers under `include/ncm/` are C++17 and do not include CUDA, HIP, OpenCL, Metal, or SYCL headers. Link the CMake target `ncm`. It links `nn` publicly, so a program that links `libncm.a` by hand also needs `nn` and the backend libraries that tree was built against.

`validate` throws `std::invalid_argument` whose message is the field name: `vocab_size`, `seq_len`, `embed_dim`, `codebook_size`, `levels`, `num_heads`, `d_ff`, `dropout`, `commitment_cost`, `nested_dropout`, `rope_theta`, `rms_eps`, `corruption`, `alpha`, `weight_decay`, `batch`, `context`, `codec`, `top_k`, `temperature`, `text`, `layers`, `num_layers`, `byte`, `latent`, `grad_scale`, `level`, `code`, `learning_rate`, `min_lr`, `batch_size`, `max_steps`, `start_step`, `grad_accum_steps`, `warmup_steps`, `log_every`, `ckpt_every`, or `grad_clip_norm`. Dialogue parsing throws `json`. `presets::named` throws `preset`. A bad checkpoint, a non-finite loss, a non-finite gradient, or a non-finite latent throws `std::runtime_error` with message `checkpoint`, `non-finite loss`, `non-finite grad`, or `non-finite latent`. `nn` errors propagate as `nn::Error`.

Destroy an `AdamW` before the module it updates. Destroy modules before the `nn::Context`. `Codec` and `ConceptModel` are move-only. Declare the destructor and the moves in the usual way: the header declares them and the source defaults them.

## Byte windows

Header: `ncm/data.hpp`

```cpp
ncm::Corpus corpus("raw bytes, wrapped when the window passes the end");
nn::IndexTensor batch = corpus.batch(ctx, /*batch_size=*/4, /*seq_len=*/32, rng);
```

An empty string throws `text`. Each id is the raw byte, `0..255`, so a codec trained on a `Corpus` uses `vocab_size` 256. The window start is uniform over the string, and the read wraps. `batch_size < 1` throws `batch`. `seq_len < 1` throws `seq_len`.

`ncm::bytes_from_ids` turns ids back into a string. An id outside `0..255` throws `byte`. `ncm::continuation` takes the bytes after a prompt length. A NUL ends that suffix. Unless `plain` is set, a newline followed by `User:` ends it too. `ncm::chatml_continuation` ends the suffix at `<|im_end|>` or `<|im_start|>` and leaves that marker off. Trailing CR and LF are removed. A prompt length past the window throws `seq_len`. `ncm::reply_room` is the suffix `chat` and `finetune` leave free. It is a quarter of `seq_len`, at least 1, and at least 8 when `seq_len` is at least 16. The prompt budget is `seq_len - reply_room`. On `tiny` that is 24 bytes of prompt and 8 of reply. On `small` it is 96 and 32. On `medium` it is 384 and 128. On `base` it is 768 and 256. `seq_len` below 2 throws `seq_len`.

## Dialogue JSON

Header: `ncm/dialogue.hpp`

```cpp
ncm::Dialogue dialogue = ncm::load_dialogue("exchanges.json");
std::string text = ncm::dialogue_text(dialogue);
ncm::Corpus corpus(text);
```

`parse_dialogue` reads one JSON value, or several values separated by whitespace. An exchange object has non-empty `user` and `assistant` strings. A `messages` array uses `role` and `content`. A `conversations` array uses `from` and `value`, and `human` / `gpt` mean user / assistant. A `system` role is left out. `exchanges` and `data` wrap more of the same values. A prose object is `{"text": "..."}`.

Each exchange is rendered as `User: ` + user + newline + `Assistant: ` + assistant + newline. Prose is copied through. `bytes` is that rendering in encounter order. An empty render throws `text`. A broken file, an empty file, or an unfinished turn throws `json`. `presets::named` accepts `tiny`, `small`, `medium`, and `base`, and throws `preset` for any other name.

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

The encoder is a token embedding, a learned position embedding, LayerNorm transformer blocks (`use_rope` false, `causal` false), and a final LayerNorm. Each codebook is an `nn::Embedding` initialized `N(0, 1 / sqrt(embed_dim))`. The decoder adds a learned position embedding (`dec_pos`), runs RoPE blocks when `rope` is true, a final RMSNorm, and a bias-free linear map to the text vocab. Nearest code breaks ties toward the smaller index.

On the backward, the decoder gradient is copied onto the encoder latent (straight-through estimator). Per-level residual squared errors over levels `0 .. cutoff - 1` drive the commitment term `commitment_cost * (2 / (N * cutoff)) * sum_k (z - z_hat_k)` on the encoder and `(2 / (N * cutoff)) * (z_hat_k - z)` on each level's selected codes (without the decoder gradient), with `N = batch * seq_len * embed_dim`. Both are multiplied by `grad_scale`. The code gradient is summed onto the code vectors with the upsample adjoint, then scattered through `nn::Embedding::backward`.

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

Level `k` is predicted from the cumulative reconstruction of levels `0 .. k-1`. That vector is downsampled to length `ell_k`. When `embed_dim != d_model`, a bias-free linear map projects it. A learned query row for that level and a learned per-position embedding (`pos_emb`, indexed by each code span's midpoint) are added at every position, so level 0 breaks positional symmetry. The trunk is bidirectional RoPE blocks and a final RMSNorm, followed by a per-level bias-free linear head (`head.<level>`) to `codebook_size`. The cross-entropy uses the clean codes. After the forward, each conditioning code is replaced with a different code from the same book with probability `corruption`, and that corrupted code is what `add_level` writes into `z_hat` for the next level.

The level weight is `w_k = ell_k^(-alpha) / sum_j ell_j^(1 - alpha)`. Alpha 0 gives every code an equal share. Alpha 1 gives every level an equal share. `sequence_cross_entropy` returns a mean, so the backward scales that gradient by `grad_scale * w_k * ell_k`. The reported loss is `sum_k (w_k * ell_k) * mean_nll_k`.

`sample` puts the model and the codec in `eval`. `temperature` 0 is argmax. A positive temperature draws from the softmax. `top_k` keeps the `k` largest scores, and a tie at the cutoff stays in the set. The result is row-major token ids, `batch_size * seq_len`.

`complete` is the prompted form of that loop. `batch_size` must be 1 (`complete_batch` accepts any positive `batch_size`). An empty prompt throws `text`. A prompt whose length is `seq_len` or more throws `seq_len`. A byte at or above the codec `vocab_size` throws `byte`. The prompt is written at the start of one window. The remaining positions are spaces when the vocabulary includes byte 32, and 0 otherwise. `encode_latent` reads that window. A code whose `token_span` ends at or before the prompt length re-quantizes `(z_prompt - z_hat)` against that level's codebook so locked finer codes stay consistent with sampled coarser spans. A code that crosses the boundary is sampled. `decode` then returns `seq_len` token ids. The caller takes the suffix with `continuation`.

`mbr_complete` runs that draw `candidates` times and returns one window. The reply of each window is `chatml_continuation` when `chatml` is set, and `continuation` otherwise. `chrf` scores a reply against each other reply. The window with the highest mean score is kept. A tie keeps the earlier draw. `chrf` is character n-gram F-score, orders 1 through 6, beta 2. The candidate is the hypothesis and the other reply is the reference. This is the minimum Bayes risk pick in Kumbong et al., Appendix F.4. `candidates` below 1 throws `candidates`. `plain` and `chatml` together throw `chatml`. Temperature 0, and `candidates` 1, call `complete` once. `mbr_select` is the same pick on a list of strings. An empty list throws `candidates`. One string returns 0.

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

`fit` calls `zero_grad` once, then runs `grad_accum_steps` windows with scale `1 / grad_accum_steps`, clips, and calls `opt.step`. `grad_clip_norm` 0 skips the clip. With `abort_on_non_finite` still set, that path measures the norm against the float maximum and throws `non-finite grad` when the norm is not finite. A non-finite loss throws `non-finite loss`. Every line `fit` prints starts with the local time `YYYY-MM-DD hh:mm:ss.sss` and one space. `CodecTrainer` logs

```
YYYY-MM-DD hh:mm:ss.sss step %d loss %.6f recon %.6f lr %.8g grad_norm %.6f
```

`loss` is the mean of the unscaled codec losses. `recon` is the mean of the reconstruction terms. `ConceptTrainer` logs

```
YYYY-MM-DD hh:mm:ss.sss step %d loss %.6f lr %.8g grad_norm %.6f
```

and calls `codec.eval()` once. It does not step the codec. A periodic checkpoint, a stop, or the last step writes `checkpoint_path` when that path is set. `ckpt_every` 0 writes only at the end and on stop. A set `stop_flag` returns the step it observed after saving. The log line is `YYYY-MM-DD hh:mm:ss.sss stop step %d`.

`adamw_groups` builds contiguous decay groups in `parameters()` order. A rank-2 tensor decays unless its name contains `norm`, `ln`, `codebook`, `tok_emb`, `pos_emb`, `dec_pos`, or `query`, or ends in `.bias`. A negative or non-finite weight decay throws `weight_decay`.

## Checkpoint

`Codec::save` and `ConceptModel::save` write a little-endian file atomically via a temporary file rename. The magic is the four bytes `NCM1`. The next `uint32` is version 1. The next `uint32` is kind 1 for a codec and kind 2 for a model. Then the config fields, then the named float32 parameters. Moments are not stored. `load` throws `checkpoint` on a bad magic, a bad version, a kind mismatch, a missing name, an extra name, a length mismatch, non-finite weights, or trailing bytes. The parent directory must already exist.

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

Parameter names follow the `nn` layers, with a prefix. Codec prefixes are `tok_emb.`, `pos_emb.`, `enc.`, `codebook.<level>.`, `dec_pos.`, and `dec.`. Model prefixes are `query.weight`, `pos_emb.weight`, `project.` when the widths differ, `block.`, and `head.<level>.`.

## Train from dialogue JSON

`examples/train_data.cpp` reads a dialogue JSON file, trains the codec, then trains the concept model, and writes `codec.bin` and `model.bin`. It is a separate program from `ncm_tests` and `train_tiny`. The walkthrough is [examples/train_data.md](examples/train_data.md).

```bash
cmake --build build -j --target train_data
./build/train_data --json examples/harbor.json --out chat-run \
  --preset small --codec-steps 50 --steps 50
```

`--out` is required, and so is one of `--json` or `--chatml`. The JSON file is the JSON described above. `--chatml FILE` reads ChatML documents separated by a blank line. A document is `<|im_start|>`, a role, a newline, the text, and `<|im_end|>`. The roles are `user`, `assistant`, and `system`. Those documents, joined by a blank line, are the `Corpus`. `turns` counts assistant roles. Passing both files fails with `chatml`. The rendered bytes are one `Corpus`, so a window may start in the middle of a line and a short file wraps. `--preset` is `tiny`, `small`, `medium`, or `base`. The default is `tiny`. `--layers`, `--d-model`, `--heads`, and `--d-ff` replace those fields of the generator. An omitted flag keeps the preset value. The codec shape stays with the preset. Dropout, RoPE, and corruption stay with the preset. `d_model` has to be divisible by the head count, and the head width has to be even, or the run fails with `num_heads`. When a size flag is set, the log prints `spec layers=<n> d_model=<n> heads=<n> d_ff=<n>` after `seq_len`. Resume repeats the same `--preset` and the same size flags. The codec runs first. The generator then runs with the codec in `eval`. Each stage uses the `TrainConfig` schedule. The peak rate is `--lr` (default `3e-4`). The cosine floor is one tenth of that rate unless `--min-lr` is set. Warmup defaults to 0, and `--warmup` has to be at most each stage that runs. AdamW uses betas `0.9` and `0.95` and epsilon `1e-8`. The run creates `--out` when that directory is missing. A path that already exists has to be a directory.

`--resume-codec` loads `codec.bin` from `--out` and keeps training it. `--resume-model` loads `model.bin`. Either flag, or both, continues that file. A component whose flag is off and whose step count is positive is created from `--preset`. `--preset` has to match a loaded checkpoint. The files store weights only, so resume builds a new AdamW and the schedule starts at step 1. `--codec-steps 0` keeps the loaded codec and prints `codec frozen`. `--resume-model` with `--codec-steps 0` loads `codec.bin` even without `--resume-codec`. `--steps 0` keeps the loaded model, prints `model frozen`, and requires `--resume-model`. A resumed model with a positive `--codec-steps` and no `--resume-codec` fails with `resume-codec`. `--resume-codec` with `--steps` above 0 and no `--resume-model` trains a new generator and replaces `model.bin`. `--resume-codec --codec-steps 0` keeps that codec and trains the new generator on it. Both counts at 0 fail with `steps`. `--codec-steps 0` without a codec file fails with `codec-steps`.

```bash
./build/train_data --json examples/harbor.json --out chat-run \
  --preset small --resume-codec --resume-model --codec-steps 50 --steps 50
```

The log prints `turns`, `bytes`, `preset`, and `seq_len`, then `codec resumed` or `model resumed` when that file was loaded, then a `codec` line, the codec steps, a `model` line, and the generator steps. Each step line starts with the local time `YYYY-MM-DD hh:mm:ss.sss`. The last step writes both files. `--ckpt-every` also writes during the run. The checkpoint stores weights only.

`examples/harbor.json` is two exchanges and renders as 175 bytes. The harbor question is longer than the `tiny` prompt budget, so that chat line needs `small`, `medium`, or `base`. A short run writes a checkpoint `chat` can load. A usable transcript model needs many exchanges and a full run. `--help` prints the flags and exits 0.

Errors print `train_data: <reason>` and the process exits 1. The reason is `json`, `chatml`, `out`, `preset`, `layers`, `d-model`, `heads`, `d-ff`, `num_heads`, `text`, `warmup`, `resume-codec`, `resume-model`, `codec-steps`, `steps`, `checkpoint`, or a flag name. `preset` is also a loaded checkpoint whose shape is not `--preset` plus the size flags. `layers`, `d-model`, `heads`, and `d-ff` are values below 1. `num_heads` is a width that does not divide into the head count, or an odd head width. `resume-codec` is a missing `codec.bin`, or a resumed model whose `--codec-steps` would train a new codec. `resume-model` is a missing `model.bin`. `codec-steps` is `--codec-steps 0` without a codec checkpoint. `steps` is both counts at 0, or `--steps 0` without `--resume-model`. `checkpoint` is a resumed file this library cannot load.

## Talk to a trained model

`examples/chat.cpp` loads `codec.bin` and `model.bin` from a `train_data` or `finetune` directory and continues a transcript with `mbr_complete`. It is a separate program from `ncm_tests`. The walkthrough is [examples/chat.md](examples/chat.md).

```bash
cmake --build build -j --target chat
./build/chat --model chat-run
```

`chat` prints `you>`, reads a line, and builds a prompt from the stored transcript plus `User: `, the line, a newline, and `Assistant:`. `model>` prints the suffix from `continuation`, with one leading space removed. The stored turn keeps that space, because the training text has a space after `Assistant:`. A decoded newline followed by `User:` ends the reply. A NUL ends it as well. `/reset` clears the transcript. `/quit` or end of input exits 0. An empty line is ignored. `--once TEXT` prints one reply and leaves the transcript unchanged.

`--plain` leaves those tags off. A stored turn is the line, the reply, and a newline. The next prompt is that transcript, then the line. A decoded `User:` does not end the reply. That path matches a checkpoint trained on `{"text": "..."}`.

`--chatml` wraps each turn as `<|im_start|>user`, the line, `<|im_end|>`, then `<|im_start|>assistant`. The reply stops at `<|im_end|>` or the next `<|im_start|>`. That matches a directory trained with `--chatml`. `--chatml` with `--plain` fails with `chatml`.

The prompt has to fit in the `reply_room` budget above. `chat` drops the oldest completed turn until it does. A line past that budget prints `chat: seq_len` and leaves the transcript as it was. In `--once` mode that case exits 1. An interactive error stays in the session and prints `you>` again.

Defaults are `--temperature 0.8`, `--top-k 16`, `--seed 1`, and `--candidates 16`. Temperature `0` is greedy. `--top-k` `0` keeps every code, and a positive value has to be at most the codebook size (64, 512, 2048, or 4096). `--candidates` is how many replies `mbr_complete` draws. The printed reply is the one with the highest mean chrF to the others. `1` is a single draw. Temperature `0` also draws once. `--help` prints the flags and exits 0.

Errors print `chat: <reason>`. The reason is `model`, `prompt`, `chatml`, `seq_len`, `byte`, `top_k`, `temperature`, or `candidates`. A failure before the prompt loop, including a bad `--model` or an empty `--once`, exits 1.

## Fine-tune an existing checkpoint

`examples/finetune.cpp` loads `codec.bin` and `model.bin`, trains on new dialogue JSON, writes a different directory, and prints one reply. It is a separate program from `ncm_tests`. The walkthrough is [examples/finetune.md](examples/finetune.md).

```bash
cmake --build build -j --target finetune
./build/finetune --from chat-run --json more.json --out chat-run-ft \
  --steps 100 --lr 1e-4 --prompt "Where does the bell stand?"
```

`--from` and `--out` are required, and so is one of `--json` or `--chatml`. `--from` is read only. `--chatml` trains on those documents and samples the first user turn as a ChatML prompt. `--plain` with `--chatml` fails with `chatml`. `--out` has to name a different directory, and an existing path has to be a directory. The checkpoint shape stays as it is. The run builds a fresh AdamW. The checkpoint stores weights only, so the schedule starts at step 1. The default peak is `1e-4`. Warmup defaults to 0, and the cosine floor is one tenth of `--lr`. With warmup 0 the first step is already on the cosine, and the last step of that stage is the floor. `--warmup` has to be at most each stage that runs.

`--codec-steps` defaults to 0. The log then prints `codec frozen`, and the saved `codec.bin` is the loaded codec. A positive count updates the codec first. The generator steps after that learn the updated codes. `--steps` defaults to 200. Both counts at 0 throw `steps`. `--steps 0` with a positive `--codec-steps` saves the generator as it was loaded.

The prompt is checked before `--out` is created. It has to fit in the `reply_room` budget above, so a harbor question on a `tiny` checkpoint throws `seq_len` and the directory is left unwritten. The default prompt is the `user` string of the first exchange. A file that has only prose continues the opening of that prose: leading whitespace is skipped, the cut is 48 bytes, and a newline ends it sooner. That path is plain. `--plain` forces the same path for a prompt passed on the command line. An empty prompt throws `prompt`.

After the save the process prints `prompt:` and `reply:`. The reply is `complete` plus `continuation`, with one leading space removed. `--temperature` and `--top-k` match `chat`. `--help` prints the flags and exits 0.

Errors print `finetune: <reason>` and the process exits 1. The reason is `from`, `json`, `chatml`, `out`, `steps`, `text`, `prompt`, `seq_len`, `warmup`, or a flag name. A sampling error after the save still exits 1, and the directory is already written.
