# How to train on JSON

`train_data` is the dialogue trainer in [`train_data.cpp`](train_data.cpp). It reads a JSON file, trains the codec, then trains the concept model, and writes `codec.bin` and `model.bin`. `--resume-codec` and `--resume-model` continue those files. [`chat`](chat.md) loads that directory. It is a separate program from `ncm_tests`.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh opencl
# or: ./build.sh cuda 75, ./build.sh amd, ./build.sh arc, ./build.sh agx, ./build.sh cpu
cmake --build build -j --target train_data
```

On CUDA the second argument is the GPU architecture. `75` is an RTX 2060. The default is `86`, or `CMAKE_CUDA_ARCHITECTURES` when that argument is omitted.

## JSON

The file is one JSON value, or several values separated by whitespace. A JSON Lines file is that second form. Blank space between values is ignored.

An exchange is an object with `user` and `assistant` strings. Both have to be non-empty.

```json
[
  {"user": "What is the harbor bell for?", "assistant": "It marks the hour and calls the boats home."},
  {"user": "Who rings the harbor bell?", "assistant": "The keeper rings it when the tide turns."}
]
```

[`examples/harbor.json`](harbor.json) is that file. The same turns can be written as `messages` or ShareGPT `conversations`. A `system` role is left out. `human` and `gpt` are `user` and `assistant`.

```json
{"messages": [
  {"role": "user", "content": "Who rings the harbor bell?"},
  {"role": "assistant", "content": "The keeper rings it when the tide turns."}
]}
```

```json
{"conversations": [
  {"from": "human", "value": "Who rings the harbor bell?"},
  {"from": "gpt", "value": "The keeper rings it when the tide turns."}
]}
```

A wrapper object may hold those exchanges under `exchanges` or `data`. A prose object is `{"text": "..."}`. Pieces are rendered in the order they appear. Each exchange becomes:

```
User: Who rings the harbor bell?
Assistant: The keeper rings it when the tide turns.
```

There is one space after each colon. The assistant string in the JSON does not include that space. The bytes are a `Corpus`: a window may start in the middle of a line, and a short file wraps.

## ChatML

`--chatml FILE` replaces `--json`. A blank line separates documents. A document is `<|im_start|>`, a role, a newline, the text, and `<|im_end|>`. The roles are `user`, `assistant`, and `system`. The training bytes are those documents joined by a blank line. `turns` counts assistant roles. Passing both `--json` and `--chatml` fails with `chatml`.

```
<|im_start|>user
Who rings the bell at dawn?<|im_end|>
<|im_start|>assistant
The keeper rings the bell at dawn.<|im_end|>
```

`sentence_extractor` writes that file. `chat --chatml` continues a model trained on it.

## Files and directories

`--files LIST` reads one file path per line instead of `--json` or `--chatml FILE`. Blank lines and lines starting with `#` are ignored, and relative paths are resolved from the directory containing `LIST`. `--dir DIR` recurses `DIR` and reads every regular file in lexicographic path order. Directory symlinks are not followed and file symlinks are skipped.

With `--chatml` (without a filename), every file in `--files` or `--dir` is parsed as ChatML and joined with a blank line. Without `--chatml`, `.json` and `.jsonl` files are parsed as dialogue JSON and other regular files are read as raw text.

```bash
./build/train_data --dir data --chatml --out chat-run \
  --preset small --codec-epochs 3 --epochs 5 --lr-anneal
```

## Run

```bash
./build/train_data --json examples/harbor.json --out chat-run \
  --preset small --codec-steps 50 --steps 50
```

`small` has a 128-byte window, which holds a short question and a short reply. `tiny` is 32 bytes. A full harbor question does not fit in `tiny`, so [`chat`](chat.md) on a tiny checkpoint needs a short line such as `Hi`. `medium` is 512 bytes. `base` is 1024 bytes. The host nearest-code search grows with the codebook, so `base` is the large preset.

The run prints `files` (when using `--files` or `--dir`), the turn count, the byte count, the preset, `seq_len`, and `steps_per_epoch` (`ceil(bytes / (batch * accum * seq_len))`), followed by `codec_epochs` / `epochs` when epoch flags are set, then a `codec` line and a `model` line. A resumed file adds `codec resumed` or `model resumed` after `seq_len`. A size flag adds `spec layers=<n> d_model=<n> heads=<n> d_ff=<n>` after `seq_len`. `--codec-steps 0` prints `codec frozen`. `--steps 0` prints `model frozen`. Steps use the same log as the library trainers. Each of those lines starts with the local time `YYYY-MM-DD hh:mm:ss.sss` followed by the 1-based `epoch`. The last step writes both files, and `--ckpt-every` writes during the run. AdamW moments are not stored.

```
turns 2
bytes 175
preset small
seq_len 128
steps_per_epoch 1
codec
YYYY-MM-DD hh:mm:ss.sss epoch 10 step 10 loss ... recon ... lr ... grad_norm ...
model
YYYY-MM-DD hh:mm:ss.sss epoch 10 step 10 loss ... lr ... grad_norm ...
wrote chat-run/codec.bin
wrote chat-run/model.bin
```

Two exchanges and a few dozen steps prove the loop. They do not teach a reply. A usable transcript model needs many exchanges and a full run.

## Resume

`--resume-codec` loads `codec.bin` from `--out` and keeps training it. `--resume-model` loads `model.bin` from `--out` and keeps training it. Use either flag, or both. The checkpoint stores weights only, so resume builds a new AdamW and the warmup and cosine start at step 1. `--preset` and any size flags have to match the file. A different shape fails with `preset`.

```bash
./build/train_data --json examples/harbor.json --out chat-run \
  --preset small --codec-steps 50 --steps 50

./build/train_data --json examples/harbor.json --out chat-run \
  --preset small --resume-codec --resume-model --codec-steps 50 --steps 50
```

`--codec-steps 0` keeps the loaded codec and prints `codec frozen`. `--resume-model` with `--codec-steps 0` loads `codec.bin` even without `--resume-codec`, so the frozen codec is the one the model was trained with. `--steps 0` keeps the loaded model and requires `--resume-model`.

```bash
./build/train_data --json examples/harbor.json --out chat-run \
  --preset small --resume-model --codec-steps 0 --steps 50
```

A resumed model with a positive `--codec-steps` and no `--resume-codec` fails with `resume-codec`. Pass `--resume-codec` to keep training the codec, or `--codec-steps 0` to freeze it. `--resume-codec` alone, with `--steps` above 0, trains a new generator and replaces `model.bin`. `--resume-codec --codec-steps 0` keeps that codec and trains the new generator on it. Both counts at 0 fail with `steps`.

## Generator shape

`--preset` selects the codec and the starting generator. `--layers`, `--d-model`, `--heads`, and `--d-ff` replace those fields of the generator. An omitted flag keeps the preset value. `--d-model 128` on `tiny` leaves 4 heads and `d_ff` 128. The codec width, the codebook, the levels, and the window stay with the preset. Dropout, RoPE, and corruption stay with the preset.

`d_model` has to be divisible by `--heads`, and the head width has to be even. A bad pair fails with `num_heads` before any training. Resume repeats the same `--preset` and the same size flags.

```bash
./build/train_data --json examples/harbor.json --out chat-run \
  --preset tiny --layers 4 --d-model 128 --heads 4 --d-ff 256 \
  --codec-steps 50 --steps 50
```

## Flags

`--out` is required, and so is one of `--json`, `--chatml FILE`, `--files`, or `--dir`. `--help` prints the list and exits 0.

| Flag | Default | Role |
|---|---|---|
| `--json FILE` | | dialogue JSON |
| `--chatml [FILE]` | | ChatML file, or with `--files`/`--dir` parse each file as ChatML |
| `--files LIST` | | file list, one path per line (`#` comments and blank lines ignored) |
| `--dir DIR` | | recurse `DIR` and read every regular file in lexicographic order |
| `--out DIR` | | directory for `codec.bin` and `model.bin` |
| `--preset NAME` | `tiny` | `tiny`, `small`, `medium`, or `base`. A resumed file has to match it and the size flags |
| `--layers N` | preset | generator layers, at least 1 |
| `--d-model N` | preset | generator width |
| `--heads N` | preset | generator heads |
| `--d-ff N` | preset | generator feed-forward width |
| `--resume-codec` | off | continue `codec.bin` already in `--out` |
| `--resume-model` | off | continue `model.bin` already in `--out` |
| `--batch N` | 4 | windows per step |
| `--codec-steps N` | 200 | codec updates. `0` keeps a resumed codec (mutually exclusive with `--codec-epochs`) |
| `--codec-epochs N` | off | train codec for `N` epochs (`N * steps_per_epoch` updates) instead of `--codec-steps` |
| `--steps N` | 200 | generator updates. `0` keeps a resumed model (mutually exclusive with `--epochs`) |
| `--epochs N` | off | train generator for `N` epochs (`N * steps_per_epoch` updates) instead of `--steps` |
| `--accum N` | 1 | windows per update |
| `--warmup N` | 0 | linear warmup steps, at most each stage length |
| `--log-every N` | 10 | print every Nth step, `0` is silent |
| `--ckpt-every N` | 100 | extra saves, `0` saves at the end |
| `--lr FLOAT` | 3e-4 | peak learning rate |
| `--min-lr FLOAT` | one tenth of `--lr` | learning-rate floor |
| `--lr-anneal` | off | hold `--lr` constant after warmup through epochs `1..(N-1)`, then linearly anneal to `--min-lr` over the final epoch |
| `--wd FLOAT` | 0.1 | AdamW decay |
| `--clip FLOAT` | 1 | gradient clip, `0` skips the clip |
| `--seed N` | 1 | window order. A component that is not resumed uses it for its initial weights |

AdamW uses beta1 `0.9`, beta2 `0.95`, and epsilon `1e-8`. The codec is set to `eval` before the generator trains. Resume starts a new AdamW at step 1. [`finetune`](finetune.md) continues the directory into a different one.

## When it fails

Errors print `train_data: <reason>` on stderr and the process exits 1.

| Reason | Meaning |
|---|---|
| `json` | none of `--json`, `--chatml`, `--files`, or `--dir` was passed, or `--json` is not a file or not dialogue JSON this program reads |
| `chatml` | `--chatml` conflicts with `--json` or combines a filename with `--files`/`--dir`, the file is missing or empty, or it is not ChatML |
| `files` | `--files` is combined with `--json`, missing, empty, or names a missing path |
| `dir` | `--dir` is combined with `--json` or `--files`, is not a directory, or has no regular files |
| `codec_epochs` | `--codec-epochs` is below 1, combined with `--codec-steps`, or overflows `int` steps |
| `epochs` | `--epochs` is below 1, combined with `--steps`, or overflows `int` steps |
| `out` | `--out` is missing or is a file |
| `preset` | the name is not `tiny`, `small`, `medium`, or `base`, or a resumed checkpoint does not match `--preset` and the size flags |
| `layers` | `--layers` is below 1 |
| `d-model` | `--d-model` is below 1 |
| `heads` | `--heads` is below 1 |
| `d-ff` | `--d-ff` is below 1 |
| `num_heads` | `d_model` is not divisible by the head count, or the head width is odd |
| `text` | the file rendered no bytes |
| `warmup` | warmup is longer than a stage that runs |
| `resume-codec` | `codec.bin` is missing, or the model is resumed while `--codec-steps` would train a new codec |
| `resume-model` | `--resume-model` is set and `model.bin` is missing |
| `codec-steps` | `--codec-steps` is 0 and no codec checkpoint is loaded |
| `steps` | both counts are 0, or `--steps` is 0 and `--resume-model` is off |
| `checkpoint` | a resumed file is not a codec or model checkpoint of this library |
| a flag name | the flag is unknown, or its value is missing or out of range |

Library details are in [USAGE.md](../USAGE.md).
