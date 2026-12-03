# How to fine-tune a checkpoint

`finetune` is the continued-training program in [`finetune.cpp`](finetune.cpp). It loads `codec.bin` and `model.bin` from a directory written by [`train_data`](train_data.md) or by an earlier `finetune` run, trains on new JSON, and writes a new directory. It then prints one reply. It is a separate program from `ncm_tests`.

The checkpoint shape stays as it is. A fresh AdamW is built for this run. Moments are not in the file, so the schedule starts at step 1.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh opencl
# or: ./build.sh cuda 75
cmake --build build -j --target finetune
```

On CUDA the second argument is the GPU architecture. `75` is an RTX 2060. The default is `86`, or `CMAKE_CUDA_ARCHITECTURES` when that argument is omitted.

## Prepare the new JSON

The file has the same shape as a [`train_data`](train_data.md) file. Use text you have the rights to train on.

```json
[
  {"user": "Where does the bell stand?", "assistant": "The bell stands on the harbor wall."}
]
```

## Run

`--from` is read only. `--out` has to be a different directory. The new directory receives `codec.bin` and `model.bin`, so [`chat`](chat.md) can load `--out`.

```bash
./build/finetune --from chat-run --json more.json --out chat-run-ft \
  --steps 100 --lr 1e-4 --prompt "Where does the bell stand?"
```

`--codec-steps` defaults to 0. The codec stays frozen and the generator keeps training on its codes. A positive `--codec-steps` updates the codec first. The generator steps after that learn the updated codes. `--steps 0` saves the generator as it was loaded, which is useful only when `--codec-steps` is positive and you accept that the generator still predicts the old codes.

The default peak learning rate is `1e-4`. Warmup defaults to 0. The cosine floor is one tenth of `--lr`. With `--warmup 0` the first step is already on the cosine, and the last step of that stage is the floor. Each step line starts with the local time `YYYY-MM-DD hh:mm:ss.sss`.

The reply is checked before training. The prompt has to fit in `seq_len` after `reply_room` bytes are left for the suffix. On a `tiny` checkpoint that budget is 24 bytes of prompt, so a harbor question fails with `seq_len` and nothing is written. Pass a short `--prompt`, or fine-tune a `small`, `medium`, or `base` checkpoint.

After the save the process prints:

```
prompt: Where does the bell stand?
reply: <reply>
```

The default prompt is the `user` string of the first exchange. A `--chatml` file uses the first user turn and wraps the sample as `<|im_start|>user` / `<|im_start|>assistant`. A file that has only `{"text": "..."}` continues the opening of that prose, up to 48 bytes, and stops at a newline. That path is plain: no `User:` / `Assistant:` tags. `--plain` forces the same path for a prompt you pass in. `--plain` with `--chatml` fails with `chatml`.

With `--ckpt-every` above 0, each stage also writes its file every N steps. The final save always runs.

## Flags

`--from` and `--out` are required, and so is one of `--json` or `--chatml`. `--help` prints this list and exits 0.

| Flag | Default | Role |
|---|---|---|
| `--from DIR` | | checkpoint directory, read only |
| `--json FILE` | | new dialogue JSON |
| `--chatml FILE` | | ChatML documents, instead of `--json` |
| `--out DIR` | | new directory, different from `--from` |
| `--codec-steps N` | 0 | codec updates, `0` freezes the codec |
| `--steps N` | 200 | generator updates |
| `--batch N` | 4 | windows per step |
| `--accum N` | 1 | windows per update |
| `--warmup N` | 0 | linear warmup, at most each stage that runs |
| `--log-every N` | 10 | print every Nth step |
| `--ckpt-every N` | 100 | extra saves, `0` saves at the end |
| `--lr FLOAT` | 1e-4 | peak learning rate for this run |
| `--min-lr FLOAT` | one tenth of `--lr` | cosine floor |
| `--wd FLOAT` | 0.1 | AdamW decay for the fresh optimizer |
| `--clip FLOAT` | 1 | gradient clip, `0` skips the clip |
| `--seed N` | 1 | window order and the reply sample |
| `--prompt TEXT` | first user line, or the opening of the prose. With `--chatml`, the first user turn | line to continue |
| `--plain` | off | continue `--prompt` as raw bytes. Not with `--chatml` |
| `--temperature FLOAT` | 0.8 | `0` is greedy |
| `--top-k N` | 16 | `0` keeps every code |

## When it fails

Errors print `finetune: <reason>` on stderr and the process exits 1. A `seq_len` failure happens before the new directory is written.

| Reason | Meaning |
|---|---|
| `from` | `--from` is missing, or it has no `codec.bin` or no `model.bin` |
| `json` | neither `--json` nor `--chatml` was passed, or the JSON file is missing or not dialogue this program reads |
| `chatml` | `--chatml` is combined with `--json` or `--plain`, or the file is missing, empty, or not ChatML |
| `out` | `--out` is missing, is a file, or is the same directory as `--from` |
| `steps` | `--codec-steps` and `--steps` are both 0 |
| `text` | the file rendered no bytes |
| `prompt` | the prompt is empty |
| `seq_len` | the prompt does not fit in the checkpoint window |
| `warmup` | warmup is longer than a stage that runs |
| a flag name | the flag is unknown, or its value is missing or out of range |

Library details are in [USAGE.md](../USAGE.md).
