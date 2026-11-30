# How to train on JSON

`train_data` is the dialogue trainer in [`train_data.cpp`](train_data.cpp). It reads a JSON file, trains the codec, then trains the concept model, and writes `codec.bin` and `model.bin`. [`chat`](chat.md) loads that directory. It is a separate program from `ncm_tests`.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh opencl
# or: ./build.sh cuda, ./build.sh amd, ./build.sh arc, ./build.sh agx
cmake --build build -j --target train_data
```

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

## Run

```bash
./build/train_data --json examples/harbor.json --out chat-run \
  --preset small --codec-steps 50 --steps 50
```

`small` has a 128-byte window, which holds a short question and a short reply. `tiny` is 32 bytes. A full harbor question does not fit in `tiny`, so [`chat`](chat.md) on a tiny checkpoint needs a short line such as `Hi`. `base` is 1024 bytes. The host nearest-code search grows with the codebook, so `base` is the large preset.

The run prints the turn count, the byte count, the preset, and `seq_len`, then a `codec` line and a `model` line. Steps use the same log as the library trainers. The last step writes both files, and `--ckpt-every` writes during the run. AdamW moments are not stored.

```
turns 2
bytes 175
preset small
seq_len 128
codec
step 10 loss ... recon ... lr ... grad_norm ...
model
step 10 loss ... lr ... grad_norm ...
wrote chat-run/codec.bin
wrote chat-run/model.bin
```

Two exchanges and a few dozen steps prove the loop. They do not teach a reply. A usable transcript model needs many exchanges and a full run.

## Flags

`--out` is required, and so is one of `--json` or `--chatml`. `--help` prints the list and exits 0.

| Flag | Default | Role |
|---|---|---|
| `--json FILE` | | dialogue JSON |
| `--chatml FILE` | | ChatML documents, instead of `--json` |
| `--out DIR` | | directory for `codec.bin` and `model.bin` |
| `--preset NAME` | `tiny` | `tiny`, `small`, or `base` |
| `--batch N` | 4 | windows per step |
| `--codec-steps N` | 200 | codec updates |
| `--steps N` | 200 | generator updates |
| `--accum N` | 1 | windows per update |
| `--warmup N` | 0 | linear warmup steps, at most each stage length |
| `--log-every N` | 10 | print every Nth step, `0` is silent |
| `--ckpt-every N` | 100 | extra saves, `0` saves at the end |
| `--lr FLOAT` | 3e-4 | peak learning rate |
| `--min-lr FLOAT` | one tenth of `--lr` | cosine floor |
| `--wd FLOAT` | 0.1 | AdamW decay |
| `--clip FLOAT` | 1 | gradient clip, `0` skips the clip |
| `--seed N` | 1 | window order and initial weights |

AdamW uses beta1 `0.9`, beta2 `0.95`, and epsilon `1e-8`. The codec is set to `eval` before the generator trains. [`finetune`](finetune.md) continues the directory on more JSON.

## When it fails

Errors print `train_data: <reason>` on stderr and the process exits 1.

| Reason | Meaning |
|---|---|
| `json` | neither `--json` nor `--chatml` was passed, or `--json` is not a file or not dialogue JSON this program reads |
| `chatml` | `--chatml` and `--json` are both set, the file is missing or empty, or it is not ChatML |
| `out` | `--out` is missing or is a file |
| `preset` | the name is not `tiny`, `small`, or `base` |
| `text` | the file rendered no bytes |
| `warmup` | warmup is longer than `--codec-steps` or `--steps` |
| a flag name | the flag is unknown, or its value is missing or out of range |

Library details are in [USAGE.md](../USAGE.md).
