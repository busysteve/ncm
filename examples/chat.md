# How to talk to a trained model

`chat` is the dialogue program in [`chat.cpp`](chat.cpp). It loads `codec.bin` and `model.bin` from a directory written by [`train_data`](train_data.md) or [`finetune`](finetune.md) and continues a `User:` / `Assistant:` transcript. `--plain` continues the line as raw bytes, which matches a `{"text": "..."}` checkpoint. It does not train. It is a separate program from `ncm_tests`.

Build from the repository root. Requirements are in the [README](../README.md).

```bash
./build.sh opencl
# or: ./build.sh cuda 75
cmake --build build -j --target chat
```

On CUDA the second argument is the GPU architecture. `75` is an RTX 2060. The default is `86`, or `CMAKE_CUDA_ARCHITECTURES` when that argument is omitted.

## Train

[`examples/harbor.json`](harbor.json) is two short exchanges. `small` leaves room for the question.

```bash
./build/train_data --json examples/harbor.json --out chat-run \
  --preset small --codec-steps 50 --steps 50
```

A short run writes a checkpoint the program can load. The reply is whatever those weights produce. The same file with `--preset tiny` trains, and the 32-byte window then accepts a short line such as `Hi`.

## Talk

```bash
./build/chat --model chat-run
```

The session looks like this. The terminal echoes the line you type after `you>`.

```
you> What is the harbor bell for?
model> It marks the hour and calls the boats home.
you> /quit
```

| Input | Effect |
|---|---|
| any other line | one assistant reply, then the prompt returns |
| `/reset` | clear the transcript and keep the model loaded |
| `/quit` | exit 0 |
| end of input | exit 0 |

An empty line is ignored. One leading space on the reply is hidden after `model>`. The transcript keeps that space, because the training text has a space after `Assistant:`.

`--once` prints a single reply and exits.

```bash
./build/chat --model chat-run --once "Who rings it?" --temperature 0 --top-k 1
```

```
model> <reply>
```

## A prose checkpoint

A model trained on `{"text": "..."}` has no `User:` / `Assistant:` lines. `--plain` feeds the transcript, then the line you typed, and prints the continuation.

```bash
./build/chat --model run --plain
```

```
you> The morning after
model> <continuation>
you> /quit
```

`--once` works with `--plain`.

## How a turn is built

Completed turns are stored as `User: ...\nAssistant: ...\n`. The next prompt is that transcript, then `User: `, the line you typed, a newline, and `Assistant:`. The model fills one window of `seq_len` bytes. Codes whose token span lies inside the prompt stay on the codec encoding of that prompt. Codes that cross into the reply are sampled. The codec decoder then reads the window, and the reply is the suffix.

`--candidates` draws that window more than once. The printed reply is the sample with the highest mean chrF against the other replies. That is minimum Bayes risk selection. The default is 16, the candidate count Kumbong et al. use for XSum. `--candidates 1` is one draw. Temperature `0` is also one draw, because every code is the argmax.

Sampling stops the printed reply at a newline followed by `User:`. A NUL ends it as well. The window still has a fixed length, so a long reply is cut when the window ends. `reply_room` keeps a quarter of the window for that suffix, and at least 8 bytes when `seq_len` is at least 16. On `tiny` that budget is 8 bytes of reply and 24 bytes of prompt. On `small` it is 32 and 96. On `medium` it is 128 and 384. On `base` it is 256 and 768.

`chat` drops the oldest completed turn until the prompt fits. A line that still does not fit prints `chat: seq_len` and leaves the transcript unchanged. In `--once` mode that same case exits 1.

With `--plain`, a completed turn is the line, the reply, and a newline. The next prompt is that transcript, then the line. A decoded `User:` does not end the reply.

`--chatml` matches a model trained with `--chatml`. A completed turn is `<|im_start|>user`, a newline, the line, `<|im_end|>`, a newline, `<|im_start|>assistant`, a newline, the reply, and `<|im_end|>`. The next prompt ends at `<|im_start|>assistant` and a newline. A decoded `<|im_end|>` or `<|im_start|>` ends the reply and is left off. A NUL ends it as well. A leading space stays. `--chatml` together with `--plain` fails with `chatml`.

Temperature `0` is greedy. `--top-k` keeps that many codebook rows, and `0` keeps every row. `--top-k` has to be at most the preset codebook size: 64, 512, 2048, or 4096.

## Flags

`--model` is required. `--help` prints this list and exits 0.

| Flag | Default | Role |
|---|---|---|
| `--model DIR` | | directory with `codec.bin` and `model.bin` |
| `--temperature FLOAT` | 0.8 | `0` is greedy |
| `--top-k N` | 16 | `0` keeps every code |
| `--candidates N` | 16 | MBR samples. `1` is one draw |
| `--seed N` | 1 | sampling rng |
| `--once TEXT` | | one reply, then exit |
| `--plain` | | prompt is the line, with no `User:` / `Assistant:` tags |
| `--chatml` | | prompt is ChatML. The reply stops at `<|im_end|>` or `<|im_start|>` |

## When it fails

Errors print `chat: <reason>` on stderr. In an interactive session the process stays up and prints `you>` again. `--once` exits 1.

| Reason | Meaning |
|---|---|
| `model` | `--model` is missing, or the directory has no `codec.bin` or no `model.bin` |
| `prompt` | `--once` was given an empty string |
| `chatml` | `--chatml` and `--plain` are both set |
| `seq_len` | the line does not fit in the window after room is left for the reply |
| `byte` | a prompt byte is outside the codec vocabulary |
| `top_k` | `--top-k` is larger than the codebook |
| `temperature` | the value is negative or not finite |
| `candidates` | `--candidates` is below 1 |

Training flags stay on `train_data`. `--resume-codec` and `--resume-model` keep training the checkpoints in that directory. To train them into a new directory, see [finetune](finetune.md). Library details are in [USAGE.md](../USAGE.md).
