# How `train_data` trains

`train_data` turns a dialogue file into two checkpoints, `codec.bin` and `model.bin`. The codec learns a coarse-to-fine stack of discrete codes for a byte window. The concept model then learns to predict those codes, one level at a time, from the coarser reconstruction. Chat loads the pair and continues a prompt. The flag list and a short run are in [examples/train_data.md](../examples/train_data.md). The shapes of one codec step and one generator level are in [architecture.md](architecture.md).

The split is the training plan in Kumbong et al., Next-Concept Modeling. Stage one is a residual vector-quantized autoencoder. Stage two freezes it and trains a transformer on its codes. A byte is the token. The codec vocabulary is 256.

## Why the stages are separate

Generation walks the hierarchy from coarse to fine. Each level is a set of codebook rows, and the bytes are read back from the sum of those rows. That only works if two things are true at once.

The coarse rows have to carry real information. If the codec can ignore them and let the finest level repair the bytes, a partial reconstruction is garbage, and the generator has nothing stable to condition on.

The codes have to stay put while the generator learns them. The generator's labels are the codec's code indices. If the codec kept moving, yesterday's target would be a different row today. Freezing the codec makes the labels a fixed function of the bytes.

So the program fits the codec to completion, switches it to `eval`, and only then fits the generator. The generator's optimizer does not hold codec parameters.

```mermaid
flowchart TD
    file["JSON or ChatML file"] --> bytes["One byte string"]
    bytes --> corpus["Corpus: random wrapped windows"]
    preset["Preset, plus any generator size flags"] --> codec0["Fresh codec, or codec.bin"]
    preset --> model0["Fresh generator, or model.bin"]
    corpus --> codecFit["Stage 1: CodecTrainer"]
    codec0 --> codecFit
    codecFit --> frozen["Codec in eval, weights fixed"]
    corpus --> modelFit["Stage 2: ConceptTrainer"]
    frozen --> modelFit
    model0 --> modelFit
    codecFit --> files["codec.bin and model.bin"]
    modelFit --> files
```

## What the program does before the first step

It reads one file. `--json` renders exchanges as `User: ` + the user string + a newline + `Assistant: ` + the assistant string + a newline, with one space after each colon. A `text` field is copied through as prose. `--chatml` trains on the file itself: `<|im_start|>` documents separated by a blank line. The two flags together are rejected. The rendered string has to be non-empty.

That string is a `Corpus`. A batch row is not an aligned question and answer. `Corpus::batch` draws a start byte uniformly, then takes `seq_len` bytes, wrapping to the start of the string when it runs off the end. A short file repeats. A window can start in the middle of a word or a tag. Both stages train on this stream. The `User:` / `Assistant:` markup is in the stream so that a later prompt of the same shape is a prefix the model has seen, but the loss is next-code prediction on the bytes, not a separate prompt-and-response loss.

`--preset` is `tiny`, `small`, `medium`, or `base`. It fixes the window, the codec, the codebook, and the level lengths. `--layers`, `--d-model`, `--heads`, and `--d-ff` replace those four fields of the generator. The codec shape stays with the preset. Dropout, RoPE, corruption, and nested dropout stay with the preset.

| | tiny | small | medium | base |
|---|---:|---:|---:|---:|
| Window | 32 | 128 | 512 | 1024 |
| Levels | 4, 8, 16, 32 | 8 … 128 | 8 … 512 | 8 … 1024 |
| Codebook | 64 | 512 | 2048 | 4096 |
| Nested dropout | 0.5 | 0.3 | 0.3 | 0.3 |
| Code corruption | 0.1 | 0.1 | 0.1 | 0.05 |
| Generator dropout | 0 | 0.1 | 0.1 | 0.1 |
| Embed, generator width | 64, 64 | 256, 256 | 512, 512 | 384, 768 |

Commitment cost is 0.25. Level-weight alpha is 0. Codec dropout is 0. The encoder uses learned absolute positions and LayerNorm. The decoder and the generator use RoPE and RMSNorm. Bias is off. The activation is SwiGLU. Attention is bidirectional.

A fresh codec and a fresh generator are each constructed from `--seed`. Those two initializers are separate. One more `std::mt19937`, also seeded with `--seed`, supplies the window starts, the nested-dropout draws, and the corruption draws for the whole run. Resume loads weights and still starts that generator at `--seed`. It does not continue the random stream from the earlier process.

`--codec-steps` and `--steps` are the two stage lengths. The default is 200 each. A count of 0 skips that stage and keeps the loaded weights. Skipping the codec requires a codec checkpoint, because the generator trains against that codec. Skipping the generator requires `--resume-model`. Both counts at 0 are rejected. Resuming a generator while training a new codec is rejected: the loaded generator's labels would no longer be the codes of the codec on disk. `--resume-model` with `--codec-steps 0` loads `codec.bin` even without `--resume-codec`, so the frozen codec is the one that generator was trained with. A loaded file has to match `--preset` and the size flags.

## One update

`CodecTrainer` and `ConceptTrainer` share this loop. `train_data` builds a fresh AdamW for each stage that runs, with beta1 `0.9`, beta2 `0.95`, and epsilon `1e-8`. The checkpoint stores weights only, so the moments always start at zero, including on resume.

```mermaid
flowchart TD
    step["Step t, from 1 to the stage length"] --> lr["Set the learning rate"]
    lr --> zero["zero_grad, set train mode"]
    zero --> micros["grad_accum_steps microbatches"]
    micros --> each["Draw a batch, run step with scale 1/accum"]
    each --> mean["Mean of the unscaled losses"]
    mean --> clip["Clip the global gradient norm to --clip"]
    clip --> adam["AdamW step"]
    adam --> log["Log when t is a multiple of --log-every"]
    log --> save["Save on --ckpt-every, and on the last step"]
```

The learning rate is `learning_rate_at`. With the default warmup of 0, step 1 is already on the cosine, just below `--lr`, and the last step is exactly `--min-lr`. The default floor is one tenth of `--lr`. Warmup, when set, is linear, and the step equal to `--warmup` is exactly the peak. Warmup has to fit in every stage that runs.

`--accum` is the number of microbatches per update. The default is 1. Each microbatch is `--batch` windows. The default batch is 4. `step` returns the unscaled loss and scales the backward by `1 / accum`, so the logged loss is the mean loss and the update matches that mean.

`--clip` defaults to 1. The logged `grad_norm` is the L2 norm before that scale. A non-finite loss throws `non-finite loss`. A non-finite norm throws `non-finite grad`. `--clip 0` leaves a finite norm unscaled and still rejects a non-finite one.

`--log-every` defaults to 10, and 0 is silent. A step is printed when it is a multiple of that interval. `--ckpt-every` defaults to 100, and 0 saves only at the end of the stage. After both stages, the program writes both files again, including a stage that was frozen. AdamW moments are not in the file.

Decay is `--wd`, default 0.1. `adamw_groups` decays a rank-2 tensor unless its name contains `norm` or `ln`, or ends in `.bias`. Embeddings and the generator query decay. Norms do not.

## Codec training

The codec is a multiscale residual VQ-VAE. Its job is to turn a window of bytes into a hierarchy of codes, and to turn a partial sum of those codes back into the same bytes. The generator will later treat the codes as the objects it predicts, so the hierarchy has to be discrete, ordered from short to long, and useful before the last level is filled in.

### The forward

`CodecTrainer::fit` calls `codec.train()` and `codec.step` on each microbatch.

```mermaid
flowchart TD
    bytes["Byte ids, shape batch by seq_len"] --> emb["Token embedding plus a learned position"]
    emb --> enc["Encoder trunk, bidirectional, LayerNorm"]
    enc --> z["Latent z"]
    z --> cut["Sample a cutoff"]
    cut --> loop["For each level up to the cutoff"]
    loop --> down["Mean-pool the residual z minus z_hat down to ell_k"]
    down --> nn["Nearest codebook row"]
    nn --> up["Repeat that row across the token span and add it to z_hat"]
    up --> loop
    up --> dec["Decoder trunk on z_hat, RoPE, head to 256 bytes"]
    dec --> ce["Token cross-entropy against the input bytes"]
```

`z_hat` starts at zero. Level `k` does not quantize `z`. It quantizes the residual left by the coarser levels, after that residual has been averaged down to `ell_k` positions. The average is `downsample`: each code owns a token span from `token_span`, and those spans partition the window. When `ell_k` divides `seq_len` the spans are equal. When it does not, neighboring spans differ by one byte. The chosen codebook vector is then repeated across that same span and added into `z_hat`. The repeat is the reconstruction operator. The value that enters `z_hat` is the codebook row, not the pooled residual.

Nearest-code search runs on the host. It is squared Euclidean distance, and a tie keeps the smaller index, so the same vector and table always pick the same row. Independent rows of that search run together when a level has many positions. When a level has only a few positions, each row's scan is split across the vocabulary, and the chunk winners are merged from the low index upward, so a tie still keeps the smaller index. The span average, the repeat, the residual add, and the per-element split into `grad_z` and `grad_code` use the same pool. A short loop stays on the caller. The code index has no gradient. The selected row is gathered through `nn::Embedding` so the backward still has a tape. Codebook rows are initialized `N(0, 1)`.

The decoder reads the whole `z_hat` and produces a logit vector per byte. The reconstruction term is `sequence_cross_entropy` of those logits against the input ids. It is a mean over the window.

### Nested dropout

Before the quantizer runs, `sample_cutoff` picks how many leading levels this step may use. With `nested_dropout` at 0, or with a single level, the cutoff is every level. Otherwise a uniform draw in `[0, 1)` keeps every level when it lands at or above the rate. When it lands below the rate, the cutoff is uniform in `1 .. K-1`: at least one level, and at least the finest level dropped.

Tiny does this on half of its steps. The other presets do it on 30 percent. The token loss and both squared-error terms see only that prefix. Levels past the cutoff are absent from `z_hat` and get no codebook gradient on that step.

This is what makes a coarse `z_hat` decode. The generator conditions on prefixes of the hierarchy, and sampling starts from zeros and adds one level at a time. A codec that only reconstructs from the full stack would leave those prefixes empty of content.

### The loss

For `N = batch * seq_len * embed_dim` and `beta = 0.25`:

```
mse  = mean over N of (z - z_hat)^2
vq   = (beta + 1) * mse
loss = recon + vq
```

`recon` is the token cross-entropy. The log line prints `loss` and `recon`. The `vq` term is the gap between them. It is the sum of two squared errors on the same residual.

The commitment term is `beta * mse` with the stop-gradient on `z_hat`. It moves the encoder output toward the reconstruction the codes actually produced. Without it the encoder can wander off to vectors the codebook cannot represent.

The codebook term is `mse` with the stop-gradient on `z`. It moves the selected rows toward the encoder output. Without it the rows can sit still while the encoder chases them, and the quantizer never settles.

Both are evaluated at the sampled cutoff, on the `z_hat` built from that prefix.

### The backward

The code index is discrete, so the reconstruction gradient is copied across it with a straight-through estimator. The decoder gradient with respect to `z_hat` is `grad_hat`. The encoder and the codebooks then see different combinations:

```
grad_z    = grad_hat + beta * (2 / N) * (z - z_hat)
grad_code = grad_hat +         (2 / N) * (z_hat - z)
```

`grad_z` is applied at the encoder output. That is the token gradient, as if the quantizer were the identity, plus the commitment pull. It flows through the encoder trunk into the token embedding and the position embedding.

`grad_code` is applied at `z_hat`. The token gradient reaches the selected rows because `z_hat` is a sum of those rows. The codebook term pulls the same rows toward `z`. `upsample_adjoint` sums the byte-level gradient back onto the code that owned each span, which is the gradient of the repeat. `nn::Embedding::backward` scatters that sum into the selected rows. Levels are walked from fine to coarse. Each level's book is updated from the same `grad_code`, through its own span map.

The encoder does not receive the codebook term. That term stops at `z`. The codebooks do not receive the commitment term. That term stops at `z_hat`.

After the clip and the AdamW step, the codec's weights have moved and its codes for a given window may have moved with them. That is safe only while the generator has not started. The next stage treats `encode` as a fixed labeler.

## Generator training

`fit_model` prints `model`, sets the codec to `eval`, and builds an AdamW over the generator only. `ConceptTrainer::fit` calls `codec.eval()` again and never calls `codec.step`. `encode` builds codes with host gathers and no embedding tape, so the codec gets no gradient from this stage.

The generator's job is to predict every code of level `k` in one forward, conditioned on the reconstruction of levels `0 .. k-1`. At sampling time those predictions are drawn coarse to fine and the codec decoder reads the sum. Training matches that factorization: the codes inside a level are independent given the coarser reconstruction, and the levels are ordered.

### The forward

```mermaid
sequenceDiagram
    participant Corpus
    participant Codec
    participant Host
    participant Trunk as Generator trunk
    participant Loss as sequence_cross_entropy

    Corpus->>Codec: byte window
    Codec-->>Host: clean codes, every level
    Host->>Host: copy the codes and corrupt the copy
    loop coarse level to fine level
        Host->>Host: mean-pool z_hat to ell_k and add this level's query
        Host->>Trunk: one bidirectional forward
        Trunk->>Loss: code logits against the clean ids
        Loss-->>Trunk: gradient scaled by w_k times ell_k over accum
        Trunk-->>Host: query gradient and block gradients
        Host->>Codec: add this level from the corrupted codes
    end
```

`encode` uses every level. Nested dropout does not apply here. The clean ids are the labels for the whole stage.

`z_hat` again starts at zero. For level `k` the host mean-pools it to `ell_k`, projects with a bias-free linear map when `embed_dim != d_model`, and adds a learned query row at every position. The mean-pool and the query add run on the host pool. The query gradient sums positions from low to high for each feature, and those features run side by side. Corruption is drawn on the caller, level by level and code by code. Level 0 would otherwise be a zero input. Base is the preset that projects, from 384 to 768. A `--d-model` that differs from the codec width does the same.

The trunk is bidirectional RoPE blocks, a final RMSNorm, and a bias-free linear map to `codebook_size`. RoPE positions are `0 .. ell_k-1`. They restart every level, because each forward has length `ell_k` and the trunk does not keep a cache across levels. Levels do not attend to each other.

The cross-entropy uses the clean ids. After that forward and its backward, `add_level` writes the corrupted codes of this level into `z_hat`. The next level therefore conditions on a damaged copy of the coarser codes. The loss never sees that damage as a label.

### Corruption

With probability `corruption`, each conditioning code is replaced by a different row of the same book, drawn uniformly from the other indices. Tiny, small, and medium use 0.1. Base uses 0.05. The draw is independent per code.

This is there because sampling is coarse to fine. A mistake at a coarse level changes `z_hat`, and every finer level then conditions on something the codec's `encode` would not have produced. Training only on clean prefixes would make those finer levels brittle. Replacing a fraction of the conditioning codes teaches the level to predict the right clean target from a slightly wrong history. The labels stay the clean codes.

### The loss and the level weights

`sequence_cross_entropy` returns a mean over the `ell_k` positions of that level. The reported loss is

```
sum_k (w_k * ell_k) * mean_nll_k
```

with

```
w_k = ell_k^(-alpha) / sum_j ell_j^(1 - alpha)
```

Alpha is 0 on every preset, so `w_k` is `1 / sum_j ell_j` and `w_k * ell_k` is that level's share of the code positions. The sum is then the mean negative log likelihood of every code in the window. A longer level contributes more because it has more codes. Alpha 1 would give every level the same share instead. The backward scales the logit gradient by `w_k * ell_k / accum` before it enters the trunk.

The log line prints that loss, the learning rate, and the gradient norm. There is no separate reconstruction term. The codec is not in this loss.

### Why one level at a time is one update

The trunk holds a single forward tape, so a level must backward before the next level can forward. `zero_grad` runs once per optimizer step, before the microbatches. Each level's backward adds into the same parameter gradients. The query row of level `k` receives the sum, over positions, of that level's input gradient. Across levels and microbatches those additions stack.

Because levels do not attend to each other, that sum is the same parameter gradient as one block-diagonal forward of every level. The sequential loop is how the one tape is reused. Dropout, when the preset has it, is drawn separately on each of those forwards. Tiny's generator dropout is 0.

After the last level, the summed query gradient is uploaded and AdamW steps the generator. The codec weights are unchanged.

## What a finished run holds

`codec.bin` is the codec after its last update, or the file that was loaded when the codec stage was skipped. `model.bin` is the same for the generator. Either file can also appear earlier, at a multiple of `--ckpt-every`. A crash during the codec stage leaves the latest codec checkpoint and leaves any previous `model.bin` untouched. A crash during the generator stage leaves the finished codec and the latest generator checkpoint.

Loading the directory in `chat` pairs them again. `complete` asks the frozen codec to encode the prompt, keeps every code that lies inside the prompt, and samples the codes that cross into the reply. That sampling loop is the generator's training factorization run without a loss: coarse to fine, all codes of a level in one forward, then the codec decoder reads `z_hat`.

A short run on two exchanges checks that both stages finish and write files. The loss does not have to fall for that check. A transcript model needs a large corpus and a full stage length, because each step only sees a few random windows of the byte stream.
