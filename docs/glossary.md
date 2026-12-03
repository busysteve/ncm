# Glossary

Terms for the codec and the generator. Byte layouts and call sequences are in [USAGE.md](../USAGE.md). The source layout is in [code-structure.md](code-structure.md). The two diagrams are in [architecture.md](architecture.md).

### Alpha

The level-weight exponent. `w_k = ell_k^(-alpha) / sum_j ell_j^(1-alpha)`. Alpha 0 gives every code position the same share of the generator loss. Alpha 1 gives every level the same share. Presets use 0.

### Codebook

One `nn::Embedding` per level. The row count is `codebook_size`. The row width is `embed_dim`. Rows are initialized `N(0, 1)`. The host picks a row by squared distance. The device scatters the gradient of the selected rows.

### Commitment

The term `commitment_cost * mean((z - stopgrad(z_hat))^2)`. It trains the encoder to stay near the reconstruction. Presets use `0.25`. The logged `vq` also adds the codebook term, which is the same mean with the stop-gradient on `z` instead.

### Corruption

The probability that a conditioning code is replaced by a different row from the same book before it is written into `z_hat`. Labels are the codes from `encode` and are not replaced. `sample` does not corrupt.

### Dialogue

JSON turned into training bytes. An exchange renders as `User: ` + the user string + a newline + `Assistant: ` + the assistant string + a newline. A `text` field is copied through as prose. A ChatML file is `<|im_start|>role`, a newline, the text, and `<|im_end|>`, with a blank line between documents. `train_data` and `finetune` wrap those bytes as a `Corpus`.

### Cutoff

How many leading levels the codec uses on one step. `nested_dropout` 0 always sets the cutoff to the number of levels. A dropped step draws the cutoff uniformly from `1 .. K-1`.

### Level

One codebook and one length `ell_k`. Lengths are strictly increasing and the last length is `seq_len`. The generator predicts a level from all coarser levels, then appends it.

### Minimum Bayes risk

The pick among several sampled replies. Each reply is scored by its mean chrF against the others, and the highest score wins. chrF uses character n-grams of order 1 through 6 with beta 2. A tie keeps the earlier sample. `chat` uses this through `--candidates`. Temperature 0 samples once.

### Nested dropout

Training the codec on a random prefix of the hierarchy so a coarse `z_hat` still decodes. See [cutoff](#cutoff).

### Prompt

The bytes `complete` locks. A code whose token span ends at or before that length keeps the codec id. `chat` builds the prompt as the stored transcript plus `User: `, the typed line, a newline, and `Assistant:`. `--chatml` uses `<|im_start|>user` and `<|im_start|>assistant` instead. `--plain` continues the stored transcript and then the typed line, with no tags.

### Query

A learned vector per generator level, shape `(levels, d_model)`. It is added to every position of that level's input. Level 0 would otherwise be all zeros.

### R_k

The reconstruction operator for level `k`. It repeats each chosen code across the token span `token_span` assigns to that code. `upsample_adjoint` is the matching gradient: sum the token gradients that came from the same code.

### Residual

`z - z_hat` after the coarser levels have been added. The next level quantizes a downsample of this residual, not a downsample of `z`.

### Straight-through estimator

The code index has no gradient. The decoder gradient with respect to `z_hat` is copied onto the encoder latent as if the quantizer were the identity. The codebook still receives its own gradient through the selected rows.

### z

The encoder output. Shape `(batch, seq_len, embed_dim)`. The codec builds it from the token embedding plus a learned absolute position, then the encoder trunk.

### z_hat

The sum of `R_k` over the levels used so far. The codec decoder reads it. The generator conditions on a downsample of it. Generation starts from zeros and adds one level at a time.
