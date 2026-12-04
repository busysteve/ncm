# Architecture

A next-concept model has a codec and a generator. The codec turns a byte window into a stack of codes and can turn those codes back into bytes. The generator predicts the codes one level at a time. Levels do not attend to each other. One forward and one backward per level is the same parameter update as a single block-diagonal pass, because the shared weights simply accumulate.

## Codec step

```mermaid
sequenceDiagram
    participant Host
    participant Enc as Encoder
    participant Book as Codebook
    participant Dec as Decoder
    participant Loss as sequence_cross_entropy

    Host->>Enc: token embedding plus position embedding
    Enc-->>Host: latent z
    loop each level up to the cutoff
        Host->>Host: downsample the residual
        Host->>Host: nearest code
        Host->>Book: gather the chosen rows
        Book-->>Host: code vectors
        Host->>Host: repeat to length seq and add into z_hat
    end
    Host->>Dec: z_hat
    Dec->>Loss: token logits
    Loss-->>Dec: scaled token gradient
    Dec-->>Host: gradient of z_hat
    Host->>Book: upsample adjoint, then embedding scatter
    Host->>Enc: straight-through gradient plus commitment
```

`z_hat` starts at zero. Level `k` quantizes `z - z_hat` after that residual has been averaged down to `ell_k`. The reconstruction operator `R_k` repeats the chosen vector across the token span of each code. `code_at` and `token_span` are that map and its inverse. The adjoint of the repeat sums token gradients back onto the code, which is what the codebook backward uses.

Nested dropout picks the cutoff before the quantizer runs. The token loss and both squared-error terms see only that prefix. The straight-through estimator copies the decoder gradient onto the encoder latent. The commitment term pulls `z` toward `z_hat`. The codebook term pulls the selected rows toward `z`.

Independent host indexes share one thread pool when the loop is large: nearest-code rows, span averages, repeats, residual adds, and the generator query. Level order, microbatches, cutoff draws, and corruption draws stay on the caller with the `nn` context. The trunk holds one tape, so a level finishes its backward before the next level forwards.

## Generator level

```mermaid
sequenceDiagram
    participant Codec
    participant Host
    participant Trunk as Generator trunk
    participant Loss as sequence_cross_entropy

    Host->>Codec: encode clean codes
    loop coarse level to fine level
        Host->>Host: downsample z_hat and add the level query
        Host->>Trunk: one bidirectional forward
        Trunk->>Loss: code logits against the clean ids
        Loss-->>Trunk: gradient scaled by w_k times ell_k
        Trunk-->>Host: query gradient and block gradients
        Host->>Codec: add this level from the corrupted codes
    end
    Host->>Host: upload the summed query gradient
```

The conditioning vector for level 0 is the learned level query plus the per-position embedding (`pos_emb`, indexed by each code span's midpoint). Later levels also see the upsampled codes from the coarser books. Those conditioning ids are corrupted. The labels passed to the loss are the clean ids from `encode`. RoPE positions are the positions inside the current level, because each forward has length `ell_k` and the trunk does not keep a cache across levels. Each level has its own linear output head (`head.<level>`).

`sample` uses the same loop without a loss. Temperature 0 takes the argmax code. A positive temperature draws from the softmax, optionally restricted to the top scores. After the last level, `Codec::decode` adds `dec_pos` and argmaxes the bytes from `z_hat`.

## Prompted window

`complete` fills the same window with a prefix locked in place. The prompt bytes occupy the start of the window, and the tail is a pad the encoder can see. `encode_latent` produces the prompt latent `z_prompt`. At each level, a code whose token span ends at or before the prompt length re-quantizes `(z_prompt - z_hat)` against that level's codebook, keeping finer locked residuals consistent even if a coarser span crossing the prompt boundary was sampled. A code that also covers reply bytes is sampled, so the reply can start on a shared code. The decoder still reads the whole window. The reply is the suffix after the prompt.

## Minimum Bayes risk

`mbr_complete` draws several of those windows in a single batched pass (`complete_batch`) and keeps one. The scored text is the reply suffix, cut by `continuation` or `chatml_continuation`. The utility is `chrf`: character n-grams of order 1 through `min(6, max(|hyp|, |ref|))`, beta 2, with the candidate as the hypothesis. Each candidate's score is its mean utility against the other candidates. The highest mean wins, and a tie keeps the earlier draw. Kumbong et al. describe this pick in Appendix F.4. Temperature 0 draws one window, because every code is the argmax.
