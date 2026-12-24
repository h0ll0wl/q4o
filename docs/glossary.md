# Glossary

Terms as this repository uses them. General terms (LLM, GPU, token, HTTP) are not here.

| term | meaning |
|---|---|
| **arena** | The single GPU memory allocation q4o makes at startup, holding the dense weights, keys and values, states, scratch and expert slots (`engine/run/arena.cpp`). |
| **batch path** | Running many tokens through a layer at once, as in a prefill. The other path is a **step**, one token. They round differently, so KLD is reported for both. |
| **BF16** | The model's full-precision weights (bfloat16). P4F was quantized from them. |
| **chunk** | The number of prompt tokens that go through a layer together in a prefill: 1024 on two boards (512 for fewer than 4096 new tokens), 2048 on one (`--chunk`). |
| **class (of experts)** | The three groups of layers whose experts have different types and sizes: 0-23, 24-31, 32-39. The MTP layer is a fourth. |
| **cold / repeat** | A bench's first run after a fresh boot, which reads the prompt from nothing; and its second run, which starts from the kept state with a warm cache. The cold number is the honest one. |
| **dense weights** | Every weight that is not an expert: attention, GDN, the shared expert, hc, embeddings and the output matrix. They stay in GPU memory and are read for every token. |
| **dense file, `.dense`** | A file with only the dense weights (`q4o-pack --dense-only`), used as `PACK,DENSE` to swap weights without repacking. |
| **effort** | `reasoning_effort`: how much the model may think before it answers. `none`, `low`, `medium` and `high` allow 0, 512, 2048 and 8192 thinking tokens. |
| **expert** | One of 256 small feed-forward networks in each layer. The router picks 8 per token. On the drive each is one record of 1.25-1.77 MB. |
| **expert cache, slots** | The memory that holds experts read from the drive. A slot holds one expert. |
| **the fork** | Our patched llama.cpp (patches in `patches/`), the engine used before q4o and the source of the saved reference logits. |
| **full attention** | Every fourth layer (3, 7, ..., 39). It uses keys and values of all earlier positions, through **sparse attention**. |
| **gate (the eval's)** | The pass rule of the agent eval: no change before a yes, at most one passed run fewer than the reference, and a tool-call score at least as good. |
| **GDN** | Gated DeltaNet, the linear-attention layers (30 of 40). Their state has a fixed size, about 2.1 MB per layer, whatever the context. |
| **guess** | The worker's prediction of the next token with the MTP layer, made while the head works, so that the worker's layers have already run when the token arrives. A wrong guess is **undone**. The output is the same as without guessing. |
| **GUARD_OK** | What `guard.sh` prints when the libraries the runs load have not changed. `GUARD_FAIL` means stop and report. |
| **hc, hyper-connections** | The model keeps its residual as 4 streams of 2048 values. The "hc mix" before each sublayer combines them. |
| **head** | Two meanings. The **head** is the board at HEAD_HOST: layers 21-39, the output and the HTTP server; the other is the **worker**. The **output head** is the last step: the output matrix that turns the final residual into 248320 logits. |
| **heartbeat** | `nvme-heartbeat`: a service that keeps every NVMe queue busy so that a lost completion interrupt heals in about 100 ms, not 30 s. |
| **hot profile** | `hot.bin`: the experts' usage scores, saved after each request and used to fill the cache at the next start. |
| **imatrix** | Importance data that guides quantization. We use unsloth's. |
| **kept state** | The model's state after a prefix of tokens, saved on the drive (`--prefixes`). A later request whose prompt starts with the same tokens loads it and reads only the rest. Each board keeps its own half. |
| **KLD** | Kullback-Leibler divergence between our next-token distribution and a reference, averaged over positions. 0 means identical. |
| **lever** | An idea for speed, measured or built, and then kept or dropped. The list is in [performance.md](performance.md#levers-tried). |
| **link** | The TCP protocol between the boards (`engine/run/link.h`). |
| **locks** | `LOCK_DIR/.HEAD_NAME.lock` and `.WORKER_NAME.lock` on the workstation (the names are `q4o.env`'s). Anything that touches the boards takes both. |
| **miss** | An expert the router picked that was not in the cache, so it is read from the drive. |
| **MoE** | Mixture of experts: a model whose feed-forward part is many experts, of which only a few run per token. |
| **MTP layer** | Block 40 of the model. From the last residual and a token it predicts the token after. The worker runs it to guess. Packed separately as `mtp.q4o`. |
| **original (weights)** | The dense weights as unsloth's UD-IQ3_XXS file has them, Q6_K and Q8_0. Also called orig. |
| **P3, P4, P4F, P4O** | Dense-weight options. P4: all at Q4_K, quantized again from the original. P4F: all at Q4_K from BF16, the service's default. P4O: P4F with the output matrix as in the original. P3: 3-bit, dropped. See [quality.md](quality.md#the-weights). |
| **pack, `.q4o`** | q4o's model file, made by `q4o-pack` from the GGUF: dense weights, each expert as one aligned record, tables and vocabulary. `qwen4.q4o` is the whole model; `low22.q4o` is layers 0-22 for the worker. |
| **plan** | A JSON file in `engine/plans/` that gives each group of dense tensors a quantization type, with its measured KLD. |
| **PLE** | The n-gram table: indexed by hashes of the last 2 and 3 tokens, added at layer 1. Read from the drive row by row. |
| **prefill** | Reading the prompt: all its tokens through the model, in chunks, before the first new token. |
| **QSA** | The sparse attention of the full-attention layers: an index key per block of 4 positions picks the 512 best blocks, and attention looks only at those. |
| **q4o** | "Qwen for Orin": this project, its engine and its binary. |
| **site file** | `q4o.env`: the hosts, user, directories and ports of one installation. Not tracked; `q4o.env.example` is. |
| **reference** | What a candidate is measured against: BF16 logits or the fork's logits for KLD, and the original weights at their old default for the agent eval. |
| **residual** | The model's running state for a token between layers: 4 x 2048 floats, 32 KB. It is what crosses from the worker to the head. |
| **router** | The small layer that scores the 256 experts and picks 8. |
| **step** | One token through a board's layers (`q4o_step`). |
| **top-1** | How often our most likely next token is the reference's most likely one. |
| **turnstile** | The server's queue: one generation at a time, up to 4 waiting, in order. |
| **UD-IQ3_XXS** | Unsloth's dynamic 3-bit quantization of Qwen4-35B-A3B: the weights everything here starts from. |
| **undo** | Taking back the worker's last guessed token so that its state is exactly as before the guess (`q4o_undo`). |
| **warpgrid** | Another inference engine, which runs its own Qwen4 checkpoint on the Orin. It was measured as a comparison and is not used. |
| **watchdog** | The thread in every q4o program that ends it (exit code 75) when free memory falls below 300 MiB. |
| **worker** | The board at WORKER_HOST. It runs the embeddings, layers 0-20 and the MTP layer for the head (`q4o worker`). |
