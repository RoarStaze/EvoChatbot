# EvoChatbot

**Experimental, not a trained chatbot.** This project adapts a real pretrained Evo 2 genomic model to human-language generation without delegating responses to a conventional LLM.

## Design

UTF-8 bytes → newly initialized 258-token embedding (256 bytes + BOS/EOS) → frozen Evo 2 1B StripedHyena 2 backbone → newly initialized 258-token prediction head → human-readable text.

The first phase trains approximately 990,720 interface parameters; the pretrained internal layers remain frozen. The original nucleotide input/output are bypassed, not used to generate DNA. No base weights are redistributed. The model source is the unofficial [Aquiles-ai PyTorch port](https://huggingface.co/Aquiles-ai/Evo2-1B-Base) of the [official Evo 2](https://github.com/ArcInstitute/evo2) checkpoint. The loader resolves and records the upstream immutable revision. Review its custom Python code before explicitly allowing remote execution. The port is not independently validated here. No attention mask or KV cache is used; a prefix-invariance probe reports differences in full-sequence outputs. Regardless of the result, training and validation predict each target from its preceding bytes only, avoiding target/suffix exposure. Training samples one target per optimizer step; validation scores every eligible target. This is slower per supervised byte than parallel teacher forcing, and full-sequence numerical discrepancies remain unresolved. Single-example batches avoid padding. The original checkpoint may need several GB of VRAM; training can exceed 6 GB because input gradients still traverse all layers. CUDA compatibility and memory must be measured on the target machine.

## Windows (PowerShell, Python 3.11)

Install a CUDA-enabled PyTorch build appropriate for the NVIDIA driver using https://pytorch.org/get-started/locally/ before installing the remaining dependencies if necessary.

```powershell
git clone https://github.com/RoarStaze/EvoChatbot.git
cd EvoChatbot
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m unittest discover -s tests
& .\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

### First GPU smoke test

Review the upstream model code and only then authorize loading:

```powershell
& .\.venv\Scripts\python.exe run.py train --device cuda --allow-remote-code --train data/demo_train.jsonl --val data/demo_val.jsonl --context 64 --steps 2 --out artifacts/smoke.pt
```

The tiny demonstration dataset tests the actual forward/backward path; two steps cannot teach language. If CUDA runs out of memory, use a shorter context or a larger GPU. CPU is available but slow and RAM-intensive.

### Train on real text

Supply distinct UTF-8 JSONL files, one bounded example per line: `{"text":"A sample paragraph."}`. Use rights-cleared natural-language data, not biological sequences. Split long examples into records shorter than the chosen byte context. Validation must use separate documents; the loader rejects exact cross-split duplicate texts.

```powershell
& .\.venv\Scripts\python.exe run.py train --mode text --train data/train_text.jsonl --val data/val_text.jsonl --device cuda --allow-remote-code --context 128 --steps 1000 --out artifacts/text.pt
```

Then supply conversation JSONL with `{"prompt":"Question","response":"Answer"}`. Conversation training masks the prompt and learns response bytes plus EOS.

```powershell
& .\.venv\Scripts\python.exe run.py train --mode chat --init artifacts/text.pt --train data/train_chat.jsonl --val data/val_chat.jsonl --device cuda --allow-remote-code --context 128 --steps 1000 --out artifacts/chat.pt
& .\.venv\Scripts\python.exe run.py chat --checkpoint artifacts/chat.pt --device cuda --allow-remote-code
```

These step counts are examples, not a claim that they are sufficient. The checkpoint stores only the learned language interface and metadata, not optimizer state. Warm-start is not exact training resumption. Chat is single-turn and greedy, and it recomputes the prefix. Generated text may be meaningless. Do not use as a reliable assistant.

## Research milestones

1. Verify genuine checkpoint loading, finite gradients, device memory, causal behavior and saved adapter reload.
2. Compare held-out byte loss against an identically initialized random-backbone control, and then a trained-from-scratch baseline under matched data and compute. Exact duplicate checks are insufficient to prevent semantic contamination.
3. Measure learning curves on a much larger rights-cleared language corpus; test context lengths and staged adaptation.
4. Only if warranted, explore text-only parameter-efficient adaptation of internal layers and assess held-out conversation accuracy. No evidence of superior reasoning exists yet.

## References

- Official Evo 2 checkpoint: https://huggingface.co/arcinstitute/evo2_1b_base
- Original paper: https://doi.org/10.1038/s41586-026-10176-5
- Third-party PyTorch port source: https://github.com/Aquiles-ai/Evo2-transformers

Upstream model and code remain subject to their respective licenses and use terms.

## Milestone 3: bounded language pilot

The preparation script streams only a bounded prefix of the revision-pinned [TinyStories corpus](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0), using the official distinct training and validation text files. It records SHA-256 hashes and exact-deduplicates chunks; this does not establish semantic or story-level non-overlap. Short chunks, whitespace normalization and inserted BOS/EOS are pilot compromises, not ideal long-context training data. No corpus contents are committed. Review source license terms before redistribution.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py prepare_text.py --context 64 --train-records 1024 --val-records 8
& $py run.py train --mode text --device cuda --allow-remote-code --revision eafee7d7a2cd50b3908b39f8b1f9997c7e50d12c --train artifacts/corpus/train.jsonl --val artifacts/corpus/val.jsonl --context 64 --steps 1000 --out artifacts/text-pilot.pt
```

Start from a freshly initialized text interface, not the two-step chat smoke adapter. The prefix-only objective trains one supervised byte per optimizer update and evaluates every validation byte. The pilot uses eight validation records to limit runtime, not as an adequate benchmark. The saved text adapter is not yet conversation-trained. A matched random-backbone control, faster safe training and checkpoint/resume are subsequent tasks.

## Milestone 4: prefix batching and resumable training

Equal-length, independent prefixes allow multiple supervised targets in a GPU forward pass without padding or supplying any target's future suffix. A batch isolation probe must pass before multi-example training. Sampling is uniform over target positions marginally, with replacement within a length bucket. The optimizer sees the mean batch loss. This changes the sampling distribution relative to the original single-record sampler. CPU toy-model tests cover loss, gradient equivalence, isolation and validation coverage; real Evo 2 batch support, memory, and throughput must be verified locally. A failed probe requires batch size 1 rather than bypassing the check.

Start a new training run from the text-pilot adapter using `--init artifacts/text-pilot.pt --batch-size 4 --save-every 100`. Checkpoints contain optimizer and RNG state and are written atomically. After interruption, use `--resume <checkpoint>` instead of `--init`, with identical mode, context, learning rate, seed, batch size, device and dataset contents. `--steps` specifies the total desired optimizer steps, not additional steps. Resuming restores optimizer and sampling state but does not guarantee bitwise determinism across CUDA kernels or environments. If changing dataset or hyperparameters, use warm-start instead. Preserve your previous checkpoint in a separate output file. Final validation scores every eligible target; an intermediate checkpoint can have null final loss. No trained chatbot is claimed.

## Milestone 5: conversational pilot

Run `python chat_pilot.py prepare` to generate an authored synthetic curriculum (402 train, 50 validation, 48 reserved test prompts). Copy words and unordered addition pairs are split by group; greetings test held-out paraphrases. This is a narrow controlled test, not general English chat data. No other model generates responses. Use `--mode chat --init artifacts/text-v2.pt --context 64 --batch-size 4 --lr 0.0003 --steps 2000 --save-every 100 --train artifacts/chat-corpus/train.jsonl --val artifacts/chat-corpus/val.jsonl --out artifacts/chat-v1.pt` with the existing training runner. Preserve the text checkpoint. Evaluate generated answers on validation using `python chat_pilot.py evaluate --data artifacts/chat-corpus/val.jsonl --checkpoint artifacts/chat-v1.pt --out artifacts/chat-val.json --device cuda --allow-remote-code`. Use the same command with the text adapter to obtain a pre-chat baseline. Reserve test.jsonl until the candidate is fixed; do not tune repeatedly on it. Exact and case/whitespace-normalized match are reported separately by task, with all predictions saved. The checkpoint must fit the prompt and reference with room for EOS. Training and generation on the real model remain to be tested. A matched random-backbone control is still required to establish transfer from genomic pretraining.

## Milestone 6: internal adaptation experiment

The M5 interface-only run reached 0/50 exact and normalized validation answers despite a lower teacher-forced loss. Try an internal LoRA challenger, initially rank 8, alpha 16, final 4 Evo 2 layers, targeting existing mixer and MLP linear projections. The original weight tensors remain frozen; the adapters start with zero output deltas. The new checkpoint stores LoRA configuration and learned weights and automatically restores them for chat/evaluation/resume. Older interface-only checkpoints remain loadable. Prefix-only training is unchanged. Start from the same text-v2 checkpoint as the M5 run for a controlled comparison; do not warm-start from chat-v1 for this comparison. Use the identical curriculum, 2,000 updates, batch size 4, learning rate 0.0003 and default seed, adding `--lora-rank 8 --lora-layers 4 --lora-alpha 16 --out artifacts/chat-lora-v1.pt`. Evaluate the same validation file and compare actual generated answers by task. Reserve test.jsonl. The CPU tests use a tiny stand-in backbone; actual Evo 2 CUDA compatibility, VRAM, checkpoint integration and conversational gains need local verification. LoRA is an architectural hypothesis, not a proven remedy; no claim that genomic pretraining is advantageous.

## Milestone 7: stronger language pretraining and statistical controls

M6 generated 3/50 exact validation answers versus 0/50 for M5, but increased validation NLL from 2.973934 to 3.210463. Neither is a reliable chatbot. Preserve both. Return to the text-v2 adapter and pretrain rank-8, alpha-16 LoRA in the last four layers on a larger TinyStories corpus before more chat training. Suggested bounded experiment: prepare_text.py --out artifacts/corpus-v3 --context 64 --train-records 16384 --val-records 128; run.py train --mode text --device cuda --allow-remote-code --init artifacts/text-v2.pt --train artifacts/corpus-v3/train.jsonl --val artifacts/corpus-v3/val.jsonl --context 64 --batch-size 4 --lora-rank 8 --lora-layers 4 --lora-alpha 16 --lr 0.0003 --steps 8000 --save-every 100 --out artifacts/text-lora-v3.pt. This samples 32,000 targets (with replacement), not a full corpus epoch. Use language_baseline.py --train artifacts/corpus-v3/train.jsonl --val artifacts/corpus-v3/val.jsonl --context 64 --checkpoint artifacts/text-lora-v3.pt --out artifacts/language-v3-report.json to compare stored held-out NLL against smoothed train-only unigram, bigram and trigram controls on the same byte/EOS targets. The statistical baselines see all training records and are not compute-matched neural controls. They never generate chatbot responses. Dataset hashes must match. A randomly initialized Evo 2 control remains necessary to establish whether genomic pretraining is useful. The validation set is for development, not final testing; the chat test split remains reserved. Four new CPU tests were run locally; existing full suite and actual new GPU experiment require local verification.

## Milestone 8: causality and throughput audit

M7 reached NLL 2.043968 (byte perplexity 7.7212), better than the bigram control but worse than the trigram control on the same validation corpus. Full-sequence prefix invariance still fails. Do not enable parallel teacher forcing based on a looser tolerance. Run `python causal_audit.py --checkpoint artifacts/text-lora-v3.pt --data artifacts/corpus-v3/train.jsonl --device cuda --allow-remote-code --batch-sizes 4 8 16 --steps 20 --out artifacts/causal-audit-v3.json`. The diagnostic compares unchanged-prefix logits under a changed suffix and under suffix removal, prefix embedding gradients, trainable parameter gradients and maximum absolute future-embedding gradient for nine probes on training records. It benchmarks existing equal-length prefix batches with backward gradients but no optimizer steps or weight changes. Timings include numerical checks, and peak memory excludes optimizer states, so a successful benchmark is not a training-memory guarantee. The thresholds are diagnostic, not proof of causality; even all passing probes do not enable full-sequence training. The original discrepancy's root cause is unresolved. Four new local CPU tests and 29 tests in the assembled local suite passed; real GPU diagnostics still need verification. Preserve the checkpoint and reserved chat test set.

## Milestone 9: target coverage and precision comparison

M8's BF16 audit failed all nine probes, with a maximum future-embedding gradient of 2.2910535e-7. The small gradient is consistent with numerical error but does not prove it. Keep prefix-only training. An optional precision audit uses `causal_audit.py --checkpoint artifacts/text-lora-v3.pt --data artifacts/corpus-v3/train.jsonl --device cuda --allow-remote-code --backbone-fp32 --batch-sizes 1 --steps 1 --out artifacts/causal-audit-fp32.json`. This casts stored weights to FP32 before device transfer and disables TF32; it cannot recover precision lost in the original checkpoint and may exceed GPU memory. CPU fallback is available but slower. The audit never enables parallel training.

The new opt-in `--sampling epoch` mode shuffles equal-length target buckets and the batch schedule deterministically per epoch. Each eligible target occurs exactly once in a complete epoch, including smaller last batches. Reported target counts are exact for this run. Resume with the same sampling flag, seed, batch size, dataset, context and optimizer configuration; old random-sampler checkpoints retain their original default. Start a new run using `--init artifacts/text-lora-v3.pt --sampling epoch --batch-size 8 --steps 12500 --lr 0.0002 --save-every 200 --out artifacts/text-lora-v4.pt` and the existing corpus-v3 train/val files with context 64. This is a bounded approximately 100,000-target experiment, not yet a million-target run. Retain the previous checkpoint. Compare both using language_baseline.py and matching data hashes. M8 measured 78.94 targets/s for batch 8 and 83.66 for batch 16, but the latter reserved much more memory; the benchmark excluded optimizer updates. Three sampler tests and the assembled 32-test CPU module suite passed. New runner integration and actual FP32/GPU execution require local verification. No claim of solved causality or improved language accuracy.
