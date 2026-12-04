# Milestone 1 design

Goal: test whether the actual Evo 2 pretrained internal layers support transfer to ordinary human-language prediction. No other chatbot, external generator, DNA generation, or retrieval system.

Approach: a frozen backbone plus independent randomly initialized byte embedding and projection. This isolates the pretrained representation and limits optimizer memory. Alternatives: full vocabulary replacement with end-to-end training (too expensive for initial laptop experiment); DNA encoding of English (no learned language interface and misleading). A controlled comparison against random weights is essential to establish transfer and is not implemented in this milestone.

Verification: CPU tests with a small causal test double verify interface behavior; the real pretrained checkpoint must separately pass a GPU smoke test, prefix invariance check, nonfinite-gradient guard and held-out evaluation. Training and actual language ability remain unverified until measured.
