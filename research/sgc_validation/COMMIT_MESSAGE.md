research(sgc): add 10-stage kernel-preserving validation bundle

Mechanism-only validation on the frozen-mixer / ridge-readout regime;
the SGC state transition s <- p*s + x (LTI, O(1) state) is untouched.

- FFT/IIR duality: isomorphic kernel generation, 9.56e-7 @ L=16384 (21x)
- Full mixer stream duality: step() vs forward() 8.0e-8 ~ 1.0e-7 on 5 configs
- Grouped readout + closed-form fusion: 3-seed paired CI all negative, 43/45 wins
- Capacity law K* = 1.59*S; 1200 paired samples falsify cheap expansion
- Numeric bound eps ~ u/sqrt(1-rho^2): spectral state must be fp32, input may be bf16
- purity_guard 11/11: no KV cache, no QKV/softmax pairwise scores, no RoPE/position table
- README ledger (32 claims), repo-page metadata check, 13-item arithmetic audit
- PREREG_REALTRAIN.md + judge_realtrain.py: P1-P5 judgement executable, no manual cherry-pick
- E44 structural tension (order-dependent freq eviction vs vectorized cummin) isolated by P5

Honest boundary: no end-to-end gradient training executed in this environment;
350m/1b/3b, 128k-budget and independent-paper-corpus results remain open.
