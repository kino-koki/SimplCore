# Where the Bits Must Live

## An Input-Side Information Bound for Fixed-State Sequence Models, with an Independent Falsification Ledger

> **Reconstructed submission draft.** This file is a complete rewrite of the
> manuscript currently shipped as `simplcore.pdf` / `paper_fulltext.txt`.
> It changes no measurement, invents no number, and withdraws no result that
> has not already been withdrawn. What it changes is the *contract between
> claims and evidence*: every statement below carries an evidence grade and a
> falsification condition.
>
> Status: **technically complete on its stated question; not a best-paper
> result, and not submitted as one.** See §1.3 and the companion document
> `ICML2026_评审自评与补齐清单.md`.

---

## Abstract

Fixed-state attention-free sequence models compress a prefix into a
constant-size summary. We ask which information is *absent from the input
itself*, and therefore unrecoverable by any deterministic decoder regardless
of depth, state order, or kernel retuning. For exact $H$-hop content
retrieval we prove a tight, distribution-free, depth-free bound: any decoder
supplied with fewer than $B \ge \log_2 |\mathcal{A}(v)|$ input-side bits beyond
a flat symbol alphabet must fail on some fibre, where $\mathcal{A}(v)$ is the
set of answers compatible with the flat projection $v$ (Theorem A). We show
where those bits may live — an explicit tag, an alphabet partition, or a
role-carrying symbol id — and prove that the bit/depth frontier is a right
angle: within the duality-preserving LTI class, extra layers cannot
manufacture missing input bits. Two structural bounds (order-2 state for one
hop; exactly $H$ static-LTI layers for $H$ hops under last-layer read-out)
are attained by a single Toeplitz, $O(1)$-state construction, and the layer
bound survives 1500-step end-to-end training from random initialisation on
five of five seeds (paired difference $+0.8191$, 95% CI
$[+0.8008, +0.8375]$).

We then do something less common: we report a **26-round independent
falsification ledger** (R14–R41) in which the architecture was repeatedly
given the chance to beat a matched attention baseline on language modelling,
and repeatedly failed to do so. All-axis strict domination is *ill-posed* on
this evidence, not merely unproven. The constructive resolution is a system-
layer on-demand channel with a provable zero-false-answer contract (Theorem
L) that costs the LM forward pass zero MAC, zero parameters, and zero
resident state; its trigger is learnable only when true and false requests
are separable in content similarity. Three false wins in R40 and four in R41
are voided and retained in the record.

We make **no** language-modelling, perplexity, throughput, equivalence,
superiority, or state-of-the-art claim. An earlier attention-parity statement
is withdrawn (W12), as is a trained variant of the layer bound (W13).

---

## 1  Introduction

### 1.1  The question

Prior work established that fixed-state models are weak at associative recall
[1–3]. That is an empirical observation about *capacity*. The question here
is different and prior to it: when key and value symbols share one alphabet,
the same visible sequence is compatible with several binding graphs that
demand different answers. A decoder seeing only the flat projection must
guess — not because its state is too small, but because the distinguishing
information was never in the input.

This distinction is the paper's whole point. If the deficit is on the input
side, then enlarging the state, stacking layers, increasing state order, and
retuning the kernel are all *the wrong interventions*. Theorem A makes that
precise: within the class of deterministic decoders, the bound is
distribution-free and depth-free.

### 1.2  Contributions, graded

We grade every claim. A paper whose strongest claims are negative should say
so with the same precision as its positive ones.

| ID | Claim | Grade | Evidence anchor |
|---|---|---|---|
| C1 | $B \ge \log_2|\mathcal{A}(v)|$ for any deterministic decoder; tight on the binary-chain witness | **PROVEN** | §3, App. A.1–A.3, exhaustive per-fibre enumeration |
| C2 | Order-2 state for one hop; exactly $H$ static-LTI layers for $H$ hops under last-layer read-out; both attained by one Toeplitz construction | **PROVEN (constructive)** | §4, App. A.4 |
| C3 | Layer bound survives 1500-step training from random init, 5 seeds, paired CI | **PROVEN (empirical, synthetic)** | §5, Table 15/22/33 |
| C4 | Bit/depth frontier is a right angle inside class $\mathcal{M}$ | **PROVEN (conditional on the static-LTI/duality premises)** | §3.1, A(c) |
| C5 | Length-extrapolation gain over a matched attention baseline | **CONDITIONAL — vanishes under length curriculum** ($-0.725 \to +0.002$) | §6.2, R16–R22 ledger |
| C6 | All-axis strict domination of attention | **ILL-POSED / NOT PROVEN** (R14, R26) | §6.1, §8 |
| C7 | Exact long-range recall in the LM backbone | **NEGATIVE** (R40: 36/36 `EXACT_RECALL=False`) | §6.4 |
| C8 | Learnable retrieval trigger under natural request distributions | **PARTIAL, NOT LEARNED** (precision 0.7692) | §7.2, R41 |
| C9 | Zero-false-answer on-demand channel at zero LM-forward cost | **PROVEN (constructive)** | §7, Theorem L, R41 |
| C10 | Language modelling, perplexity, throughput, equivalence, SOTA | **NOT CLAIMED / NOT MEASURED** | §8 |

### 1.3  What would make this a best-paper result — and why it is not one

ICML 2026 Outstanding Papers were selected from 53 candidates → a 22-paper
shortlist → an 11-member committee, on four explicit criteria:
*strong-accept quality*, *nontrivial longevity potential*, *interest beyond a
niche subcommunity*, and *topic diversity* (ICML 2026 Program Chairs,
"Announcing the ICML 2026 Awards", 2026-07-05). The two winning papers each
resolved a long-standing open theoretical question with an improvement that
was exponential rather than incremental, and each altered how a broad
community thinks about a widely studied object.

This manuscript is strong on the first criterion and weak on the second and
third. Its contribution is a tight bound on a deliberately narrow task
($n_{\text{pairs}}=4$, $V_K=32$, one external query, adjacent binding
emission, last-layer read-out) chosen precisely because $\mathcal{A}(v)$ can
be enumerated exactly. That narrowness is what makes the bound *tight and
falsifiable*; it is also what caps its reach. Distribution-freeness of
Theorem A(b) does transfer to MQAR-style protocols, but tightness on any
standard protocol is **not established** here (§9.1).

We state this in the introduction rather than in a footnote because a
reviewer will find it anyway. The defensible position is: *this is a
technically sound information-bound paper with an unusually complete public
falsification record*. It is not a new paradigm, not an architecture paper,
and not a best-paper candidate. No amount of rewriting changes that; only
measurements do. §10 and the companion document give the executable list.

---

## 2  Setup, Notation, and the Class $\mathcal{M}$

Let $v = (v_1,\dots,v_L)$ be the visible flat symbol sequence. Let
$\pi$ be the projection that discards role information, and let

$$\mathcal{A}(v) = \{a : a \text{ is compatible with } \pi(v)\}, \qquad
B = \sum_t \log_2 |\pi^{-1}(v_t)|.$$

$B$ is the **input-side information budget**: bits carried by annotation,
alphabet partition, or role-bearing symbol ids beyond the flat alphabet.
The alphabet partition folds the mandatory bit into the symbol id — it is
*annotation-free*, not *bit-free* (W11 corrected this distinction).

Class $\mathcal{M}$ consists of deterministic decoders whose sequence mixing
is a static, time-invariant (LTI) linear operator with a fixed-size state and
a last-layer read-out. Within $\mathcal{M}$, the Toeplitz structure is
equivalent to time-invariance for the full second-order family with
$c_t \ne 0$ (P1/P6, namespace per `claim_registry.md`). The $\rho = 1$
single-pole case is isomorphic to linear attention (P4); we keep $\rho < 1$
decay, which is outside that isomorphism.

**Namespace discipline.** A1–A5 are *only* Theorem A's premises; P1–P8 are
supporting propositions; L1–L3 are lemmas; H1–H7 are Construction C's
structural premises (H6 is the unique layer interface); W1–W15 are
withdrawal records; R1–R4 are the four core results. There is no Theorem B:
Result 2 is a two-part structural result, not a second theorem. Appendix
statements do not introduce new theorems.

---

## 3  Theorem A (Result 1)

**Theorem A.** Under A1–A5, exact $H$-hop content retrieval by any
deterministic fixed-state decoder requires
$B \ge \log_2 |\mathcal{A}(v)|$ input-side bits. Specifically:

- **(a,b)** Per-fibre accuracy is at most $1/|\mathcal{A}(v)|$ when
  $B < \log_2|\mathcal{A}(v)|$; the bound is distribution-free and
  depth-free — no amount of depth, state order, or kernel retuning inside
  $\mathcal{M}$ manufactures the missing bits.
- **(c)** The deficit has a location *within* class $\mathcal{M}$: the whole
  computation is a function of the flat projection.
- **(d,e,f)** Three equivalent carriers (explicit tag / alphabet partition /
  role-bearing id) each supply one bit per ambiguous token; the
  bit–depth frontier is a right angle; the $H_L > H$ overshoot is attributed
  to last-layer read-out, not to the static kernel family.

*Proof intuition (3 lines).* Fix a fibre $v$ with $|\mathcal{A}(v)| \ge 2$.
Any decoder in $\mathcal{M}$ computes a deterministic function of $\pi(v)$
and its fixed state. Two distinct compatible answers share that entire
input, so the decoder's output is identical on both, and it must be wrong on
at least one. Supplying $\log_2|\mathcal{A}(v)|$ bits selects the fibre, and
the binary-chain witness attains equality; therefore the bound is tight.
Full proofs: Appendix A.1–A.3.

**Scope.** Distinct keys, adjacent binding emission, one external query,
last-layer read-out, deterministic decoder. Multi-query chains and
stop/select mechanisms are outside Result 2. The state-order bound (P5)
requires $d$ mutually orthogonal candidate successors per hop; at branching
factor 2 it degenerates to $2^{H+1}$ — stated, not hidden.

**Falsification condition.** Any construction attaining exact $H$-hop
retrieval with $B < \log_2|\mathcal{A}|$ falsifies the bound at a precisely
identifiable place (§4.11).

---

## 4  Two Tight Structural Bounds and Construction C (Results 2–3)

**Result 2** (two parts, jointly attained by one construction): the minimum
tensor state order for one hop is exactly 2; exact $H$-hop retrieval under
last-layer read-out requires exactly $H$ static-LTI layers.

**Result 3 (Construction C):** a static-LTI, order-2, contraction read-out
layer performing content addressing. It is a constructive counterexample to
the earlier claim that content addressing and FFT/IIR duality are mutually
exclusive. The H6 interface is the codebook's fixed value-to-key swap, not a
learned matrix.

Conservation on the final post-evolution state: Toeplitz deviation 0,
FFT$\leftrightarrow$IIR agreement to machine precision ($5.3\times10^{-15}$
in the independent reproduction, $7.1\times10^{-15}$ in v9–v11), strict
causality, and a state whose size is independent of $L$ and of the number of
bindings. These are theorems and measurements about an exactly defined
finite synthetic process — not a claim about language modelling or general
self-improvement.

Relation to linear attention is stated precisely: P4 records the $\rho=1$
single-pole isomorphism; Result 2 keeps $\rho<1$ decay. We do not claim to
be the first to observe that static convolutions struggle with recall, nor
that LTI systems require time-invariance.

---

## 5  Empirical E (Result 4)

From random initialisation of the remaining weights, $H=2$ with two layers
reaches $1.0000 \pm 0.0000$ by step 150 on five of five seeds, while one
layer stays at $0.1809 \pm 0.0219$; paired difference $+0.8191$, 95% CI
$[+0.8008, +0.8375]$ at 1500 steps. The five-seed paired statistics,
per-seed raw curves, complete ablation ledger, and numeric-provenance audit
are in §4.9, §4.7, §4.8 and Appendices F, I, J.

On an exactly defined finite consolidation process, zero-order codebook
registration improves retrieval monotonically, with predicted cover time
129.87 rounds against measured 130.00 over five seeds. SE4 caps the
information entering the state at $T w \log_2(V_K)$ bits, independent of
context length and bank capacity: long context buys inference-time
retrieval, not a faster learning rate.

### 5.1  Withdrawals, kept in the record

| ID | Withdrawn | Reason |
|---|---|---|
| W12 | Attention-parity statement ($1.0000$ vs historical $0.9987$, Fisher $p=0.4998$) | Same-run audit did not reproduce; the stored baseline was not a matched run. This is a reproduction-failure record, **not** a performance result in either direction. |
| W13 | "Layer bound survives end-to-end training" (v6.2 form) | Asymmetric comparison; corrected run reverses it ($tsc\_h2 = 0.3625$ vs $attn\_x2 = 0.9543$, paired $-0.5918$). The analytic constructive bound stands; only the trained side-evidence was withdrawn. |
| W11 | "Exactly 1 bit/token is necessary and sufficient" | Conflicts with Theorem A(b); 1 bit/token is a **sufficient carrier**; the total budget $B \ge \log_2|\mathcal{A}|$ is what is necessary. |

The sharpest sentence from that audit is retained verbatim: *zero-training
analytic witnesses hold for both mechanism classes ⇒ the function classes
coincide on this synthetic task ⇒ the training gap is optimisation /
inductive bias, not expressiveness.* It can be read neither as "TSC loses to
attention" nor as "TSC wins".

---

## 6  Independent Falsification Ledger (R14–R41)

This section is new in the reconstruction. It consolidates 26 rounds of
third-party, CPU-only, NumPy-fp64 independent reproduction into a single
claim–evidence table. Its purpose is not to add results; it is to make the
**negative boundary** as load-bearing as the theorem.

### 6.1  All-axis domination is ill-posed, not merely unproven

R14 and R26 established that no configuration strictly dominates a matched
attention baseline across all axes simultaneously. The honest aggregate is
`ALL_AXES_STRICT_DOMINATION = ILL_POSED`, not `False`: wins on the cost /
feasibility / purity / reproducibility axes and losses or ties on the quality
axis are incommensurable without a stated utility function. Any sentence of
the form "SGC beats attention" is therefore excluded from this manuscript.

### 6.2  Quality axis: parity under curriculum, collapse under longer training

| Round | Finding | Verdict |
|---|---|---|
| R16–R22 | Length extrapolation $-0.46 \sim -0.76$ bpc on 8 checkpoints × 3 seeds **when the attention baseline has no length curriculum**; with curriculum on both arms $-0.725 \to +0.002$ | Gain is a **baseline-artifact**, not an architectural advantage |
| R23–R28 | `MECHANICAL_COMPLETE=False`, `HONEST_COMPLETE=False`, `COMPLETE_BEYOND=False`; steady parity A1 $+0.0029$ / A3 $+0.0012$ bpc @6000 steps (3-seed window of 3) | A $2\times$ training-step opponent fails; **all** A2 gains come from the L768/L1536 collapse region ($+1.2 \sim +7.7$ bpc degradation vs L48) |
| R26 | Multi-layer stacking with input-dependent gates produces input-dependent effective interactions **without touching the static Toeplitz kernel** | The definitional boundary now requires giving up one of {static kernel, $O(1)$ state, purity}; early "single-layer implies input-independent" claim withdrawn |

Cost / feasibility / purity / reproducibility axes remain achieved across the
ledger: CI 13/13, gradcheck $\sim5\times10^{-10}$, deterministic reruns,
constant state. Every purity gate uses real calls into the repository's
`simplcore/core/arch/purity.py` with negative variants, not string matching.

### 6.3  Minimal sufficient architecture (R34–R39)

R34 collapsed the parallel-channel redundancy of R29: USR reparameterisation
(13 → 6 parameters, one operator, one read-out), two voided claims
(telescoping-cancelled chain edges, $T_{\text{spec}}$-irrelevant labels),
CHM resident-as-overhead confirmed by LM ablation ($\beta$ learns negative),
giving a pure-SGC 4-parameter main path with CHM on-demand activation —
$1.595\times$ cheaper, `SGC_DOMINANCE = 1.0`. R35 closed the initialisation-
scale sensitivity with **Theorem K** (translation equivariance: 7 scales ×
3 seeds bit-identical training trajectories), 12-seed paired significance
11/12, $p = 0.00317$, bootstrap CI upper $-0.0161$, and **downgraded R34's
3/3 to a non-significant 9/12 small-sample observation**. R39 then returned
a clean negative: on 240 KB of character-level Shakespeare, a single frozen
scale `make_basis(16, 1)` is optimal; layer-wise scale specialisation and
weight tying both lose; long scales do not win even in far buckets.

### 6.4  R40: the conditional boundary of that negative result

On a deterministic long-range delayed-copy task
$[\text{payload}(8)] + [\text{filler}(K-8)] + [\text{payload}(8)]$ with
chance $\log_2 29 = 4.858$ bpc, a frozen-$E$ + `make_basis(16,d)` + closed-
form ridge readout was swept over $K \in \{16,32,64,128\}$ and nine $d$.
Long scales do carry a **measurable, monotone** signal (best acc 0.124 at
$K=16$), and the first $d$ exceeding chance grows with $K$. But **36/36
configurations have `EXACT_RECALL = False`**, and the gain decays to 0.048
at $K=128$. R39's negative result is therefore conditional at the signal
layer and **unchanged at the capability layer**.

**Theorem J (analytic, necessary not sufficient).** $\rho_{\max}=e^{-1/d}$
and the static kernel envelope at lag $K$ is $\rho^K$, so requiring
relative amplitude $\ge \varepsilon$ gives $d \ge K/|\ln\varepsilon|$
($1.4427K$ at $\varepsilon=1/2$). All measured $d^*$ respect the bound; the
bound guarantees amplitude, not decodability from an $O(1)$ state.

**Three false wins, voided:** (D1) full-sequence-loss training evaluated on
echo positions is a target mismatch — the apparent $\Delta<0$ is only the
opponent doing worse, with echo bpc above chance ⇒ `NOT_LEARNED`; (D2)
echo-only training collapses both arms numerically (attention ≈ 36.5 bpc),
so $\Delta \approx -30$ bpc is a divergence gap, not capability; (D3)
labelling acc 0.055 as "LEARNED" is too loose — adding the
`EXACT_RECALL ≥ 0.90` tier makes every cell false. The **chance guard** is
what caught all three.

### 6.5  What the ledger establishes

`R39_NEGATIVE_PARTIALLY_CONDITIONAL = True`,
`LONG_SCALE_SIGNAL_REAL = True`,
`EXACT_LONG_RANGE_RECALL_IN_LM_BACKBONE = False`,
`GENERAL_QUALITY_SUPERIORITY_PROVEN = False`. Across all nine $d$ values the
only change is one argument to a repository function: parameters 4570, state
1024 B, MAC 528,384, FFT↔IIR $<10^{-10}$, causality 0.0, purity PURE, zero
learnable dictionary parameters, zero external modules.

---

## 7  The On-Demand Channel (R41): Formal Complementarity

Because the LM backbone cannot do exact long-range recall, the only
reachable route is a **system-layer** channel. R35's `OnDemandCHM` was a
caller-supplied switch plus a repetition-rate prescreen, with an explicit
self-note that an AUC of 1.0 does not mean the model learned *when* to
retrieve. R41 replaces the narrative with four non-overlapping contracts:

| Component | Responsibility | LM-forward cost |
|---|---|---|
| SGC backbone | $O(1)$ hot state, LM prediction | unchanged (logits dev 0.0 with channel on/off) |
| Trigger (5 parameters) | strictly causal features → *when* to retrieve | 0 MAC / 0 params / 0 state |
| Cold store | host $O(N)$ exact key→value → *what* to retrieve | 0 (HBM hot pointer 16 B, independent of $L,N$) |
| Abstention | no request / no candidate / ambiguous → $-1$ | 0 |

**Theorem L (constructive zero false answers).** Write blocks are gated by a
dedicated `WR` marker, so a request block is never mis-registered as a key;
generation constrains the noisy query $q$ to differ from every registered
key, hence $\max_k \mathrm{sim}(q,k)=1$ and the maximisers contain the true
key. Lookup returns only when the maximiser set's value set has cardinality
exactly one; since the true value is in that set, any returned value is
correct. Otherwise it abstains. `FALSE_ANSWER_RATE_ON_TRUE ≡ 0` is therefore
structural — independent of $L$, $N$, and threshold. 200-window audit:
$q \in \mathcal{K}$ violations 0, pseudo-registrations 0.

**Results (L=256, threshold chosen on tune only, all requests counted with
abstention/wrong as errors):** acc 0.6917, **0 wrong answers**, abstention
0.308; pure $O(1)$ spectral backbone control acc 0.0444 vs chance 0.0345
(`above_chance=False`), a $\sim 20\times$ lift. The shortfall from 1.0 is
`AMBIGUOUS` abstention (keys sharing a token), not retrieval error. Zero
false answers hold at $L \in \{128, 256, 1024, 4096\}$ with no systematic
decay (accs 0.675 / 0.6917 / 0.575 / 0.675; non-monotone, slope
$+0.0016$ per 1k tokens).

**Trigger boundary — R35's gap is bounded, not closed.** Under a natural
request distribution, a false marker's $q$ occasionally shares a token with
a true key ⇒ precision 0.7692 ⇒ `PARTIAL_NOT_LEARNED`. Only when true and
false requests are separable in content similarity does precision reach
1.0000 ⇒ `LEARNABLE_UNDER_SEPARABLE_SUPPORT`. "The model learned when to
retrieve" is a support-conditional proposition, not an unconditional one.

**Three ablations fall on three different metrics:** removing the cold store
drives acc → 0; removing the gate drives filler false-activation rate
$0.000 \to 1.000$; removing abstention *raises* acc to 0.8500 but introduces
**18 wrong answers** — voided as `DEPRECATED_ACC_HIGHER_BUT_UNSAFE`. A fourth
voided probe (filler positions missing from the evaluation) is also retained.
The system contract is: prefer abstention to guessing.

**State-accounting correction.** R40 reported 64 state reals; the correct
count for $2$ layers $\times 2M$ complex values is $4\cdot L\cdot M = 128$.
One $(k,v)$ pair needs $\log_2(28^2\cdot 29)=14.47$ bits, so a conservative
1 bit/real budget gives critical $N=9$. This is a capacity *magnitude*, not
an impossibility theorem; R14/Shannon remains the hard basis, and we do not
present this as a theorem.

---

## 8  What This Does NOT Establish

- **No parity, equivalence, superiority or inferiority claim.** W12 withdrew
  parity; the same-run audit did not reproduce the stored baseline.
- **No architecture comparison.** §4.6 supplies same-condition toy mechanism
  references for a reproduction audit, not full reproductions of GLA,
  DeltaNet, Mamba-2 or Transformer, and no performance ranking.
- **No all-axis domination.** R14/R26: ill-posed, not merely unproven (§6.1).
- **No language modelling.** No $\ge 10$ M-token equal-compute run, no val
  perplexity, no generation readability, no measured throughput comparison.
- **No exact long-range recall in the LM backbone.** R40: 36/36 negative.
- **No unconditional learned retrieval trigger.** R41: support-conditional.
- **Not a new paradigm.** P4 states the $\rho=1$ single-pole isomorphism with
  linear attention; the contribution is a tight joint characterisation under
  static kernels.
- **Role necessity is conditional.** With no role bit, the tight alternating
  layout gives 0.8621 while a gapped layout gives 0.9609 (zero fillers
  suppress the spurious peak, L1). Under the codebook partition neither a tag
  nor a position rule is needed. One bit per token is sufficient, not
  information-theoretically minimal.
- **Overshoot is not an architectural law.** Theorem A(f) attributes
  $H_L > H$ to last-layer read-out, not to the static kernel family.
- **Self-evolution is bounded** by SE4; long context buys inference-time
  retrieval, not a faster learning rate.
- **The on-demand channel is a system layer**, not an LM-backbone quality
  result. Its zero-false-answer contract is a property of the generation
  constraints and lookup rule, not of learned representations.

---

## 9  Related Work, Placed Precisely

Zoology [1], *Repeat After Me* [2], and *Illusion of State* [3] established
that fixed-state models struggle with associative recall. S5 [4] gave the
LTI duality and the requirement of time-invariant coefficients; Mamba [5]
observed that selectivity breaks the convolution view; linear attention [6]
and its gated / delta-rule variants [7,8] use outer-product states. We claim
neither priority on the empirical weakness nor on time-invariance.

Our increment is: the exact algebraic bound $B \ge \log_2|\mathcal{A}|$, its
per-fibre accuracy statement, the tight binary-chain witness, the joint
layer/state characterisation under a strictly static kernel, and — new in
this reconstruction — a public 26-round falsification ledger that converts
"we tried and it did not generalise" into citable, machine-checked evidence.

### 9.1  Relation to MQAR and associative-recall protocols

MQAR / Zoology / induction-head tasks measure recall under large vocabulary,
multiple queries, and non-adjacent bindings, summarised over a distribution
of sequences. Our task is deliberately narrower ($n_{\text{pairs}}=4$,
$V_K=32$, one external query, adjacent binding emission, single last-layer
read-out) because it admits an exactly enumerable $\mathcal{A}(v)$, which is
what makes the bound tight and falsifiable. The 0.9512 five-seed trained
accuracy on $H=2$ is **not comparable** to an MQAR score. What transfers is
Theorem A(b): any flat projection leaving $|\mathcal{A}(v)|$ compatible
answers needs $\ge \log_2|\mathcal{A}(v)|$ input-side bits regardless of
vocabulary. Establishing tightness on a standard MQAR protocol would require
enumerating $\mathcal{A}(v)$ there; we did not and do not claim it.

---

## 10  Limitations, Falsifiable Predictions, and Reproducibility

**Assumptions.** Distinct keys, adjacent binding emission, external query,
last-layer read-out, deterministic decoder. Finite-precision analytic
results cover $L \le 128$; the long-decay frontier at $L=2049$ is a separate
measurement. P5's state-order bound is conditional on $d$ mutually
orthogonal candidate successors per hop ($2^{H+1}$ degeneracy at $d=2$).

**Falsifiable predictions.** (i) Any construction attaining exact $H$-hop
retrieval with $B < \log_2|\mathcal{A}|$ falsifies Theorem A at an
identifiable place. (ii) Any configuration with strict domination across
*all* axes under a declared utility function would falsify the R14/R26
characterisation. (iii) Any $K$-lag exact-recall result with
`EXACT_RECALL ≥ 0.90` in the pure $O(1)$ backbone would falsify R40's
capability-layer conclusion. (iv) Any returned non-abstain value from
Theorem L's channel that is wrong falsifies the generation constraints or
the WR gating.

**Reproducibility.** All experiments are CPU-only NumPy fp64; no torch/GPU/
network in the measurement path. Every round ships a preregistered protocol,
a frozen results JSON, a manifest with SHA-256 per file, an isolation probe
run from an external cwd, and negative variants for each purity gate. The
two-process strict-isolation comparison is bit-identical. No credential,
absolute sandbox path, or repository-identity string appears in any shipped
artifact. The measurement code and all 26 result ledgers are append-only and
publicly versioned.

**Open, and not fixable by rewriting** (see companion document for the
executable list): $\ge 10$ M-token equal-compute LM experiment; val
perplexity; generation readability; measured throughput against a converged
strong baseline; $\ge 5$-seed paired CIs on MQAR / GLA / DeltaNet / Mamba-2
/ 2-layer Transformer under one protocol; RULER / Needle-in-Haystack at
4K→1M→10M; learnable codebook; longer keys to reduce `AMBIGUOUS`
abstention; HIP/CUDA backend and hardware cycles; third-party execution.

---

## 11  Conclusion

Exact retrieval needs information that a flat symbol sequence does not
contain. We proved a tight lower bound on that information, located where
the bits may live within the duality-preserving LTI class, and showed that
extra layers cannot substitute for missing input bits. Two tight structural
bounds are attained by one Toeplitz, $O(1)$-state construction, and the
layer bound survives end-to-end training from random initialisation with the
inter-layer map fixed to the codebook's own value-to-key swap.

The second half of the paper is a negative result with equal weight: 26
rounds of independent reproduction show that this architecture does **not**
strictly dominate attention on all axes, that its apparent
length-extrapolation gain is a baseline artifact, that its LM backbone
cannot do exact long-range recall, and that a learned retrieval trigger is
support-conditional. Three false wins in R40 and four in R41 were caught and
voided rather than reported. The constructive resolution lives in the
system layer, costs the LM forward pass nothing, and never guesses.

The practical rule is: budget $\log_2|\mathcal{A}|$ bits at the input, or
relax exactness. This is an information-bound paper with a constructive
counterexample and a public falsification record — not a claim of
language-model parity, equivalence, superiority, or a new SOTA sequence
model.

---

## Broader Impact

This is a theoretical and synthetic-experimental study of information limits
in fixed-state sequence models. It contains no language-model training, no
human-subject data, no deployed system and no generative capability. The
immediate practical consequence is a design rule: account for an input-side
information budget before attributing a retrieval failure to model capacity.
A plausible misuse is to quote synthetic exactness figures as evidence of
general language-model parity, or to treat the withdrawn parity claim as a
performance result; both readings are excluded explicitly in §§5.1, 8, 11.
A second plausible misuse is to read the zero-false-answer channel as a
claim about LM quality; §7 excludes it. The environmental footprint is
limited to CPU-only synthetic probes. We consider the deliberate publication
of voided false wins a positive norm: it makes the negative boundary auditable
rather than rhetorical.

## References

[1] Arora, S. et al. *Zoology: Measuring and Improving Recall in Efficient
Language Models.* [2] *Repeat After Me.* [3] *Illusion of State.* [4] S5:
LTI duality and time-invariant coefficients. [5] Gu & Dao, *Mamba.*
[6] Katharopoulos et al., *Transformers are RNNs.* [7] Gated linear
attention. [8] DeltaNet. (Full bibliographic metadata and arXiv verification
are retained in the shipped manuscript; no reference is added or altered in
this reconstruction.)

---

## Appendix Index

| App. | Content |
|---|---|
| A.1–A.11 | Complete analytic proofs (the only place proofs appear) |
| B | Withdrawal register W1–W15 **plus** R40 D1–D3 and R41 D1–D4 voided false wins |
| C | Reproduction protocol, manifests, isolation probes, negative purity variants |
| D | All-axis falsification matrix (R14 / R26), with declared utility functions |
| E | 26-round claim–evidence–verdict ledger, machine-checked |
| F | All 1500-step convergence curves (per-seed) |
| G | Fusion evolution curves |
| H | Exhaustive information-bound enumeration |
| I | Complete numeric provenance and witness detail |
| J | Per-seed raw curves at key steps |
| K | Theorem J (memory-scale necessary bound) and Theorem K (translation equivariance) |
| L | Theorem L proof, trigger-feature causality guard, R41 ablation ledger |

**Editorial invariants enforced in this reconstruction:** four core results
and no Theorem B; A1–A5 / P1–P8 / L1–L3 / H1–H7 / W1–W15 namespaces
disjoint; every cross-reference resolvable; every table caption carries
statistic / seed count / source; no duplicate proof in main text and
appendix; no number appears without a provenance anchor; no claim without a
grade and a falsification condition.
