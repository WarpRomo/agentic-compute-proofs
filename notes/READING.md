# What we read

Read on December 31, 2026, by AI agents, from the text of each paper. "In full" means the main text, without appendices and reference lists. Public repos were looked at, not built. Lines marked **checked** were looked up a second time. A few dozen searches are a decent look, not a survey.

## What this project builds on

An AI that suggests, a checker that answers, and "proved, broken or not settled" are not our ideas. We learned from:

- **Checking each result:** [Alive2](https://web.ist.utl.pt/nuno.lopes/pubs/alive2-pldi21.pdf) (PLDI 2021) for LLVM, and
  [mlir-tv](https://doi.org/10.1007/978-3-031-13188-2_19) (CAV 2022) for machine-learning compilers.
- **Proving a rule once:** [TensorRight](https://arxiv.org/abs/2511.17838) (POPL 2025) and
  [ATL](https://adam.chlipala.net/papers/AtlPOPL22/) (POPL 2022), for tensor programs without rounding.
- **Showing an AI its mistakes:** [LPO](https://arxiv.org/abs/2508.16125) (ASPLOS 2026) finds LLVM improvements this way.
- **Rounding:** [FloVer](https://arxiv.org/abs/1707.02115) (FMCAD 2018) proved a calculation like ours once for all programs without
  loops, and [Herbie](https://fpbench.cs.washington.edu/pldi15-paper.pdf) (PLDI 2015) rewrites formulas to be more accurate.
  [FloatLib](https://arxiv.org/abs/2609.19352) and [TorchLean](https://arxiv.org/abs/2602.22631) (preprints) do much of this in Lean.
- **Finding and proving together:** [AQUEDUCT](https://arxiv.org/abs/2610.30188) (preprint) has agents write a faster version of a Lean program and prove that it's equal. It's the
  closest to our loop that we know. It's about ordinary software on a CPU, and ours about tensors, where a speedup can become a pass in an ML compiler.
- **Preprints:** [Trivet](https://arxiv.org/abs/2609.19583) has an AI prove or refute LLVM rewrites in Lean, and
  [KCert](https://arxiv.org/abs/2612.18795) has agents prove GPU compiler passes.

**What we want to find out:** does an agent keep its idea after an answer, narrow it, or give up? We found no work that measures
this, and have no results yet.

## Peer-reviewed, main text read in full

| Work | What it shows | Numbers | When it can't decide |
|---|---|---|---|
| [Alive2](https://web.ist.utl.pt/nuno.lopes/pubs/alive2-pldi21.pdf), PLDI 2021. Lopes, Lee, Hur, Liu, Regehr | One compiled function at a time: the new code does nothing the old one couldn't. Loops only up to a limit. 47 new LLVM bugs reported | bits, with NaN and infinity | Says why: out of time, out of memory or not supported |
| [mlir-tv](https://doi.org/10.1007/978-3-031-13188-2_19), CAV 2022. Bang, Nam, Chun, Jhoo, Lee | The same idea for machine-learning compilers. Found that x + 0 → x is wrong for x = -0 | mostly unspecified, with -0, NaN and infinity, or exact bits | Tries again with a finer model. A failure may be a false alarm |
| [TensorRight](https://arxiv.org/abs/2511.17838), POPL 2025. Arora, Lu, Jain, Xu, Houshmand, Phothilimthana, Lesani, Narayanan, Murthy, Bodik, Sabne, Mendis | A rule once, for every size and number of dimensions. 115 of 175 XLA rules | real, no rounding | Out of time or not supported |
| [ATL](https://adam.chlipala.net/papers/AtlPOPL22/), POPL 2022. Liu, Bernstein, Chlipala, Ragan-Kelley | A person speeds up a tensor program in steps, each proved in Coq. The last step, to C, is trusted | real, no rounding discussed | No verdicts: a step needs its conditions proved |
| [Guided equality saturation](https://eprints.gla.ac.uk/308331/), POPL 2024. Kœhler, Goens, Bhat, Grosser, Trinder, Steuwer | People give halfway points, and a search fills the gaps. In Lean, every step is checked again | groups and rings | "Goal not found", which doesn't mean false |
| [LPO](https://arxiv.org/abs/2508.16125), ASPLOS 2026. Z. Xu, H. Xu, Tian, Zhou, Sun | A language model suggests small LLVM improvements, Alive2 checks them, and errors go back to the model. Average found of 25 known ones rose for all six models, for example from 10.4 to 15.6 | those of Alive2 | Not described separately |
| [LLM-VeriOpt](https://samainsworth.github.io/LLM-VeriOpt-CGO2026.pdf), CGO 2026 by the author's page. Fang, Kang, Rocha, Ainsworth, Mukhanov | A small model trained with Alive2's verdicts | those of Alive2 | Keeps the old code |
| [Propose, Solve, Verify](https://icml.cc/virtual/2026/poster/63571), ICML 2026. Wilf, Aggarwal, Parno, Fried, Morency, Liang, Welleck. We read the arXiv version | A model invents problems and learns only from answers a checker accepts. Ignoring the checker cut one score from 66% to 32% | - | Counts as wrong |
| [Herbie](https://fpbench.cs.washington.edu/pldi15-paper.pdf), PLDI 2015. Panchekha, Sanchez-Stern, Wilcox, Tatlock | Rewrites formulas to lose less accuracy, judged on 256 sampled inputs. Its results were typically 40% slower | floating point | No proof, so no verdict |
| [LAProof](https://www.cs.princeton.edu/~appel/papers/LAProof.pdf), ARITH 2023. Kellison, Appel, Tekriwal, Bindel | Proved limits on rounding errors in basic matrix arithmetic, in Coq | floating point, with stated conditions | - |

[lean-mlir](https://arxiv.org/abs/2407.03685) (ITP 2024; Bhat, Keizer, Hughes, Goens, Grosser), read in part: prove a rewrite rule once in Lean, and it's right everywhere in a program. Rules have no side conditions, such as sizes.

## What an agent does after an answer

**None of these papers reports how "proved", "broken" and "not settled" each change what an agent does next.** LPO comes closest among them: it compares models with and without the checker's feedback, but only counts what they find in the end. Herbie measures what more accuracy costs in speed.

[Rinard](https://arxiv.org/abs/2605.08927) (**preprint**, read in full) comes closest overall. One coding agent wrote three simple optimizations in two ways: proved once, or with a check of each result.
- Proving took about 9 to 25 times as many tokens, or about 4 times if work on the checker is counted.
- The agent kept making the proved versions do less, and chose slower methods because they were easier to prove. A person had to push it back each time.
- Checking took longer than optimizing. In our first case a check takes well under a millisecond, but it covers a few simple rules.
- One person, one agent and a conventional compiler, so it may not carry over.

## Preprints

| Work | What it does | Read |
|---|---|---|
| [Trivet](https://arxiv.org/abs/2609.19583) (Liao, H. Xu, Zhou, Zhang, Sun) | A model proves or refutes LLVM rewrites in Lean, and 147 of 148 were settled. Code writes the outline of each proof, which cut the average cost by 88% on cases solved both ways. Whole numbers only, no memory or rounding | in full |
| [AQUEDUCT](https://arxiv.org/abs/2610.30188) (Ye, Ghai, Qin, Song, Kong) | Agents make Lean programs faster and prove them equal: 156 of 189 small programs, and 92 rewrites in 17 applications, with 1.12x on average. Exactly the same results, so no rewrites that change rounding | main text in full, by an agent |
| [KCert](https://arxiv.org/abs/2612.18795) | Agents write GPU compiler passes and prove each once, in Rocq | in full |
| [VessaCC](https://arxiv.org/abs/2612.19713) | Agents add optimizations to a proved C compiler, in Lean | in full |
| [VeriTile](https://arxiv.org/abs/2612.23724) | Triton kernels, written over into Lean ([MIT](https://github.com/VeriInfra-Lab/VeriTile)) | in full |
| [Revolta](https://arxiv.org/abs/2612.14258) | Compiled NVIDIA, AMD and Trainium kernels against a reference, within a tolerance ([MIT](https://github.com/francois141/revolta)) | in full |
| [TorchLean](https://arxiv.org/abs/2602.22631) | Networks and a graph format in Lean, with real and 32-bit numbers ([MIT](https://github.com/lean-dojo/TorchLean)) | in full |
| [TensorLean](https://arxiv.org/abs/2612.05654) | Compiled NVIDIA kernels against a tensor formula, with a limit on rounding for each: 1,180 of 2,078 production versions proved ([Apache-2.0](https://github.com/TensorLean/TensorLean)) | in full |
| [LePallas](https://arxiv.org/abs/2612.14168) | TPU kernels at fixed shapes, in exact fractions | in full |
| [LARK](https://arxiv.org/abs/2611.02028) | GPU kernels against a PyTorch module, fixed shapes | in full |
| [EasyProver](https://arxiv.org/abs/2610.38174) | Agents prove facts about given programs. "It's false, and here is why" counts as an answer | in full |
| [AlphaProof Code](https://arxiv.org/abs/2612.26424) | Many agents prove properties of compiled code, and try to break a claim first | in part |
| [lean_kernel_verify](https://github.com/facebookresearch/lean_kernel_verify) (Meta, code) | Checks finished NVIDIA kernels for given inputs | in part |
| [TxVerify](https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split) (blog and code) | Proves 13 production kernels, and lists what each proof assumes about the chip | in part |

## Our first proofs, compared

- **Softmax in pieces: already done.** TorchLean's `scaledDotProductAttention_online_eq` says it for every block size and mask (**checked** that the theorem is in the repo). It also has a rounding version. LePallas and TensorLean have their own versions, and Meta's lean_kernel_verify shows it for given sizes.
- **Padding: already done** over real numbers in [masked-attention-lean](https://github.com/y2x0/masked-attention-lean) (2610.17132). No license found, so nothing was copied.
- **Old memory plus changes that depend on earlier readings:** not found.

"Not found" means we looked and didn't see it. It doesn't mean nobody has done it.

## NPUs and tinygrad

- **NPUs:** nothing found for Intel's or Huawei's. For AMD's, PEQC-MLIR (2605.01124) checks that compiled programs are equal, treating + and x as exact. For Trainium: Revolta and RACER2 (2612.32508). For TPUs: LePallas.
- **tinygrad:** it uses the solver Z3 to check that reads and writes stay inside their tables, and to test its whole-number simplifications on random formulas. No proof of its passes was found. [t-grad](https://github.com/theoriclabs/t-grad) (MIT, **checked**, README only) rewrites a small part of tinygrad in Lean for Apple chips. Its README describes tests, not proofs of tinygrad's passes. [leanygrad](https://github.com/Zaffer/leanygrad) works on merging views.
- A few dozen searches on arXiv, GitHub and the web. That is a decent look, not a survey.

## What we take from this

1. **Proved limits on rounding errors are not new.** One proof for every program, overflow included: FloVer, for programs without loops. Sums of any length, in about a second: FloatLib. Softmax and a whole transformer block: TorchLean. We didn't find one calculation that covers loops, exp, overflow and numbers that become 0 together, or an agent that asks one while it writes a kernel. So [ours](../tools/rounding.py) is a small tool for that, not a new idea. We haven't compared its limits with theirs. An agent read these works in part, mostly through a tool that shows pieces of a page.
2. **Alternatives: [FloatLib](https://github.com/lean-dojo/FloatLib)** (MIT, Lean 4.37, **checked**). It has 16-bit numbers and a setting that turns tiny results into 0, which is what the NPU does. TorchLean's softmax bound assumes tiny numbers are kept, so the NPU case needs new work.
3. **State what a chip does as an assumption,** and test it on the chip. We found no document on how Intel's NPU treats tiny numbers.
4. **The agent never writes the claim** (LARK, VeriTile). `tools/check.py` works that way. LARK also makes sure a claim's conditions can be met at all. We should add that.
5. **Passes:** prove a rule once, then check each use of it. Rinard's comparison and mlir-tv point the same way, and [part 5](../EXPLAINED.md#5-three-real-compiler-passes-checked) does it for three passes.
6. **"Not settled" needs a reason,** as in Alive2: out of time, not supported, or no proof found. It must never be counted as "broken".
7. **Count "safe because nothing changed" apart from real improvements.** In LLM-VeriOpt, most of an untrained model's correct answers were plain copies.
8. **Proof outlines didn't help us yet.** In Trivet, code writes the outline and the model fills the gaps. We gave [one](../loop/outline.py) to two of four agents, all on the claim `skip_blocks`. All four proved it on the first try. The two with the outline used 79,000 and 83,000 tokens, the two without 71,000 and 75,000. Our outline is much simpler than theirs, and agents without it were never stuck, so it had little to save. The same happened with a proof on paper instead of an outline, for one harder claim that isn't public yet: 163,000 tokens with it, 123,000 without. Six runs on two claims don't settle it.
