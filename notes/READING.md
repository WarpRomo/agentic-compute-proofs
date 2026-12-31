# Closest work

Read on December 31, 2026, by AI agents. The main text of the eight papers in the first table was read in full. Public repos were looked at, not built. Lines marked **checked** were looked up a second time. All are preprints except TensorRight (POPL 2025).

## In one table

| Work | What is proved, about what | Numbers | Code |
|---|---|---|---|
| [VeriTile](https://arxiv.org/abs/2612.23724) | Triton kernels, written over into Lean | real, or unspecified operations with rewrite rules | [MIT, Lean 4.29](https://github.com/VeriInfra-Lab/VeriTile) |
| [Revolta](https://arxiv.org/abs/2612.14258) | compiled NVIDIA, AMD and Trainium kernels, one launch setting at a time, against a reference | real, within a tolerance | [MIT](https://github.com/francois141/revolta), not linked in the paper |
| [KCert](https://arxiv.org/abs/2612.18795) | 96 compiler passes for GPUs, each once for all inputs its contract allows (Rocq) | bits, with proved or tested error limits | [AGPL-3.0](https://github.com/UT-InfraAI/kcert) |
| [TorchLean](https://arxiv.org/abs/2602.22631) | networks and a graph format in Lean | real and 32-bit | [MIT, Lean 4.37](https://github.com/lean-dojo/TorchLean) |
| [TensorLean](https://arxiv.org/abs/2612.05654) | compiled NVIDIA kernels against a tensor formula | real, then error limits | [Apache-2.0, Lean 4.34](https://github.com/TensorLean/TensorLean) |
| [LePallas](https://arxiv.org/abs/2612.14168) | TPU kernels at fixed shapes, against JAX | exact fractions | not found |
| [LARK](https://arxiv.org/abs/2611.02028) | GPU kernels against a PyTorch module, fixed shapes | real plus minus infinity | not found from the authors |
| [TensorRight](https://arxiv.org/abs/2511.17838) | 115 single rewrite rules of XLA, for every size and rank | real, no infinity or NaN | [Apache-2.0, Haskell](https://github.com/ADAPT-uiuc/TensorRight) |

## Closest to what this project wants to be: agents that write optimizations and prove them

| Work | What it does | What we take | What is different |
|---|---|---|---|
| **KCert** (Aananth Venkatesh, Saurabh Agarwal, Yoga Sri Varshan Varadharajan, Aditya Akella, University of Texas at Austin) | **The closest.** Agents write GPU compiler passes and prove them in Rocq, and measured speed picks between them | Time an idea first and prove it second. Every contract comes with an example that meets it | Works on MLIR, not on tinygrad's graphs. No NPU. AGPL, so ideas only, no code |
| **[VessaCC](https://arxiv.org/abs/2612.19713)** (Feiyang Chen, Haibo Chen, Cong Wang, Fan Long) | Agents add optimizations to a proved C compiler, in Lean | Keep "is it right" apart from "is it worth it" | C on processors, with LLVM as the example to follow |
| **[lean-mlir](https://arxiv.org/abs/2407.03685)** (Siddharth Bhat, Alex Keizer, Chris Hughes, Andrés Goens, Tobias Grosser, ITP 2024) | Prove a rewrite rule once, and it's right everywhere in a program | That theorem | No agents. Rules have no side conditions, such as sizes |
| **[EasyProver](https://arxiv.org/abs/2610.38174)** | Agents prove facts about given programs | "It's false, and here is why" counts as an answer | Programs are given, not improved |
| **[AlphaProof Code](https://arxiv.org/abs/2612.26424)** | Many agents prove properties of compiled code | Try to break a claim before proving it | Same |
| **[lean_kernel_verify](https://github.com/facebookresearch/lean_kernel_verify)** (Meta, MIT) | Checks finished NVIDIA kernels for hangs, bad reads and missing writes, for given inputs | Perhaps its proved checker for formulas over real numbers | Given inputs only, and it checks kernels, not rewrites |
| **[TxVerify](https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split)** (Apache-2.0) | Proves 13 production kernels | Every theorem lists what it assumes about the chip | Finished kernels, no agents mentioned |

VessaCC, EasyProver, AlphaProof Code and lean-mlir were read in the main text, the last two only in part. TxVerify and lean_kernel_verify were read in part.

## Our first proofs, compared

- **Softmax in pieces: already done.** TorchLean's `scaledDotProductAttention_online_eq` says it for every block size and mask (**checked** that the theorem is in the repo). It also has a rounding version. KCert, LePallas and TensorLean have their own versions, and Meta's lean_kernel_verify shows it for given sizes.
- **Padding: already done** over real numbers in [masked-attention-lean](https://github.com/y2x0/masked-attention-lean) (2610.17132). No license found, so nothing was copied.
- **Old memory plus changes that depend on earlier readings:** not found.

"Not found" means we looked and didn't see it. It doesn't mean nobody has done it.

## NPUs and tinygrad

- **NPUs:** nothing found for Intel's or Huawei's. For AMD's, PEQC-MLIR (2605.01124) checks that compiled programs are equal, treating + and x as exact. For Trainium: Revolta and RACER2 (2612.32508). For TPUs: LePallas.
- **tinygrad:** it uses the solver Z3 to check that reads and writes stay inside their tables, and to test its whole-number simplifications on random formulas. No proof of its passes was found. [t-grad](https://github.com/theoriclabs/t-grad) (MIT, **checked**, README only) rewrites a small part of tinygrad in Lean for Apple chips. Its README describes tests, not proofs of tinygrad's passes. [leanygrad](https://github.com/Zaffer/leanygrad) works on merging views.
- A few dozen searches on arXiv, GitHub and the web. That is a decent look, not a survey.

## What we take from this

1. **Rounding: use [FloatLib](https://github.com/lean-dojo/FloatLib)** (MIT, Lean 4.37, **checked**). It has 16-bit numbers and a setting that turns tiny results into 0, which is what the NPU does. TorchLean's softmax bound assumes tiny numbers are kept, so the NPU case needs new work.
2. **State what a chip does as an assumption,** and test it on the chip, as KCert does. We found no document on how Intel's NPU treats tiny numbers.
3. **The agent never writes the claim** (LARK, KCert, VeriTile). `tools/check.py` works that way. KCert and LARK also make sure a claim's conditions can be met at all. We should add that.
4. **Whole passes:** TensorRight shows how to state a rewrite for all sizes, KCert how to prove a pass once. Neither fits tinygrad's graph, so we need a small model of it.
5. Borrow ideas, not code, from KCert because of its license.
