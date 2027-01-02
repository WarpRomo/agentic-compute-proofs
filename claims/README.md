# Claims and answers

Each folder has one claim, in plain words and in Lean, and an agent's answer.

Every claim went to a fresh agent. They weren't told that some were false. Claims about a kernel that agents are about to
work on are kept back, so that the answers don't reach them. Two claims below had an earlier wording, which three agents answered. Those answers aren't shown.

| Claim | Answer | Tries |
|---|---|---|
| Hidden keys can be skipped if everything they are combined with is finite, and scores are only multiplied by positive numbers | [**Proved**](skip_masked/Proof.lean) | 1 |
| Hidden keys can be skipped without checking that | [**Broken**](skip_masked_unchecked/Proof.lean) | 1 |
| Hidden keys can be skipped when looking for the largest score, if only finite numbers are added to scores, and they are only multiplied by positive ones | [**Proved**](skip_masked_max/Proof.lean) | 1 |
| The same, with the two sides of the comparison swapped | [**Broken**](skip_masked_max_right/Proof.lean) | 1 |
| Flash Attention, a way to compute attention in pieces, may guess the largest score: in exact numbers, any finite guess gives the same answer | [**Proved**](any_reference/Proof.lean) | 1 |
| A memory can be kept as its old version plus a list of changes, if every token fades it once, reads once and writes once. In exact numbers | [**Proved**](small_changes/Proof.lean) | 1 |
| Splitting a loop in two, as the compiler pass `shared_heads` does, changes no result, if the loops run in the order the program lists them | [**Proved**](shared_heads/Proof.lean) | 1 |
| Swapping the numbers of loops, as that pass also does, changes no result. This only renames them. What the new order does is the next claim | [**Proved**](shared_heads_swap/Proof.lean) | 1 |
| Loops inside each other can go in any order: same results, each exactly as often | [**Proved**](loop_order/Proof.lean) | 1 |
| If our copy in Lean of the formula in the pass `skip_masked` says that a mask hides a whole block, it does, for every mask | [**Proved**](masked_blocks/Proof.lean) | 1 |
| Skipping those blocks changes neither a row's sum nor its largest score, also with rounding, if nothing that a hidden key is combined with is infinite or NaN, and scores are only multiplied by positive numbers | [**Proved**](skip_blocks/Proof.lean) | 1 |
| For any kernel built from a fixed set of steps, our calculation of how far off rounding can make it is right, if loops aren't longer and sums aren't deeper than it was told | [**Proved**](rounding/Proof.lean) | 1 |
| The ranges it finds for a kernel's exact values are right too | [**Proved**](ranges/Proof.lean) | 1 |
| The facts it needs about averages and softmax, which ranges alone don't show. The limit for an average is the largest size the values can have, which can be more than they really reach | [**Proved**](average_facts/Proof.lean) | 1 |
| The facts it needs about the size of a row, if it is divided by its largest number first | [**Proved**](row_size_facts/Proof.lean) | 1 |
| The same facts, if the size of an error is still counted from the larger numbers that made the row. The two sizes of the row may still be equal | [**Broken**](row_size_cancelled/Proof.lean) | 1 |
| A kernel that divides by the largest score so far can skip them too, and only has to test the values for infinity and NaN. This assumes that dividing by 0 and by -0 gives the same, which real chips don't do | [**Proved**](running_skip/Proof.lean) | 1 |
| The same for numbers with two zeros, 0 and -0, as real chips have them, if the largest score starts at a finite number, the total starts without a minus sign, and weights never have one | [**Proved**](running_skip_signed/Proof.lean) | 1 |
| Rounded 32-bit numbers follow the rules that the proofs about skipping need. So the proofs `skip_masked`, `skip_masked_max`, `skip_blocks` and `running_skip_signed` hold for numbers that round. `running_skip` isn't one of them. `exp` may be any approximation that gets a few special values right, such as 1 at 0. A multiply and add in one step isn't covered, and neither are chips that turn tiny numbers into 0 | [**Proved**](rounded_numbers/Proof.lean) | 1 |
| Attention may leave out every weight below 1/4096 of the largest, if the result may be off by 1%, for up to 64 numbers from 0 to 1,000 plus 1,000 | [**Broken**](tiny_weights/Proof.lean) | 1 |
| Hidden keys can be skipped if all values and the number added to every score are finite, and the number that scores are multiplied by is positive and finite. The claim comes from a question in Python, without rounding | [**Proved**](skip_masked_asked/Proof.lean) | 1 |
| Softmax attention can square the weights of half the scores instead, and divide the answer by their sum, for up to 2,048 finite 16-bit numbers. 0 and -0 count as the same. This proves the math, not what the NPU calculates | [**Proved**](softmax_of_half_squared/Proof.lean) | 2 |
| Softmax attention can divide the answer by the sum of the weights instead of every weight, with the same limits. This too is the math, not what the NPU calculates | [**Proved**](divide_at_the_end/Proof.lean) | 1 |
| For Intel's NPU: a softmax built from Intel's own one is off by at most 4% of the largest value, and 1/8192 more, for up to 1,024 keys and values from -14 to 14. This holds for a chip that follows rules we measured and didn't prove. [How we measured them, and why it took two attempts](../docs/NPU-SOFTMAX.md) | [**Proved**](npu_softmax_limit/Proof.lean) | 2 |

**The four claims before the last were translated from a question** by [a program](../tools/translate.py). The others were written by hand.

**Where the two softmax claims come from:** an agent in agentic-attention asked about its compiler pass for Intel's NPU while it was working
on it. It asked four times, and changed the pass twice because of the answers. Those answers came from searching, not from these proofs,
which were made after the round. The first formula is the one in [the public pass](https://github.com/WarpRomo/agentic-attention/blob/844cf1c/passes/softmax_trips.py).
The second is from an earlier version, which wasn't accepted. [What the proofs leave open](../EXPLAINED.md#7-the-first-agent-that-asked)

**Each answer links to the agent's own proof,** unchanged. `python tools/check.py` checks them all.

All agents here but two were done on their first try, and those two on their second. Only finished proofs count as tries: before that, agents may test parts in Lean as often as they like. So these questions don't show where agents fail. We wrote two of the false claims on purpose, to see if an
agent can say no. The one about cancelling we believed ourselves, until the agent found the example. That
made us change the definitions, so we stopped one agent and had new ones prove the rest. The one about memory we had proved before, and we ran its final check by hand after two bugs of ours.

Most of this is about the **math of a shortcut, not the code** of a pass or a kernel. For three real passes we also checked that
the Python code follows the proved rules:
- **`shared_heads`** did in all 1,701 kernels that it changed.
- **`skip_masked`** did in all 57 programs we compiled with it.
- **`one_kernel`**, which does attention on NVIDIA GPUs, did in all 25 kernels where it skips something.

[What that leaves open](../EXPLAINED.md#5-three-real-compiler-passes-checked) and [what isn't proved](../EXPLAINED.md#what-is-not-proved)
