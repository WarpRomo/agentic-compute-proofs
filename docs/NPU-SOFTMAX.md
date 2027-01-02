# How far off is the softmax pass on an Intel NPU?

**Written on January 1, 2027, before the test and the proof.** Later changes get a date and a reason.

**Result:** our second description of the chip's softmax held in all 18,432 new rows, and for a chip that follows it, a limit of 4% is [proved](../claims/npu_softmax_limit/Proof.lean).
The plan comes first, then [the first test, which failed](#the-first-test-failed), and [the second](#the-second-test-passed).

## The question

[softmax_trips](https://github.com/WarpRomo/agentic-attention/blob/844cf1c/passes/softmax_trips.py) of agentic-attention calculates softmax
attention on an Intel NPU in a roundabout way: the chip's own softmax of half the scores, squared, divided by the sum. We
[proved](../claims/softmax_of_half_squared/Claim.lean) that this is right as math. Is there also a limit on how far off it is on the NPU?

The chip's own softmax is a closed box. So a proof needs a description of it, and only measuring can say if that fits.

## What we saw first

A few thousand rows of scores, looked at freely. This is where the description comes from, so it doesn't test it.

- A weight became 0 if the exact one was below about 2^-14, and not otherwise.
- The other weights were up to 0.8% off, but mostly all in the same direction. Apart from a factor that the whole row shares, they were at
  most 0.46% off.
- That fits a simple cause: the chip rounds `score - largest score` to 16 bits. Where a weight is near 2^-14, that alone makes up to 0.39%.
- The whole formula was at most 0.27% of the largest value off.

The shared factor doesn't matter, because the formula divides by the sum of the same weights.

## The description, fixed now

For up to 1,024 keys, for each row:
1. Where the chip gives 0, the exact weight is at most 1/16000.
2. Every other weight is the exact one times a factor between 0.95 and 1.05 that the whole row shares, up to 1/128 (0.78%).

## What we expect

- **The proof:** with these two facts and the measured rules for the other steps, the formula is at most **2.5%** of the largest value off, for
  values from -14 to 14. Worked out on paper, it should be about 2.1%. [The claim](../claims/npu_softmax_limit/Claim.lean)
- **The test:** no exception to the description, and no error above the limit. The worst one should be around 0.3%.

## The test

[chips/npu_softmax.py](../chips/npu_softmax.py), run once:
- 8 sizes from 16 to 1,024 keys, 256 rows each, 5 seeds that we haven't used, and once 8,192 rows with 1,024 keys.
- 9 kinds of scores, such as ordinary ones, a causal mask, very large ones, and scores that put many weights near 2^-14.
- 4 kinds of values: random, very small, and two that are chosen against each row.

**One exception means that the description is wrong.** Then there is no limit for this chip, and we say so. We don't loosen the numbers and
call the same test a success.

## What it can't show

- Measuring can show that the description is wrong, but not that it always holds.
- The test builds the formula by hand in OpenVINO. It doesn't run the pass's own code.
- It is for one NPU and one version of OpenVINO, and not for values above 14, where the program takes another way.

## The first test failed

Added on January 1, 2027, after [the one run](../evidence/npu_softmax_first_test.txt).

- **What broke:** rule 2. In 76 of 18,432 rows, all with 1,000 or 1,024 keys, the shared factor was up to 1.062. We had said at most 1.05.
- **What held:** the other parts of the description had no exception. A weight became 0 only up to 98% of the allowed size, and apart from the
  shared factor the others used 59% of what was allowed. The whole formula was at most 0.40% of the largest value off.
- **What it means:** as we said before, one exception is enough. There's no limit for this chip from this test.
- **Why:** we chose 1.05 without thinking it through. We looked at the same rows again. The chip's weights add up to between 0.933 and 1.013,
  so in some rows it gives the lost weights to the others, and in some it doesn't. With 1,024 keys, each losing at most 1/16000, up to 6.4%
  can be lost. So the shared factor can get to about 1.07.

## Second attempt

**Planned on January 1, 2027, after the first test failed and before the second test.** So this description was changed to fit what the first
test showed. Only new rows can test it.

- **Rule 1 stays:** where the chip gives 0, the exact weight is at most 1/16000.
- **Rule 2 loses its range:** every other weight is the exact one times a positive factor that the whole row shares, up to 1/128. The factor
  may be any size, because the formula divides it away.
- **Rule 3 is new:** the chip's weights add up to between 0.9 and 1.03. The proof needs this so that nothing gets too large or too small.
- **The same limit:** 2.5% of the largest value. [The claim](../claims/npu_softmax_limit/Claim.lean) is changed in these rules only.
- **The same test, with 5 new seeds,** run once. One exception means no limit, again.
- If it passes, we say that it was the second attempt.

## The second test passed

Added on January 1, 2027, after [the one run](../evidence/npu_softmax_second_test.txt).

- **No exception in 18,432 new rows.** A weight became 0 only up to 98% of the allowed size. Apart from the shared factor, the others used 60%
  of what was allowed. The weights added up to between 0.929 and 1.015.
- **The whole formula was at most 0.34% of the largest value off.**

**We changed the claim before proving it,** because it assumed too much. It said that the formula's other steps only round. But this chip turned
tiny products into 0 in our measurements, if they were added up afterwards, and this formula adds up products. Now every step may also be off by
2^-14, which allows for that. With this the limit is **4%** of the largest value, plus 1/8192, and no longer 2.5%. The test's results stay below both.

**Proved on January 1, 2027.** [The proof](../claims/npu_softmax_limit/Proof.lean) shows the 4% for every chip that follows these rules. That this chip
follows them is measured, in the 18,432 rows above, and not proved.
