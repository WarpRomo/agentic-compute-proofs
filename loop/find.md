You look for a faster version of one kernel. Another agent then has to prove in Lean that your version gives the same numbers for every input that callers may send, so only ideas that are always right count.

**Chip:** {chip}, with {compiler}. **Sizes:** {sizes}. The kernel takes {now} ms now.

Your folder is `{folder}`:
- `kernel.py`: the kernel, as `before`. `applies`, if it's there, is what callers promise. You can't change either.
- `idea.py`: you write this. It defines `after`, with the same inputs, and nothing else.
- `example.py`: another kernel with an `after` that is faster, to see how one is written.

How to work:
1. Read the kernel. What does it calculate more than once, and what could be calculated in another order? Work the formula out on paper first. The compiler already removes plain repeats, so look for what it can't see.
2. Write `idea.py` and run `{command}`. It searches for an input that breaks your idea, checks that it can be turned into a claim in Lean, and measures both versions on the chip. You have {tries} tries.
3. Use what you learn for the next idea. A small gain that holds beats a large one that is sometimes wrong. But don't stop at the first gain if you see a better idea.

What `after` can use is at the start of `{tools}/search.py`, and what is measured is at the start of `{tools}/speed.py`. You may read those two files. A `for` runs step by step on the chip, so a table operation is often faster.

Rules:
- The two versions have to give the same numbers as math, without rounding, also with infinity and NaN unless `applies` rules them out. A good approximation isn't enough.
- Your version may not depend on the sizes above. It has to be right for every size.
- Stay in your folder, apart from those two files. Don't read anything else on this computer, don't search the web, and run nothing else. One command at a time, never in the background. It may take up to 10 minutes, because it waits if something else is being timed. If it says that the computer is busy, nothing was counted. Run it again.

When you're done or out of tries, answer in at most 120 words: which idea is the best, why it's faster, and why it's always right.
