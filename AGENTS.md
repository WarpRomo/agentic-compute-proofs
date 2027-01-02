# For coding agents

This repo finds faster versions of a calculation, and proves that they are right for every input. Any coding agent that can run
commands can use it. Everything is plain Python and Lean. Claude Code is the agent we tested with, and we haven't tried another.

**If your task names a `prompt.md`,** you are a proving agent. Follow that file and nothing else here.

## Ask if a shortcut is right

1. Write the old and the new version as two small Python functions, `before` and `after`, in a file of their own.
   [An example](tests/questions/skip_masked_unchecked.py). `tools/search.py` starts with everything a question can say. If your chip was
   measured, name it: `chip = "intel-npu"`. [The measured chips](chips/)
2. Look for an input that breaks it. This takes up to a minute and needs only NumPy:

   ```
   python tools/search.py QUESTION.py
   ```

3. Act on the answer:

   | Answer | What to do |
   |---|---|
   | **Broken** | The idea is wrong for the input it shows. Fix it, or don't use it there. Run that input on the real chip too |
   | **Wrong before too** | The old version is about as wrong on every input it found. Decide if that's good enough |
   | **Nothing found** | Not a proof. Ask for one if it matters, and say "nothing found in N inputs", never "safe" |
   | **Error** | The question doesn't work yet. The answer says why |

4. If rounding is the question, ask for a proved limit. This needs Lean, but no proving agent:

   ```
   python tools/rounding.py QUESTION.py
   ```

   [Examples](tests/rounding). The file starts with everything a question can say.

For whole numbers, such as places in a table, say `bits = "int32"` or `bits = "whole"`. [Examples](tests/whole)

Read "Not covered" in every answer. Write what the program really does: `sum(a * b)` rounds every product, `a @ b` only the finished sum.

## Find a speedup

This also needs [JAX](https://docs.jax.dev), which compiles and measures both versions.

1. Write the kernel as a file with `bits`, `inputs`, `before`, and `applies` for what callers promise. [Examples](kernels/)
2. `python loop/find.py start KERNEL.py --name NAME --size n=4096` prints one line for a new agent. Start one with exactly that line, as below.
3. When it has stopped: `python loop/find.py close NAME`. It measures the best idea three more times, and prints the command that asks for a proof.
4. After the proof, `python loop/find.py report NAME` says how much faster it is and if it's proved. Use it only if both are there.

To measure an idea of your own, without an agent: `python tools/speed.py QUESTION.py --size n=4096`. A gain holds for these sizes, this chip and JAX's compiler.

## Get a proof

This needs Lean, see [Try it](README.md#try-it).

1. `python loop/loop.py ask QUESTION.py --name NAME` searches first. If that finds nothing, it translates the question into a claim in Lean
   and prints one line for a new agent. Add `--within` if the two versions may differ by the question's `error`.
2. Start a new agent with exactly that line, and no other context. Don't tell it what you expect. It has to be able to read and write
   files and run commands that take up to 10 minutes.
3. When it has stopped: `python loop/loop.py close FOLDER`, with the folder from that line.
   - With Claude Code, add `--transcript LOG`. That counts tokens, and lists everything the agent touched outside its folder.
   - With another agent, read its log yourself. Finished proofs are in `claims/`, and it isn't supposed to look there.
4. `python loop/loop.py answer NAME` checks the proof again and says proved, broken or not settled, and what the answer doesn't cover. If it
   says "CAREFUL", something was changed after the proof. Then don't rely on it.

Only [a short list of steps](tools/steps.py) can become a claim, and each of them is [tested](tests/test_steps.py). Everything else is "not supported", with what to write instead.

Don't write or change the claim yourself to make it easier to prove. If the translation doesn't know something in your question, `ask`
says what. Then a person has to write the claim, or read yours before anyone relies on it. [More about asking and answers](loop/)

## Use a proved rewrite in a JAX program

This needs JAX. The rewrite is a question file whose claim is proved in [claims/](claims/). An example, with what it prints:

```
python tools/rewrite.py tests/rewrite/attention_layers.py tests/questions/divide_at_the_end.py

CHANGED: 1 place
  divide_at_the_end (proved in claims/divide_at_the_end), n = 512, 64 times, inside a scan
For the example inputs, the two programs are at most 0.0015 of the largest number apart.
```

- In your own code: `faster = jax.jit(rewrite.use(program, [rewrite.Rule(Path("RULE.py"))]))`.
- It only changes a place that does exactly what `before` does. For places that are close, it says what differs.
- A rewrite isn't always faster. `--time` measures both programs.
- The proof is about math without rounding. So compare the answers in your number format too.

## Change this repo

- Files in `claims/` are records. Don't edit a `Claim.lean` or `Proof.lean` there.
- No `sorry`, no new axioms. `python tools/check.py` checks every proof, in about 8 minutes.
- Run the tests that your change touches. [The list](loop/#tests)
- Never claim more than was shown: say if it's about the math, a pass or the kernel's code, and what it assumes.
  [What we claim, and how sure we are](docs/CLAIMS.md)
