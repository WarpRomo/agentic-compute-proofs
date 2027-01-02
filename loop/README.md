# Finding a speedup, and asking if one is right

For coding agents, the short version is in [AGENTS.md](../AGENTS.md).

## Find a speedup

```
python loop/find.py start kernels/distances.py --name my-kernel --size n=4096 --size m=4096 --size d=32
python loop/find.py close my-kernel      # when the agent is done
python loop/find.py report my-kernel     # after the proof
```

`start` prints a prompt for one new agent. It gets the kernel, the chip and the sizes, and writes a faster version. Each try goes through three steps:

1. **The search** looks for an input where only the new version is wrong.
2. **The translation** has to turn both versions into a claim in Lean. What can't be said there can't be proved.
3. **The chip** runs both versions in turns, each compiled by JAX. So a gain is something that this compiler doesn't do by itself.

`close` measures the fastest idea again in three new processes, and only an idea that is faster each time goes to a proving agent. The agent can't change the
kernel, what callers promise, or what was measured.

**Is an agent needed?** `python loop/plain.py KERNEL.py --size n=4096` looks for faster versions without one. It puts small expressions together, smallest first, and keeps those
that equal the kernel. Compare with it before you say that an agent found something.

## 1. Look for an input that breaks the idea

Write what is calculated before and after as two small Python functions, like
[this one](../tests/questions/skip_masked_unchecked.py). `tools/search.py` starts with a description of everything a question
can say, such as the chip's number type.

```
python tools/search.py tests/questions/skip_masked_unchecked.py
```

It tries thousands of different inputs with zeros, infinity, NaN, very large numbers, and numbers up to the limits that your question names. The answer shows the smallest and largest ones. The right answer is the old version in 64 bits, and with
about 60 digits where the two versions differ.

| Answer | Meaning |
|---|---|
| **Broken** | The new version is wrong on an input where the old one isn't |
| **Wrong before too** | Wherever it found the new version wrong, the old one was about as wrong |
| **Nothing found** | No proof. It's a question for Lean. An error that rounding the inputs a little would cause too counts as fine, and the answer says how often that happened |

It is a simple picture of a chip: every result of a NumPy operation is rounded, but a real chip may keep more digits inside a
sum. For a chip that was measured, name it: `chip = "intel-npu"`. [chips/](../chips) has the measured ones, and says how to
measure another.

**Whole numbers:** with `bits = "int32"` and so on, results that get too large wrap around, and both versions have to give exactly
the same. Where the old version has no answer, such as `x // 0`, the new one may give anything. Where only the new one has none, it's broken. `bits = "whole"` is for numbers that
never get too large, such as places in a table.
With `cast(x, "int8")` one question can use several kinds of numbers. [Examples](../tests/whole), [all rules](../tools/whole.py)

**How far off can it be because of rounding?** That's a question of its own, and needs no proving agent:

```
python tools/rounding.py tests/rounding/softmax.py
```

It gives a proved limit, an input that is further off than you allow, or the step that stopped it. [The file](../tools/rounding.py)
starts with everything a question can say. [More examples](../tests/rounding)

## 2. Give it to a proving agent

```
python loop/loop.py ask tests/questions/skip_masked.py --name my-question
python loop/loop.py answer my-question    # when the agent is done
```

`ask` runs the search first. If that finds nothing, it turns the question into a claim in Lean and prints a prompt for a new agent.
Nobody has to write the claim:

- **The sentence is always the same:** without rounding, the new version gives the same numbers as the old one, for every input that
  the question allows, also with infinity and NaN. With `--within`, they may differ by the question's `error`.
- **A program translates the two functions,** not an agent. So no agent can make its own claim easier.
- **The translation is tested.** Lean runs it in 64-bit numbers on random inputs and has to give what Python gives. The inputs are
  chosen so that every comparison comes out both ways, and the answer says where that didn't work.
- **Rounding isn't covered.** The search and `tools/rounding.py` are for that.
- **Whole numbers wrap around in the claim too,** at every step, as in the search. If the search finds a broken input, Lean calculates it too and confirms it, without an
  agent. The test of the translation runs the claim's own definitions. An `if` can't depend on a number that may have no answer, such as
  `x // y`. Write `where()`, which can.

If a question uses something that the translation doesn't know, `ask` says what. Then someone you trust writes the claim, in plain
words and in Lean, like those in [claims/](../claims), and starts the agent with:

```
python loop/loop.py start any_reference --name my-first-run    # prints a prompt for a new agent
python loop/loop.py report my-first-run
```

You start the agent yourself, in any coding agent that can read and write files and run commands. We tested with Claude Code. It gets the claim and the definitions, but no finished
proofs, and may prove the claim or prove that it's false. It can try things in Lean as often as it likes, and has 10 real
tries. After each one it gets Lean's errors.

The notes about each round are kept outside the agent's folder. `close` and `answer` check the proof again with definitions
that are compiled from their source for that, and say so if the claim or the proof has changed. Nothing stops an agent that
changes the checker itself, so for an answer that matters, check it in a fresh copy of this repo.

After it has stopped, `python loop/loop.py close FOLDER --transcript LOG` reads its log and lists everything it touched
outside its folder. Staying there is a rule in its prompt, not a wall. This only knows Claude Code's logs. For another agent, leave out
`--transcript` and read the log yourself.

**Facts that carry over.** With `--facts LIBRARY.json`, an agent can use small facts that earlier agents proved, and hand in up to three of its own. `python loop/facts.py add LIBRARY.json FOLDER`
keeps the ones that Lean accepts and can't prove alone in one step. The facts that a proof uses are pasted in front of it, so each finished proof stands on its own. We haven't measured
if this makes proofs cheaper.

## 3. Read the answer

It says what was assumed, what isn't covered and what kind of numbers it is about. Read the claim too: a correct proof of the
wrong claim is worth nothing.

To check one answer without the loop:

```
python tools/check.py example/Claim.lean example/Proof.lean
```

The checker refuses gaps (`sorry`), new axioms, a changed claim, `native_decide`, and commands that run code. Lean's separate
checker has to agree too. It isn't a sandbox, so run agents' files where they can do no harm.

If Lean isn't on your PATH, put `PATH=folder/with/lake` in a file called `local.env`. If
other programs on the computer are timed, `PROOFS_WAIT=command` there makes Lean wait for its turn, see `quiet` in
[check.py](../tools/check.py). `PROOFS_WAIT_LONG` is for jobs that need more than 75 seconds.

## What isn't public

Some claims, their answers and one finished proof about a kernel that agents are about to work on, so that nobody's agent can
look up the answer.

All other answers are in [claims/](../claims), as `Proof.lean` next to the claim, exactly as the agents wrote them. So a new
agent could look one up. `start` gives it only the claim, and `close` lists every tool call that names `claims/` or searches
without saying where. For a fair test, use a claim that has no answer yet.

## Tests

```
python tests/test_check.py     # the checker says yes to a real proof and no to every trick
python tests/test_answers.py   # every answer in claims/ has to match the tables in claims/README.md and README.md
python tests/test_compare.py   # the check of shared_heads accepts real graphs and refuses damaged ones
python tests/test_masks.py     # the same for skip_masked and one_kernel
python tests/test_rounding.py  # random kernels never go past their proved limit in real 16-bit numbers
python tests/test_translate.py # the translation into Lean agrees with Python, and mistakes in it are noticed
python tests/test_ask.py       # a question becomes a claim, and an easier claim isn't accepted
python tests/test_search.py    # the search agrees with Lean on four settled claims
python tests/test_single.py    # the rounded 32-bit numbers in Lean give the same bits as NumPy
python tests/test_chip.py      # the test programs find the rules of made-up chips, and the tools use them
python tests/test_attacks.py   # each proved claim has a real input, and is false for a wrong version of the program
python tests/test_find.py      # which idea wins, what an agent can't do, and two answers that the plain search has to find
python tests/test_speed.py     # JAX calculates what the questions say. Needs JAX
python tests/test_rewrite.py   # a proved rule goes into JAX programs where it fits, near misses stay, and answers don't change. Needs JAX
python tests/test_ways_around.py # 56 questions where the two versions differ in a hidden way are refused
python tests/test_steps.py     # every step on the short list means the same in Lean, in our Python and in NumPy
python tests/test_random.py    # so do random questions made of these steps. --kind int8 for whole numbers, --seed for others
python tests/test_passes.py AGENTIC_ATTENTION  # planted mistakes in three compiler passes, about half an hour. Needs Linux
python tests/test_facts.py     # the library keeps what Lean accepts and can't do alone, and a changed fact doesn't get through
python tests/test_digits.py    # the exact results that the search compares with are exact
python tests/test_outside.py   # every command of an agent that may look outside its folder is reported
python tests/test_factors.py   # the check of skip_masked refuses what the proof doesn't allow. Needs tinygrad
python tests/test_turns.py     # jobs wait for their turn, and a short turn ends when it should
```
