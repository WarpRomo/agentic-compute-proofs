# Asking a question

For coding agents, the short version is in [AGENTS.md](../AGENTS.md).

## 1. Look for an input that breaks the idea

Write what is calculated before and after as two small Python functions, like
[this one](../tests/questions/skip_masked_unchecked.py). `tools/search.py` starts with a description of everything a question
can say, such as the chip's number type.

```
python tools/search.py tests/questions/skip_masked_unchecked.py
```

It tries thousands of inputs with zeros, infinity, NaN and very large numbers. The right answer is the old version in 64 bits.

| Answer | Meaning |
|---|---|
| **Broken** | The new version is wrong on an input where the old one isn't |
| **Wrong before too** | Wherever it found the new version wrong, the old one was about as wrong |
| **Nothing found** | No proof. It's a question for Lean |

It is a simple picture of a chip: every result of a NumPy operation is rounded, but a real chip may keep more digits inside a
sum. For a chip that was measured, name it: `chip = "intel-npu"`. [chips/](../chips) has the measured ones, and says how to
measure another.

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

If a question uses something that the translation doesn't know, `ask` says what. Then someone you trust writes the claim, in plain
words and in Lean, like those in [claims/](../claims), and starts the agent with:

```
python loop/loop.py start any_reference --name my-first-run    # prints a prompt for a new agent
python loop/loop.py report my-first-run
```

You start the agent yourself, in any coding agent that can read and write files and run commands. We tested with Claude Code. It gets the claim and the definitions, but no finished
proofs, and may prove the claim or prove that it's false. It can try things in Lean as often as it likes, and has 10 real
tries. After each one it gets Lean's errors.

After it has stopped, `python loop/loop.py close FOLDER --transcript LOG` reads its log and lists everything it touched
outside its folder. Staying there is a rule in its prompt, not a wall. This only knows Claude Code's logs. For another agent, leave out
`--transcript` and read the log yourself.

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
python tests/test_chip.py      # the test programs find the rules of made-up chips, and the tools use them
python tests/test_turns.py     # jobs wait for their turn, and a short turn ends when it should
```
