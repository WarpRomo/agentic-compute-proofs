# What we say this system can do

This is about the system. The [23 claims that agents settled](../claims) are about compilers and kernels, and each has a proof or a
counterexample that Lean checked.

**How sure:** *strong* means it was tested in a way that could have failed, on many cases. *Some* means a few cases, or cases we picked.
*Weak* means one example. Every agent was Claude Code with Claude Opus 5.6, on one laptop.

| We say | Evidence | How sure | What would prove it wrong |
|---|---|---|---|
| The checker accepts only real proofs of the unchanged claim | It refuses 12 bad files: gaps, a new axiom, files that run code or hide that in a comment, another claim, a wrong proof, and one that forges its own compiled file. Lean's separate checker has to agree. [Test](../tests/test_check.py) | Some: we wrote the files ourselves. Reviewers then found three ways around earlier versions, which are closed now. It isn't a sandbox: code that gets to run could change Lean itself | A file that it accepts and that proves something else |
| An agent can settle such claims | 22 of these 23 on the first try, one on the second. [List](../claims) | **Weak as a success rate.** We picked the claims ourselves, mostly tried each once, and had no comparison | Claims picked by a fixed rule, each tried several times, where agents mostly fail |
| An agent notices a false claim | It refuted all 4 false ones in the list. We planted 2 of them, and believed one ourselves | Some: only 4 | An agent that reports a proof the checker refuses, or gives up on a false claim that has a short counterexample |
| The search finds inputs that break an idea | It agrees with Lean on 4 settled claims. [Test](../tests/test_search.py) It misses [one that an agent then refuted](../claims/tiny_weights/Claim.lean). Three reviewers each found wrong ideas that it missed, and right ones that it called broken. All their examples are tests now | Some, and every new reviewer found something so far. We haven't measured how many wrong ideas it catches | Planted mistakes that it mostly misses |
| The translation into Lean says what the Python says | Lean and Python agree on about 120 inputs for each question. Of 28 planted mistakes, 27 were noticed, and the other changes nothing. For whole numbers, Lean runs the claim's own definitions. [Test](../tests/test_translate.py) | Strong for the Python it knows, not proved | A question where the two differ |
| The limits on rounding errors are right | [Proved](../claims/rounding/Claim.lean) for every kernel built from the same steps, if the chip rounds as described. 294 random kernels stayed within theirs. The closest reached 76%. [Test](../tests/test_rounding.py) | Strong for the model of a chip. For a real chip see the next row | A kernel that follows the rules and is further off than its limit |
| The measured rules describe a chip | 74 small programs for each chip. With PyTorch on an NVIDIA GPU, 13 other programs came within two 16-bit steps of the simulation. [Results](../chips) and [the comparison](../evidence/torch_same.py) | Some. On the NPU, a written-out softmax was up to 1.4% off, more than these rules explain, because OpenVINO puts its own in | A program of plain steps whose result on that chip doesn't fit the rules |
| Three real compiler passes follow proved rules | In all 2,150 changed kernels (174 from attention programs, the others random), 57 programs and 25 kernels that we checked. Of 38 altered copies, 34 weren't accepted. The other 4 did no harm in these programs. The altered copies and the outputs aren't in this repo. [Details](../EXPLAINED.md#5-three-real-compiler-passes-checked) | Strong for these programs, nothing about others | A program where a pass does something else |
| Simulated rounding can predict a real GPU | 3 of 3 inputs gave exactly the predicted numbers. [Details](../EXPLAINED.md#9-a-prediction-that-held-on-a-real-chip), and [the simulation](../evidence/two_halves.py) | Weak: one pass, one GPU, simulation written by hand | More such inputs where the GPU gives something else |
| An agent can ask while it works, and acts on the answer | One agent asked four times and changed its pass twice. [Details](../EXPLAINED.md#7-the-first-agent-that-asked) | Weak: one round. In another project's round, the agent could ask and didn't | Rounds where agents can ask, and don't or ignore the answer |
| Asking makes the result better | **Not shown.** Neither example that changed the pass went wrong on the real chip, and we had no round without questions to compare with | None | |
| Any coding agent can use it | Nothing in it needs a certain product, except for counting tokens and listing what an agent read. [Instructions](../AGENTS.md) | **Not tested** with an agent other than Claude Code | An agent that can run commands and can't follow the instructions |

## Known problems in this version

Found by a reviewer on January 1, 2027. We confirmed each one by running it on this version, or by reading the code, as noted. Until the repair
is out, don't rely on a new "proved" from these tools.

| Problem | What can go wrong | How we know |
|---|---|---|
| `tools/rounding.py` gives inputs to the kernel by their place, not by their name | If `kernel(b, a)` lists its inputs in another order than `inputs`, the limit is for the wrong ranges. In our example it's "proved" that the error is at most 0.00015, and it can be 0.05 | Run, up to "proved" |
| The translation into Lean mixes up names | If a loop variable or a name inside an `if` is also a constant of the file, or a function or constant is defined twice, the claim can be about something else than the Python | Run: we got claims where the Python versions differ and the two sides in Lean don't. We didn't run a proving agent on them |
| The translation is only compared with Python on rows of up to 4 numbers in most tests | A mistake that only shows in longer rows isn't noticed. Examples: `~` on Python's own `True`, and `x if ... else 1.0` where `x` is a table | Translations run, sizes by reading the code |
| The check of the pass `skip_masked` only looks if a test for infinity is there, not if it's the right one | It accepts a pass that tests the wrong thing | Run, with two wrong tests |
| If a pass crashes, the compiler goes on without it, and no check notices | The answer can be "follows the rules" although the pass did nothing for some programs | Run, when our own check crashed by accident |
| That check also leaves out number types in positions | A position that gets too large for its type isn't noticed | By reading the code |
| A fact given with `known(...)` in a rounding question is assumed | The answer says "PROVED" first, and only later that the fact wasn't proved | By reading the code |
| The plain words in `claim.toml` have no fingerprint | Someone could change them while an agent works, and only the Lean claim is compared | By reading the code |

**What isn't affected, as far as we have checked**
- **The 23 claims.** 19 were written by hand, so the translation has nothing to do with them. The repaired translation gives the same claims for the other
  four. Lean still has to compare those with the Python on long rows.
- **The published rounding limits.** All kernels in this repo list their inputs in the right order.
- **`skip_masked` in 57 programs.** With an exact comparison, the 37 that we ran again have the right test. The other 20 are still to come.

## What these numbers leave out

- **Success rate.** All rounds counted, also repeats and claims that aren't in the list, there were 46. 44 ended with a proof or a
  counterexample on the first try and one on the second. We stopped one. These too were claims we picked. [Every round](../evidence/rounds.csv)
- **Rules for agents.** An agent may only read its own folder and Lean's library, but nothing stops it. In 18 rounds it also touched something
  else, mostly its own helper scripts and lists of folders. We looked through these calls, and none opens a finished proof.
- **Effort.** A round read 15,000 to 130,000 new tokens and wrote 2,000 to 80,000. The median was about 40,000 and 7,000.
- **Comparison.** We haven't tried the same claims without Lean's feedback, or with an automatic prover.

## What you have to trust

| Part | Why | How to check it |
|---|---|---|
| Lean | It checks every step. Its small core and a second checker both have to agree | It's used and tested by many others |
| The claim | A correct proof of the wrong claim is worth nothing | Read its `Claim.lean`, and `claim.toml` for what it assumes |
| The definitions in [Model/](../Model) | They say what "sum", "mask" or "rounded" means. About 2,000 lines, and each claim uses a few files | Read the ones it imports |
| The [translation](../tools/translate.py) | It turns a Python question into a claim. Tested, not proved | Compare the claim with the question. It's printed with every answer |
| The [chip rules](../chips) | Measured with small programs, so a case they don't try can differ | Measure your chip, and run the real program on it |
| Our [checker](../tools/check.py) | It looks for gaps, axioms and changed claims. It can't protect itself from someone who can change files in this repo | `python tests/test_check.py`, and run it in a fresh copy of the repo |

You don't have to take the agent's word for anything, or read its proof. But its files are programs that Lean runs. The checker refuses the
ways to run code that we know, and isn't a sandbox.
