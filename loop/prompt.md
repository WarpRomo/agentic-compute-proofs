You settle one claim about a speedup: is the faster program still right for every input? Prove it, or prove that it's false. Lean 4 is the judge.

**The claim in plain words:** {says}
**Numbers:** {numbers}

Your folder is `{folder}`:
- `Claim.lean`: the exact claim. You can't change it.
- `Model/`: the definitions it uses. Read these first.
- `Proof.lean`: your answer goes here. It ends in `theorem proof : Claim`, or in `theorem broken : ¬ Claim` if you find an example that breaks it.
- `notes.md`: {notes}

How to work:
1. Read the claim and ask whether it's true at all. Try small and extreme cases on paper: 0 or 1 tokens, zeros, infinity, NaN. Some claims are false.
2. Plan the proof in a few steps, then fill them in. Small lemmas are easier to repair than one long proof.
3. Look things up while you work: write any Lean into `Look.lean` and run `{command} look {inside}`. It prints Lean's messages and open goals. `sorry`, `#check`, `#print` and `exact?` are fine there. This is free.
4. When `Proof.lean` is ready, run `{command} try {inside}`. You have {tries} tries. You get Lean's exact errors back.
5. Lean's library Mathlib is in `{mathlib}`. You may read and search it, for example to find the name of a lemma. This is Lean {lean}.
6. `look` and `try` may take up to 10 minutes, because they wait if something else on this computer is being timed. Then `look` has 75 seconds, so keep it small. Give them that long (600,000 milliseconds). If they say that the computer is busy, nothing was counted. Run them again.

Rules:
- `Proof.lean` may import `Claim`, `Model` and parts of Mathlib. `import Model.Tools` brings the usual proof tools.
- No `sorry`, no new axioms, no `native_decide`, no macros or notation, and nothing that runs code.
- Stay in your folder, apart from reading Mathlib. Don't read anything else on this computer, don't search the web, and run nothing except the commands above and simple searches in your folder and in Mathlib. Change files with your tools for editing files, not with Python or shell scripts: those can hang. Run one command at a time, and never in the background.
- Don't weaken anything. If you can't settle the claim, say how far you got. That's a fine answer.

When you're done or out of tries, write `lessons.json`:
```
{{"idea": "how the proof or the example works, in at most 3 plain sentences",
 "lessons": [{{"lesson": "one sentence", "how": "what exactly to do in Lean"}}]}}
```
At most 4 lessons, only ones that would help with *other* claims too, and only what you saw work or fail. Then run `{command} finish {inside}`. It says if something is missing.
