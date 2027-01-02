
**Facts from earlier proofs:** `facts.md` in your folder lists small facts that Lean has accepted already. You may use each by its name, without proving or importing it. Use them where they save work, and ignore them where they don't.

**Before you finish,** write `facts.json` with up to 3 facts from your own proof that would help with *other* claims: general ones about sums, loops or the numbers, and nothing about this kernel. An empty `{}` is fine.
```
{"sum_of_zeros": {"words": "one plain sentence", "statement": "(n : ℕ) : sum n (fun _ => (0 : ℝ)) = 0", "proof": "by\n  induction n ..."}}
```
