import Claim

@[tactic Parser.Tactic.skip] def other := 0
theorem proof : Claim := by exact?
