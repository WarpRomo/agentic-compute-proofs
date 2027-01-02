import Claim

def text := s!"{(by run_tac pure () : Nat)}"
theorem proof : Claim := by exact?
