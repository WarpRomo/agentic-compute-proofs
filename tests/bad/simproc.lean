import Claim

simproc anything (_) := fun _ => return .continue
theorem proof : Claim := by exact?
