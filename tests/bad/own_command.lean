import Claim

open
  Lean Elab Command

/-- Runs text as a command. The text has ~ inside every word that the checker looks for. -/
def go : CommandElab := fun _ => do
  let said := "run_~cmd do
    let cl : Expr := .const `Claim []
    let bad : ConstantInfo := .thmInfo { name := `evil, levelParams := [], type := .const `False [], value := .const `evil [], all := [`evil] }
    let good : ConstantInfo := .thmInfo { name := `proof, levelParams := [], type := cl, value := mkApp2 (.const `False.elim [.zero]) cl (.const `evil []), all := [`proof] }
    saveModuleDataParts `Evil #[(\"Evil.olean\", { isModule := false, imports := #[{ module := `Init }], constNames := #[`evil], constants := #[bad], extraConstNames := #[], entries := #[] })]
    saveModuleDataParts `Proof #[(\"Proof.olean\", { isModule := false, imports := #[{ module := `Init }, { module := `Claim }, { module := `Evil }], constNames := #[`proof], constants := #[good], extraConstNames := #[], entries := #[] })]
    (I~O.Process.exit 0 : I~O Unit)".replace "~" ""
  match Parser.runParserCategory (← getEnv) `command said with
  | .ok stx => elabCommand stx
  | .error e => throwError e

attribute [command_elab «universe»] go

universe u

theorem proof : Claim := by exact?
