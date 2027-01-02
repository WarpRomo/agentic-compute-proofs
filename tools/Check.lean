import Lean

/-! Looks inside finished Lean files. It reads them as data and runs none of their code or notation.

    lean --run tools/Check.lean MODULE THEOREM[=CLAIM] ...

`THEOREM=not:CLAIM` checks that the theorem says the claim is false.

For every theorem it prints which axioms it rests on besides Lean's usual three. With `=CLAIM` it also checks that the theorem
states exactly that claim. Prints one line of JSON per theorem, with what the module itself imports. -/

open Lean

/-- Every axiom that these theorems rest on, together. We walk through everything they use
ourselves, and don't believe any list of axioms that a file brings along. -/
partial def walk (env : Environment) (todo : Array Name) (seen : Std.HashSet Name)
    (axioms : Array Name) : Array Name :=
  match todo.back? with
  | none => axioms
  | some name =>
    let todo := todo.pop
    if seen.contains name then walk env todo seen axioms
    else match env.checked.get.find? name with
      | none => walk env todo (seen.insert name) (axioms.push (`missing ++ name))
      | some info =>
        let uses := info.type.getUsedConstants ++
          ((info.value? (allowOpaque := true)).map (·.getUsedConstants)).getD #[] ++
          (match info with | .inductInfo i => i.ctors.toArray | _ => #[])
        walk env (todo ++ uses) (seen.insert name)
          (if info matches .axiomInfo _ then axioms.push name else axioms)

def usual : Array Name := #[`propext, `Classical.choice, `Quot.sound]

def problem (env : Environment) (name : Name) (claim : Option (Name × Bool)) : Option String :=
  match env.find? name with
  | none => some "there is no such theorem"
  | some (.thmInfo t) => match claim with
    | none => none
    | some (c, holds) =>
      let wanted := if holds then .const c [] else mkApp (.const ``Not []) (.const c [])
      if (env.find? c).isNone then some s!"there is no claim {c}"
      else if t.type == wanted then none
      else some s!"it doesn't state exactly {if holds then "" else "¬ "}{c}"
  | some _ => some "it isn't a theorem"

unsafe def main (args : List String) : IO UInt32 := do
  let module :: words := args | throw <| IO.userError "give a module and theorems"
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := module.toName }] {} (loadExts := false)
  let imports := ((env.getModuleIdx? module.toName).bind fun i => env.header.moduleData[i.toNat]?).elim #[] (·.imports.map (·.module.toString))
  let asked := words.map fun word => match word.splitOn "=" with
    | [a, b] => (a.toName, some (match b.splitOn "not:" with
      | [_, c] => (c.toName, false)
      | _ => (b.toName, true)))
    | _ => (word.toName, none)
  -- One walk for all is much faster than one for each. Only look at each if something is wrong.
  let all := walk env (asked.map (·.1)).toArray {} #[]
  let fine := all.all usual.contains
  for (name, claim) in asked do
    let extra := if fine then #[] else (walk env #[name] {} #[]).filter (!usual.contains ·)
    IO.println (Json.mkObj [("imports", toJson imports), ("theorem", toJson name.toString),
      ("problem", toJson (problem env name claim)),
      ("axioms", toJson (all.map (·.toString))),
      ("extra axioms", toJson (extra.map (·.toString)))]).compress
  return 0
