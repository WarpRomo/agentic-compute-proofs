import Model.Loops
import Lean.Data.Json

/-! Checks each result of the Python pass. Reads the graphs that `bridge/graphs.py` wrote, makes the same
splits with `Loops.pass`, and compares the outcome with the graph from Python, node by node. If they are
equal, what is proved about `Loops.pass` holds for this result. We trust the reading and writing of graphs.

    lake env lean --run bridge/Compare.lean GRAPHS.jsonl -/

open Lean ComputeProofs.Loops

def readGraph (nodes : Array Json) : Except String Graph := do
  let mut done : Array Graph := #[]
  for node in nodes do
    let x ← node.getArr?
    let get (i : ℕ) : Except String Graph := do
      let n ← (x.getD i .null).getNat?
      match done[n]? with
      | some g => pure g
      | none => throw s!"node {n} comes too late"
    done := done.push (← match ← (x.getD 0 .null).getStr? with
      | "num" => pure (Graph.num (← (x.getD 1 .null).getInt?))
      | "at" => pure (Graph.at (← (x.getD 1 .null).getNat?))
      | "none" => pure Graph.none
      | "op" => pure (Graph.op (← (x.getD 1 .null).getStr?) (← get 2) (← get 3))
      | "loop" => pure (Graph.loop (← (x.getD 1 .null).getNat?) (← (x.getD 2 .null).getNat?) (← get 3))
      | other => throw s!"no such node: {other}")
  match done.back? with
  | some g => pure g
  | none => throw "an empty graph"

def same (line : String) : Except String Bool := do
  let x ← Json.parse line
  let cuts ← (← (← x.getObjVal? "cuts").getArr?).toList.mapM fun c => do
    let c ← c.getArr?
    pure (← (c.getD 0 .null).getNat?, ← (c.getD 1 .null).getNat?, ← (c.getD 2 .null).getNat?)
  let before ← readGraph (← (← x.getObjVal? "before").getArr?)
  let after ← readGraph (← (← x.getObjVal? "after").getArr?)
  match pass cuts before with
  | some mine => pure (mine = after)
  | none => throw "the model says that this split isn't allowed"

def main (args : List String) : IO UInt32 := do
  let mut good := 0
  let mut bad := 0
  let mut unclear := 0
  for line in ← IO.FS.lines (args.headD "graphs.jsonl") do
    if let .ok why := Json.parse line >>= (·.getObjVal? "unclear") then
      unclear := unclear + 1
      IO.println s!"can't tell: {why.compress}"
      continue
    match same line with
    | .ok true => good := good + 1
    | .ok false => bad := bad + 1; IO.println s!"different: {line.take 300}"
    | .error why => bad := bad + 1; IO.println s!"{why}: {line.take 300}"
  IO.println s!"{good} graphs came out the same, {bad} didn't"
  return if bad > 0 then 1 else if unclear > 0 || good == 0 then 2 else 0
