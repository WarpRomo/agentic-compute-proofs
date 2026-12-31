import Model.Blocks
import Lean.Data.Json

/-! Checks which blocks a pass skips. Reads the masks and formulas that `bridge/masks.py` or `bridge/walk.py`
wrote, works out the formula with the proved `possible`, and compares the two at every place there is. If
they always agree, the pass skips exactly what the rule allows. We trust the reading and writing.

    lake env lean --run bridge/CompareMasks.lean MASKS.jsonl -/

open Lean ComputeProofs.Blocks

partial def readPlace (x : Json) : Except String Place := do
  let x ← x.getArr?
  let get (i : ℕ) := readPlace (x.getD i .null)
  match ← (x.getD 0 .null).getStr? with
  | "num" => pure (.num (← (x.getD 1 .null).getInt?))
  | "loop" => pure (.loop (← (x.getD 1 .null).getNat?) (← (x.getD 2 .null).getNat?))
  | "add" => pure (.add (← get 1) (← get 2))
  | "mul" => pure (.mul (← get 1) (← get 2))
  | other => throw s!"no such position: {other}"

partial def readMask (x : Json) : Except String Mask := do
  let x ← x.getArr?
  let get (i : ℕ) := readMask (x.getD i .null)
  let place (i : ℕ) := readPlace (x.getD i .null)
  match ← (x.getD 0 .null).getStr? with
  | "less" => pure (.less (← place 1) (← place 2))
  | "and" => pure (.and (← get 1) (← get 2))
  | "or" => pure (.or (← get 1) (← get 2))
  | "not" => pure (.not (← get 1))
  | "choose" => pure (.choose (← get 1) (← get 2) (← get 3))
  | "memory" => pure (.memory (← (x.getD 1 .null).getStr?) (← place 2))
  | "always" => pure (.always (← (x.getD 1 .null).getBool?))
  | other => throw s!"no such mask: {other}"

/-- The loops in a formula. -/
def loopsIn : Mask → List ℕ
  | .less a b => a.loops ++ b.loops
  | .and a b | .or a b => loopsIn a ++ loopsIn b
  | .not a => loopsIn a
  | .choose c a b => loopsIn c ++ loopsIn a ++ loopsIn b
  | .memory _ p => p.loops
  | .always _ => []

/-- The one kind of memory we know: a single flag at a fixed place. -/
def flagsIn : Mask → Except String (List (String × ℤ))
  | .less .. | .always _ => pure []
  | .and a b | .or a b => do pure ((← flagsIn a) ++ (← flagsIn b))
  | .not a => flagsIn a
  | .choose c a b => do pure ((← flagsIn c) ++ (← flagsIn a) ++ (← flagsIn b))
  | .memory name (.num z) => pure [(name, z)]
  | .memory .. => throw "a mask that is read from memory"

/-- The first place where two formulas differ, going through all steps of all loops and all flags. -/
partial def differ (a b : Mask) (loops : List (ℕ × ℕ)) (flags : List (String × ℤ))
    (at_ : List (ℕ × ℤ) := []) (on : List (String × ℤ) := []) : Option (List (ℕ × ℤ)) × ℕ :=
  match loops, flags with
  | (id, size) :: loops, _ => Id.run do
    let mut count := 0
    for i in [0:size] do
      let (found, n) := differ a b loops flags ((id, i) :: at_) on
      count := count + n
      if found.isSome then return (found, count)
    return (none, count)
  | [], flag :: flags =>
    let (found, n) := differ a b [] flags at_ on
    if found.isSome then (found, n)
    else
      let (found, m) := differ a b [] flags at_ (flag :: on)
      (found, n + m)
  | [], [] =>
    let spot : Spot := ⟨fun id => (at_.lookup id).getD 0, fun _ => 0⟩
    let memory := fun name z => on.contains (name, z)
    (if a.holds memory spot == b.holds memory spot then none else some at_, 1)

/-- Nothing if the pass is right about this kernel, and how many places that took. -/
def judge (line : String) : Except String (Option String × ℕ) := do
  let x ← Json.parse line
  let mask ← readMask (← x.getObjVal? "mask")
  let needed ← readMask (← x.getObjVal? "needed")
  let block ← (← (← x.getObjVal? "block").getArr?).toList.mapM (·.getNat?)
  let sizes ← (← (← x.getObjVal? "loops").getArr?).toList.mapM fun p => do
    let p ← p.getArr?
    pure (← (p.getD 0 .null).getNat?, ← (p.getD 1 .null).getNat?)
  let rule := possible block true mask
  let used := loopsIn rule ++ loopsIn needed
  if used.any block.contains then throw "a formula that uses the block's own loops"
  if used.any fun id => (sizes.lookup id).isNone then throw "a loop without a size"
  if rule = needed then return (none, 0)  -- word for word
  let flags := ((← flagsIn rule) ++ (← flagsIn needed)).eraseDups
  let (found, count) := differ rule needed (sizes.filter fun p => used.contains p.1) flags
  pure (found.map fun at_ => s!"the pass and the rule disagree at {at_}", count)

def main (args : List String) : IO UInt32 := do
  let mut good := 0
  let mut bad := 0
  let mut unclear := 0
  let mut places := 0
  let mut skips := 0  -- a mask that is only copied says nothing about skipping
  for line in ← IO.FS.lines (args.headD "masks.jsonl") do
    if let .ok why := Json.parse line >>= (·.getObjVal? "unclear") then
      unclear := unclear + 1
      IO.println s!"can't tell: {why.compress}"
      continue
    if let .ok why := Json.parse line >>= (·.getObjVal? "wrong") then
      bad := bad + 1
      IO.println s!"{why.compress}"
      continue
    match judge line with
    | .ok (none, n) =>
      good := good + 1
      places := places + n
      if let .ok kind := Json.parse line >>= (·.getObjVal? "kind") then
        if kind != .str "note" then skips := skips + 1
    | .ok (some why, _) => bad := bad + 1; IO.println s!"{why}: {line.take 300}"
    | .error why => unclear := unclear + 1; IO.println s!"can't tell: {why}"
  IO.println s!"{good} formulas agree with the rule, word for word or at each of {places} places, {bad} didn't"
  return if bad > 0 then 1 else if unclear > 0 || skips == 0 then 2 else 0
