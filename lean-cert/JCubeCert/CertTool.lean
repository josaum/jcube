import Lean
import JCubeCert

open Lean

/-!
  `jcube-cert`: Zero-Axiom Proof-Cone Extractor & Manifest Generator (`10` roots).
-/

private def roots : Array Name := #[
  `JCubeCert.DDP.v6_ddp_shard_bounds,
  `JCubeCert.DDP.v6_ddp_shard_disjoint,
  `JCubeCert.DDP.v6_ddp_shard_complete,
  `JCubeCert.DDP.v6_ddp_shard_unique,
  `JCubeCert.DDP.v6_ddp_small_total_tail,
  `JCubeCert.DDP.v6_balanced_shard_bounds,
  `JCubeCert.DDP.v6_balanced_shard_disjoint,
  `JCubeCert.DDP.v6_balanced_shard_complete,
  `JCubeCert.DDP.v6_balanced_shard_unique,
  `JCubeCert.DDP.v6_int4_emb128_no_int32_overflow
]

private partial def exprDeps (e : Expr) (acc : Array Name) : Array Name :=
  match e with
  | .const n _ => acc.push n
  | .app f a => exprDeps a (exprDeps f acc)
  | .lam _ t b _ => exprDeps b (exprDeps t acc)
  | .forallE _ t b _ => exprDeps b (exprDeps t acc)
  | .letE _ t v b _ => exprDeps b (exprDeps v (exprDeps t acc))
  | .mdata _ b => exprDeps b acc
  | .proj s _ b => exprDeps b (acc.push s)
  | .lit (.natVal _) => acc.push `Nat
  | .lit (.strVal _) => acc.push `String
  | _ => acc

private def collectDeps (c : ConstantInfo) : Array Name := Id.run do
  let mut out : Array Name := exprDeps c.type #[]
  if let some v := c.value? (allowOpaque := true) then
    out := exprDeps v out
  match c with
  | .inductInfo iv =>
    for n in iv.all do out := out.push n
    for n in iv.ctors do out := out.push n
  | .ctorInfo cv => out := out.push cv.induct
  | .recInfo rv =>
    for n in rv.all do out := out.push n
    for r in rv.rules do
      out := out.push r.ctor
      out := exprDeps r.rhs out
  | _ => pure ()
  out

private partial def dfs (env : Environment) (n : Name)
    (visited : NameHashSet) (order : Array Name) : IO (NameHashSet × Array Name) := do
  if visited.contains n then return (visited, order)
  let visited := visited.insert n
  let some c := env.find? n | throw <| IO.userError s!"missing constant {n}"
  let mut vis := visited
  let mut ord := order
  for d in collectDeps c do
    if d != n then
      let (v', o') ← dfs env d vis ord
      vis := v'
      ord := o'
  return (vis, ord.push n)

def main (_args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `JCubeCert }] {} (loadExts := false)
  let mut vis : NameHashSet := {}
  let mut ord : Array Name := #[]
  for r in roots do
    let (v', o') ← dfs env r vis ord
    vis := v'
    ord := o'

  let mut cs : Array ConstantInfo := #[]
  let mut badCs : Array ConstantInfo := #[]
  let mut badChanged : Nat := 0
  let badTarget := `JCubeCert.DDP.v6_ddp_shard_complete

  for name in ord do
    let some c := env.find? name | throw <| IO.userError s!"missing {name}"
    if c.isAxiom then throw <| IO.userError s!"FORBIDDEN AXIOM IN CONE: {name}"
    if c.isUnsafe then throw <| IO.userError s!"FORBIDDEN UNSAFE DECL IN CONE: {name}"
    cs := cs.push c
    if name == badTarget then
      let .thmInfo t := c | throw <| IO.userError "badTarget not a theorem"
      badCs := badCs.push (.thmInfo { t with value := t.type })
      badChanged := badChanged + 1
    else
      badCs := badCs.push c

  if badChanged != 1 then
    throw <| IO.userError s!"expected 1 negative-control substitution, got {badChanged}"

  let m : ModuleData := {
    isModule := false
    imports := #[]
    constNames := ord
    constants := cs
    extraConstNames := #[]
    entries := #[]
  }
  IO.FS.createDirAll "certs"
  saveModuleData "certs/JCubeCertCone.olean" `JCubeCertCone m
  saveModuleData "certs/JCubeCertBad.olean" `JCubeCertBad { m with constants := badCs }

  let rootNamesJson := "[" ++ String.intercalate ", " (roots.toList.map fun n => s!"\"{n}\"") ++ "]"
  let json :=
    "{\n" ++
    "  \"source\": \"jcube Lean 4.37.1 JCubeCert (0 Mathlib, 0 axioms)\",\n" ++
    s!"  \"cone_declarations\": {cs.size},\n" ++
    s!"  \"root_theorem_count\": {roots.size},\n" ++
    s!"  \"root_theorems\": {rootNamesJson},\n" ++
    "  \"axioms\": 0,\n" ++
    "  \"unsafe\": 0,\n" ++
    "  \"emb128_int4_g64_max_acc\": 130048\n" ++
    "}\n"
  IO.FS.writeFile "certs/jcube_cert_manifest.json" json

  IO.println s!"Saved {cs.size} declarations ({roots.size} root theorems, 0 imports, 0 axioms, 0 unsafe)."
  IO.println "  Cone     -> certs/JCubeCertCone.olean"
  IO.println "  Tamper   -> certs/JCubeCertBad.olean"
  IO.println "  Manifest -> certs/jcube_cert_manifest.json"
