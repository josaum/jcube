#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CERT_DIR="$ROOT/lean-cert"
export PATH="$HOME/.elan/bin:$PATH"

LEANBC="${LEANBC:-}"
if [[ -z "$LEANBC" ]]; then
  if command -v leanbc >/dev/null 2>&1; then
    LEANBC="$(command -v leanbc)"
  elif [[ -x "$ROOT/../PG32/.tools/leanbc/target/release/leanbc" ]]; then
    LEANBC="$ROOT/../PG32/.tools/leanbc/target/release/leanbc"
  fi
fi

echo "=== [1/4] jcube JCubeCert Lean 4.37.1 build (zero Mathlib) ==="
(cd "$CERT_DIR" && lake build)

echo "=== [2/4] Zero-Axiom Gate (10 root theorems) ==="
AXIOM_OUT="$(cd "$CERT_DIR" && lake env lean JCubeCert/AxiomGate.lean 2>&1)"
echo "$AXIOM_OUT"
if echo "$AXIOM_OUT" | grep -qE "depends on axioms:"; then
  echo "FAIL: Forbidden axiom detected in JCubeCert!" >&2
  exit 1
fi
ROOT_OK="$(echo "$AXIOM_OUT" | grep -c "does not depend on any axioms")"
test "$ROOT_OK" -eq 10
echo "[PASS] $ROOT_OK / 10 root theorems depend on ZERO axioms."

echo "=== [3/4] Proof-Cone Slicing & Manifest ==="
(cd "$CERT_DIR" && lake exe jcube-cert)

echo "=== [4/4] Independent Rust leanbc Verification + Tamper Test ==="
if [[ -n "$LEANBC" && -x "$LEANBC" ]]; then
  "$LEANBC" compile "$CERT_DIR/certs/JCubeCertCone.olean" -o "$CERT_DIR/certs/JCubeCertCone.lbc" --no-imports
  CHECK_OUT="$("$LEANBC" check "$CERT_DIR/certs/JCubeCertCone.lbc" 2>&1)"
  echo "$CHECK_OUT"
  echo "$CHECK_OUT" | grep -q "VERIFIED OK"
  echo "$CHECK_OUT" | grep -q "axioms=0 unsafe=0 sorry_tainted=0"
  if "$LEANBC" check "$CERT_DIR/certs/JCubeCertBad.olean" >/dev/null 2>&1; then
    echo "FAIL: leanbc accepted tampered JCubeCert cone!" >&2
    exit 1
  fi
  echo "[PASS] leanbc accepted good cone and rejected tampered control."
else
  echo "[WARN] leanbc not found; skipping Rust bytecode check."
fi
