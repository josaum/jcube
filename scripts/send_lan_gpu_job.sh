#!/usr/bin/env bash
# Stage JCUBE V6 and submit a GPU job to the Darwin lab strictly over LAN (192.168.3.0/24 / feth110).
#
# Never touches tail21cbc4.ts.net; enforces Tailscale isolation (dionisio.ca@gmail.com only),
# checks feth110/Local-Network reachability, guards against busy GPUs on the target node,
# stages compact Parquet + source to OrangeFS (/orangefs/beagle-memory-lab/jcube), and
# submits a Kueue GPU Job (or direct SSH fallback) gated by --check-image.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TMPL="${REPO_ROOT}/deploy/k8s-lan-r770-job.yaml"

MODE="k8s"
TARGET="r770"
NAMESPACE="beagle"
QUEUE="hpc-training"
STAGE="smoke"
PARQUET_PATH="${REPO_ROOT}/data/jcube_graph_v6_gho_bradesco.parquet"
ONTOLOGY_PATH="${REPO_ROOT}/data/ontology_nodes.parquet"
# use_compile off: the L4 image is not guaranteed to have a working Triton,
# and a compile failure aborts before any checkpoint. num_workers 0 keeps the
# 2.8M-node graph from being forked into the 64Gi cgroup. tgn_on_gpu off:
# TGN is disabled for epochs 0-1 (tgn_from_epoch=2) but still allocates.
TRAIN_CONFIG='{"hospital_filter":"GHO-BRADESCO","epochs":2,"use_compile":false,"num_workers":0,"tgn_on_gpu":false}'
MIN_FREE_GB="32"
IMAGE="192.168.3.207:5003/sounio/pytorch-rdma:2.7.1-cuda12.8-rdma"
WORKSPACE_HOST_PATH="/orangefs/beagle-memory-lab/jcube"
KUBECONFIG_PATH="${KUBECONFIG_LAB:-${KUBECONFIG:-$HOME/.kube/config-sounio}}"
RUNTIME_CLASS="nvidia"
GPU_COUNT="1"
CPU_REQUEST="4"
CPU_LIMIT="16"
MEM_REQUEST="24Gi"
MEM_LIMIT="64Gi"
SHM_SIZE="8Gi"
NCCL_IFNAME="vmbr210"
JOB_NAME="jcube-v6-${STAGE}-$(date +%Y%m%d-%H%M%S)"
JOB_NAME_EXPLICIT=0
CHECK_LAN=0
DRY_RUN=0
FORCE=0
NATIVE_LIB_PATH=""
NATIVE_LIB_SHA256=""

usage() {
  cat <<'EOF'
send_lan_gpu_job.sh — stage & submit JCUBE V6 GPU jobs to Darwin lab over LAN

  --mode k8s|ssh         Submission mode (default: k8s via Kueue at 192.168.3.168:6443)
  --target TARGET        r770 | r740 | 5860 | any (default: r770)
  --namespace NS         Kubernetes namespace (default: beagle)
  --queue QUEUE          Kueue LocalQueue: hpc-training | hpc-batch (default: hpc-training)
  --stage STAGE          bootstrap | check | smoke | ab | train (default: smoke)
  --parquet FILE         Local Parquet edges path (default: data/jcube_graph_v6_gho_bradesco.parquet)
  --ontology FILE        Local Parquet ontology path (default: data/ontology_nodes.parquet)
  --config JSON          JSON overrides for V6Config (default: '{"hospital_filter":"GHO-BRADESCO","epochs":2}')
  --min-free-gb N        Minimum free GB guard on /workspace/artifacts (default: 32)
  --name NAME            Job name override
  --image IMAGE          Container image (default: 192.168.3.207:5003/sounio/pytorch-rdma:2.7.1-cuda12.8-rdma)
  --native-lib FILE      Stage a target-compatible Linux .so and require Rust graph kernels (V7 only)
  --workspace PATH       Lab OrangeFS workspace path (default: /orangefs/beagle-memory-lab/jcube)
  --check-lan            Run Tailscale isolation + LAN socket reachability check and exit
  --dry-run              Print staging commands & rendered Kueue YAML without network access
  --force                Submit even if nvidia-smi shows an active compute process on target
  -h, --help             Show this help
EOF
  exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --namespace) NAMESPACE="$2"; shift 2 ;;
    --queue) QUEUE="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --parquet) PARQUET_PATH="$2"; shift 2 ;;
    --ontology) ONTOLOGY_PATH="$2"; shift 2 ;;
    --config) TRAIN_CONFIG="$2"; shift 2 ;;
    --min-free-gb) MIN_FREE_GB="$2"; shift 2 ;;
    --name) JOB_NAME="$2"; JOB_NAME_EXPLICIT=1; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --native-lib) NATIVE_LIB_PATH="$2"; shift 2 ;;
    --workspace) WORKSPACE_HOST_PATH="$2"; shift 2 ;;
    --check-lan) CHECK_LAN=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage 1 ;;
  esac
done

case "$MODE" in
  k8s|ssh) ;;
  *) echo "ERROR: invalid --mode '$MODE' (expected k8s or ssh)" >&2; exit 2 ;;
esac

case "$STAGE" in
  bootstrap|check|smoke|ab|train) ;;
  *) echo "ERROR: invalid --stage '$STAGE' (expected bootstrap|check|smoke|ab|train)" >&2; exit 2 ;;
esac

PIPELINE="$(
  TRAIN_CONFIG="$TRAIN_CONFIG" python3 - <<'PY'
import json
import os
print(json.loads(os.environ["TRAIN_CONFIG"]).get("pipeline", "v6"))
PY
)"
if [[ "$PIPELINE" != "v6" && "$PIPELINE" != "v7" ]]; then
  echo "ERROR: pipeline must be v6 or v7 (got ${PIPELINE})" >&2
  exit 2
fi
if [[ -n "$NATIVE_LIB_PATH" ]]; then
  if [[ "$PIPELINE" != "v7" ]]; then
    echo "ERROR: --native-lib requires pipeline=v7 in --config" >&2
    exit 2
  fi
  NATIVE_LIB_SHA256="$(NATIVE_LIB_PATH="$NATIVE_LIB_PATH" python3 - <<'PY'
import hashlib
import os
from pathlib import Path

path = Path(os.environ["NATIVE_LIB_PATH"])
if not path.is_file():
    raise SystemExit(f"missing native library: {path}")
with path.open("rb") as handle:
    if handle.read(4) != b"\x7fELF":
        raise SystemExit("--native-lib must be a Linux ELF library built for the target, not a macOS library")
    handle.seek(0)
    print(hashlib.file_digest(handle, "sha256").hexdigest())
PY
)"
fi
if [[ "$JOB_NAME_EXPLICIT" -eq 0 ]]; then
  JOB_NAME="jcube-${PIPELINE}-${STAGE}-$(date +%Y%m%d-%H%M%S)"
fi
JOB_NAME="$(echo "$JOB_NAME" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9-]+/-/g; s/^-|-$//g' | cut -c1-63)"

case "$TARGET" in
  r770|l4)
    NODE_HOSTNAME="r770-proxmox"
    SSH_HOST="pve-r770"
    TARGET_IP="192.168.3.228"
    ;;
  r740|a5000|rtx8000)
    NODE_HOSTNAME="r740-proxmox"
    SSH_HOST="pve-r740"
    TARGET_IP="192.168.3.168"
    ;;
  5860|ada|rtx4000)
    NODE_HOSTNAME="5860-proxmox"
    SSH_HOST="pve-5860"
    TARGET_IP="192.168.3.207"
    ;;
  any|batch)
    NODE_HOSTNAME=""
    SSH_HOST="pve-r770"
    TARGET_IP="192.168.3.228"
    ;;
  *)
    echo "ERROR: unknown --target '$TARGET' (expected r770|r740|5860|any)" >&2
    exit 2
    ;;
esac

if [[ -n "$NODE_HOSTNAME" ]]; then
  NODE_SELECTOR_BLOCK=$'      nodeSelector:\n        kubernetes.io/hostname: '"$NODE_HOSTNAME"
else
  NODE_SELECTOR_BLOCK=$'      nodeSelector:\n        sounio.dev/pool: gpu-batch'
fi

EFFECTIVE_CONFIG="$(
  STAGE="$STAGE" TRAIN_CONFIG="$TRAIN_CONFIG" NATIVE_LIB_SHA256="$NATIVE_LIB_SHA256" python3 - <<'PY'
import json
import os
stage = os.environ["STAGE"]
cfg = json.loads(os.environ["TRAIN_CONFIG"])
if os.environ["NATIVE_LIB_SHA256"]:
    cfg["require_native_graph"] = True
if stage == "ab":
    cfg["lookahead_mode"] = "same_entity"
print(json.dumps(cfg, separators=(",", ":")))
PY
)"

PARQUET_BASENAME="$(basename "$PARQUET_PATH")"
ONTOLOGY_BASENAME="$(basename "$ONTOLOGY_PATH")"

case "$STAGE" in
  smoke) ARTIFACT_SUBDIR="tkg-v6.2-smoke" ;;
  ab)    ARTIFACT_SUBDIR="tkg-v6.2-ab-same-entity" ;;
  *)     ARTIFACT_SUBDIR="tkg-v6.2-train" ;;
esac
if [[ "$PIPELINE" == "v7" ]]; then
  ARTIFACT_SUBDIR="tkg-v7-${STAGE}"
fi

STAGE_SCRIPT="$(
  STAGE="$STAGE" PARQUET_BASENAME="$PARQUET_BASENAME" ONTOLOGY_BASENAME="$ONTOLOGY_BASENAME" \
  ARTIFACT_SUBDIR="$ARTIFACT_SUBDIR" MIN_FREE_GB="$MIN_FREE_GB" EFFECTIVE_CONFIG="$EFFECTIVE_CONFIG" \
  JOB_NAME="$JOB_NAME" NATIVE_LIB_SHA256="$NATIVE_LIB_SHA256" \
  python3 - <<'PY'
import json
import os
import shlex

stage = os.environ["STAGE"]
parquet_name = os.environ["PARQUET_BASENAME"]
onto_name = os.environ["ONTOLOGY_BASENAME"]
artifact_dir = os.environ["ARTIFACT_SUBDIR"]
min_free_gb = os.environ["MIN_FREE_GB"]
cfg_json = os.environ["EFFECTIVE_CONFIG"]
job_name = os.environ["JOB_NAME"]
pipeline = json.loads(cfg_json).get("pipeline", "v6")
overrides = json.loads(cfg_json)
native_sha256 = os.environ["NATIVE_LIB_SHA256"]

lines = [
    "set -euo pipefail",
    "WORKSPACE=\"${WORKSPACE:-/workspace}\"",
    "PY_BIN=\"${PY_BIN:-python3}\"",
    "mkdir -p \"${WORKSPACE}/.pydeps-cu128\" \"${WORKSPACE}/.hf-cache\" \"${WORKSPACE}/artifacts\" \"${WORKSPACE}/logs\"",
    f'LOG="${{WORKSPACE}}/logs/{job_name}.log"',
    'exec > >(tee -a "${LOG}") 2>&1',
    'echo "[log] ${LOG}"',
    "export PYTHONPATH=\"${WORKSPACE}/src:${WORKSPACE}/.pydeps-cu128:${PYTHONPATH:-}\"",
    "export HF_HOME=\"${WORKSPACE}/.hf-cache\"",
    "",
    "# Bootstrap missing pure/CUDA-compatible wheels into OrangeFS cache without touching container torch",
    "if ! \"${PY_BIN}\" -c \"import torch_geometric, pyg_lib, pyarrow, duckdb, transformers, accelerate, safetensors\" >/dev/null 2>&1; then",
    "  TORCH_INFO=$(\"${PY_BIN}\" -c \"import torch; v=torch.__version__; b=v.split('+')[0]; c=v.split('+')[1] if '+' in v else 'cu128'; mm='.'.join(b.split('.')[:2])+'.0'; print(f'{b} {mm} {c}')\")",
    "  read -r TORCH_BASE TORCH_MM CUDA_TAG <<< \"$TORCH_INFO\"",
    "  echo \"[bootstrap] container torch=$TORCH_BASE cuda=$CUDA_TAG -> installing deps into ${WORKSPACE}/.pydeps-cu128\"",
    "  \"${PY_BIN}\" -m pip install --no-cache-dir --target \"${WORKSPACE}/.pydeps-cu128\" \\",
    "    'pyarrow>=23.0.1' 'duckdb>=2.0' 'transformers>=4.40' safetensors \\",
    "    psutil tqdm jinja2 fsspec aiohttp pyparsing requests xxhash \\",
    "    huggingface-hub tokenizers regex pyyaml filelock packaging",
    "  \"${PY_BIN}\" -m pip install --no-cache-dir --no-deps --target \"${WORKSPACE}/.pydeps-cu128\" \\",
    "    torch_geometric accelerate",
    "  \"${PY_BIN}\" -m pip install --no-cache-dir --no-deps --target \"${WORKSPACE}/.pydeps-cu128\" \\",
    "    pyg_lib -f \"https://data.pyg.org/whl/torch-${TORCH_MM}+${CUDA_TAG}.html\" || \\",
    "    \"${PY_BIN}\" -m pip install --no-cache-dir --no-deps --target \"${WORKSPACE}/.pydeps-cu128\" \\",
    "      pyg_lib -f \"https://data.pyg.org/whl/torch-${TORCH_BASE}+${CUDA_TAG}.html\"",
    "fi",
]
if native_sha256:
    native_check = (
        "import json; from event_jepa_cube.native_graph import backend_info; "
        "info=backend_info(); "
        f"assert info['engine']=='rust-graph-v1' and info['library_sha256']=='{native_sha256}', info; "
        "print(json.dumps({'native_graph':info}))"
    )
    lines.extend([
        f'export JCUBE_RUST_LIB_PATH="${{WORKSPACE}}/native/{native_sha256}/libjcube_arrow_ipc.so"',
        'export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"',
        f'"${{PY_BIN}}" -c {shlex.quote(native_check)}',
    ])
lines.extend([
    "",
    "# Mandatory image gate: verify CUDA visibility and pyg_lib C++ sampler",
    "\"${PY_BIN}\" -m event_jepa_cube.train_local --check-image",
])

if stage in ("smoke", "ab", "train") and pipeline == "v7":
    hospital = str(overrides.get("hospital_filter", ""))
    epochs = int(overrides.get("epochs", 1))
    module = "v7_benchmark" if overrides.get("benchmark", False) else "scale_pipeline_v7"
    if overrides.get("benchmark", False):
        artifact_dir += f"-{job_name}"
    lines.extend([
        "",
        (
            "\"${PY_BIN}\" -c \"from event_jepa_cube.train_local import preflight_disk; "
            f"preflight_disk('${{WORKSPACE}}/artifacts/{artifact_dir}', {float(min_free_gb)})\""
        ),
        f"\"${{PY_BIN}}\" -m event_jepa_cube.{module} \\",
        f"  --parquet-path \"${{WORKSPACE}}/data/{parquet_name}\" \\",
        f"  --ontology-path \"${{WORKSPACE}}/data/{onto_name}\" \\",
        f"  --artifact-dir \"${{WORKSPACE}}/artifacts/{artifact_dir}\" \\",
        f"  --hospital-filter {shlex.quote(hospital)} \\",
        f"  --epochs {epochs} \\",
        "  --device cuda \\",
        f"  --config {shlex.quote(cfg_json)}",
    ])
elif stage in ("smoke", "ab", "train"):
    lines.extend([
        "",
        "\"${PY_BIN}\" -m event_jepa_cube.train_local \\",
        f"  --parquet-path \"${{WORKSPACE}}/data/{parquet_name}\" \\",
        f"  --ontology-path \"${{WORKSPACE}}/data/{onto_name}\" \\",
        f"  --artifact-dir \"${{WORKSPACE}}/artifacts/{artifact_dir}\" \\",
        f"  --min-free-gb {shlex.quote(min_free_gb)} \\",
        f"  --config {shlex.quote(cfg_json)}",
    ])

print("\n".join(lines))
PY
)"

STAGE_COMMAND_INDENTED="$(printf '%s\n' "$STAGE_SCRIPT" | sed 's/^/              /')"

ACTIVE_DEADLINE_SECONDS="$(
  TRAIN_CONFIG="$TRAIN_CONFIG" python3 - <<'PY'
import json
import os

cfg = json.loads(os.environ["TRAIN_CONFIG"])
seconds = int(cfg.get("train_seconds") or 0)
# Half an hour after the trainer's own clock, for the final checkpoint.
print(seconds + 1800 if seconds > 0 else 0)
PY
)"

RENDERED_YAML="$(
  TMPL="$TMPL" \
  JOB_NAME="$JOB_NAME" NAMESPACE="$NAMESPACE" QUEUE="$QUEUE" RUNTIME_CLASS="$RUNTIME_CLASS" \
  NODE_SELECTOR_BLOCK="$NODE_SELECTOR_BLOCK" IMAGE="$IMAGE" \
  GPU_COUNT="$GPU_COUNT" CPU_REQUEST="$CPU_REQUEST" CPU_LIMIT="$CPU_LIMIT" \
  MEM_REQUEST="$MEM_REQUEST" MEM_LIMIT="$MEM_LIMIT" SHM_SIZE="$SHM_SIZE" \
  NCCL_IFNAME="$NCCL_IFNAME" WORKSPACE_HOST_PATH="$WORKSPACE_HOST_PATH" \
  STAGE_COMMAND_INDENTED="$STAGE_COMMAND_INDENTED" \
  ACTIVE_DEADLINE_SECONDS="$ACTIVE_DEADLINE_SECONDS" \
  python3 - <<'PY'
import os
from pathlib import Path

text = Path(os.environ["TMPL"]).read_text()
keys = [
    "JOB_NAME", "NAMESPACE", "QUEUE", "RUNTIME_CLASS", "NODE_SELECTOR_BLOCK",
    "IMAGE", "GPU_COUNT", "CPU_REQUEST", "CPU_LIMIT", "MEM_REQUEST",
    "MEM_LIMIT", "SHM_SIZE", "NCCL_IFNAME", "WORKSPACE_HOST_PATH",
    "STAGE_COMMAND_INDENTED",
]
for k in keys:
    text = text.replace("${" + k + "}", os.environ[k])
deadline = int(os.environ.get("ACTIVE_DEADLINE_SECONDS") or "0")
if deadline > 0:
    needle = "  backoffLimit: 0 # Training is not idempotent mid-epoch; fail loudly\n"
    if needle not in text:
        raise SystemExit("job template is missing backoffLimit")
    text = text.replace(needle, needle + f"  activeDeadlineSeconds: {deadline}\n", 1)
print(text, end="" if text.endswith("\n") else "\n")
PY
)"

check_tailscale_isolation() {
  local ts_bin="/Applications/Tailscale.app/Contents/MacOS/Tailscale"
  if [[ -x "$ts_bin" ]]; then
    local suffix=""
    suffix="$("$ts_bin" status --json 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); print((d.get("CurrentTailnet") or {}).get("MagicDNSSuffix",""))' 2>/dev/null || true)"
    if [[ "$suffix" == *"tail21cbc4"* ]]; then
      echo "ERROR: Tailscale profile is switched to restricted tailnet ($suffix). Keep Tailscale strictly on dionisio.ca@gmail.com." >&2
      return 1
    fi
    echo "[ok] Tailscale isolation intact (suffix=${suffix:-none/idle})"
  else
    echo "[ok] Tailscale app CLI absent; skipping Tailscale tailnet check"
  fi
}

check_lan_connectivity() {
  local feth_ip=""
  feth_ip="$(/sbin/ifconfig feth110 2>/dev/null | awk '/inet /{print $2; exit}' || true)"
  if [[ -z "$feth_ip" ]]; then
    echo "ERROR: ZeroTier LAN interface feth110 has no IPv4 address. Check ZeroTier service." >&2
    return 1
  fi
  echo "[ok] feth110 IPv4: $feth_ip"

  local probe_ports="${TARGET_IP}:22"
  if [[ "$MODE" == "k8s" ]]; then
    probe_ports="${probe_ports} 192.168.3.168:6443"
  fi

  PROBE_PORTS="$probe_ports" python3 - <<'PY'
import os
import socket
import sys

ports = os.environ["PROBE_PORTS"].split()
saw_ehostunreach = False
failed = False

for item in ports:
    host, port_s = item.split(":")
    port = int(port_s)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(3.0)
    try:
        rc = s.connect_ex((host, port))
    finally:
        s.close()
    if rc == 0:
        print(f"[ok] LAN TCP connect {host}:{port} -> OPEN")
    else:
        print(f"[fail] LAN TCP connect {host}:{port} -> errno {rc} ({os.strerror(rc)})", file=sys.stderr)
        failed = True
        if rc == 65:
            saw_ehostunreach = True

if saw_ehostunreach:
    print(
        "\nDiagnosed macOS Sequoia Local Network Privacy (NECP) block (errno 65 / No route to host)\n"
        "while feth110 is UP on 192.168.3.0/24.\n"
        "Fix via ONE of these sanctioned options:\n"
        "  1. Enable System Settings -> Privacy & Security -> Local Network -> Antigravity, then re-run.\n"
        "  2. Run directly in your Terminal / iTerm / Ghostty session:\n"
        "       cd ~/projects/jcube && ./scripts/send_lan_gpu_job.sh --target r770 --stage smoke\n",
        file=sys.stderr,
    )
sys.exit(1 if failed else 0)
PY
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "# --- DRY RUN (no network calls) ---"
  echo "# mode=$MODE target=$TARGET (${NODE_HOSTNAME:-gpu-batch} / ssh=$SSH_HOST) queue=$QUEUE stage=$STAGE"
  echo "# rsync src: ${REPO_ROOT}/event_jepa_cube -> ${SSH_HOST}:${WORKSPACE_HOST_PATH}/src/"
  echo "# rsync data: ${PARQUET_PATH} -> ${SSH_HOST}:${WORKSPACE_HOST_PATH}/data/${PARQUET_BASENAME}"
  echo "# rsync onto: ${ONTOLOGY_PATH} -> ${SSH_HOST}:${WORKSPACE_HOST_PATH}/data/${ONTOLOGY_BASENAME}"
  if [[ -n "$NATIVE_LIB_SHA256" ]]; then
    echo "# rsync native: ${NATIVE_LIB_PATH} -> ${SSH_HOST}:${WORKSPACE_HOST_PATH}/native/${NATIVE_LIB_SHA256}/libjcube_arrow_ipc.so"
  fi
  echo "# --- Rendered Kubernetes Manifest ---"
  printf '%s' "$RENDERED_YAML"
  exit 0
fi

check_tailscale_isolation
check_lan_connectivity

if [[ "$CHECK_LAN" -eq 1 ]]; then
  echo "[ok] LAN preflight passed."
  exit 0
fi

if [[ "$STAGE" == "smoke" || "$STAGE" == "ab" || "$STAGE" == "train" ]]; then
  if [[ ! -f "$PARQUET_PATH" ]]; then
    echo "ERROR: missing parquet file: $PARQUET_PATH (run python -m event_jepa_cube.train_local --materialize first)" >&2
    exit 1
  fi
  if [[ ! -f "$ONTOLOGY_PATH" ]]; then
    echo "ERROR: missing ontology file: $ONTOLOGY_PATH (run python -m event_jepa_cube.train_local --materialize first)" >&2
    exit 1
  fi
fi

echo "[check] Inspecting live GPU state on ${SSH_HOST}..."
GPU_STATUS="$(ssh -o ConnectTimeout=5 "$SSH_HOST" 'nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader')"
GPU_APPS="$(ssh -o ConnectTimeout=5 "$SSH_HOST" 'nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader' || true)"
echo "$GPU_STATUS" | sed 's/^/  [gpu] /'

if [[ -n "${GPU_APPS//[[:space:]]/}" ]]; then
  echo "  [apps] active compute processes on ${SSH_HOST}:"
  echo "$GPU_APPS" | sed 's/^/    /'
  BUSY_MB="$(echo "$GPU_APPS" | awk -F',' '{gsub(/[^0-9]/,"",$3); sum += ($3==""?0:$3)} END {print sum+0}')"
  if [[ "$BUSY_MB" -gt 1024 && "$FORCE" -eq 0 ]]; then
    echo "ERROR: ${SSH_HOST} GPU has ${BUSY_MB} MiB held by active compute apps. Wait for completion or pass --force." >&2
    exit 1
  fi
else
  echo "  [apps] none (GPU memory free)"
fi

echo "[stage] Preparing ${WORKSPACE_HOST_PATH} on ${SSH_HOST}..."
ssh "$SSH_HOST" "mkdir -p '${WORKSPACE_HOST_PATH}/src' '${WORKSPACE_HOST_PATH}/data' '${WORKSPACE_HOST_PATH}/artifacts' '${WORKSPACE_HOST_PATH}/logs'"

echo "[stage] Syncing JCUBE source to ${SSH_HOST}:${WORKSPACE_HOST_PATH}/src/..."
rsync -az --delete \
  --exclude '.git' --exclude '.venv' --exclude '__pycache__' --exclude '*.pyc' \
  --exclude 'data' --exclude 'rust/target' --exclude 'target' \
  "${REPO_ROOT}/event_jepa_cube" "${REPO_ROOT}/pyproject.toml" "${REPO_ROOT}/README.md" \
  "${SSH_HOST}:${WORKSPACE_HOST_PATH}/src/"

if [[ -n "$NATIVE_LIB_SHA256" ]]; then
  echo "[stage] Syncing native library SHA256=${NATIVE_LIB_SHA256}..."
  ssh "$SSH_HOST" "mkdir -p '${WORKSPACE_HOST_PATH}/native/${NATIVE_LIB_SHA256}'"
  rsync -az "$NATIVE_LIB_PATH" "${SSH_HOST}:${WORKSPACE_HOST_PATH}/native/${NATIVE_LIB_SHA256}/libjcube_arrow_ipc.so"
fi

if [[ "$STAGE" == "smoke" || "$STAGE" == "ab" || "$STAGE" == "train" ]]; then
  echo "[stage] Syncing Parquet data to ${SSH_HOST}:${WORKSPACE_HOST_PATH}/data/..."
  rsync -az "$PARQUET_PATH" "${SSH_HOST}:${WORKSPACE_HOST_PATH}/data/${PARQUET_BASENAME}"
  rsync -az "$ONTOLOGY_PATH" "${SSH_HOST}:${WORKSPACE_HOST_PATH}/data/${ONTOLOGY_BASENAME}"
fi

if [[ "$MODE" == "k8s" ]]; then
  export KUBECONFIG="$KUBECONFIG_PATH"
  echo "[submit] Applying Kueue GPU Job ${NAMESPACE}/${JOB_NAME} (queue=${QUEUE}, target=${TARGET})..."
  printf '%s' "$RENDERED_YAML" | kubectl apply -f -
  echo "[ok] Submitted job/${JOB_NAME} in namespace ${NAMESPACE}"
  echo "Monitor:"
  echo "  KUBECONFIG=$KUBECONFIG kubectl -n $NAMESPACE get job/$JOB_NAME pods -w"
  echo "  KUBECONFIG=$KUBECONFIG kubectl -n $NAMESPACE logs job/$JOB_NAME -f"
else
  echo "[submit] Launching direct SSH job ${JOB_NAME} on ${SSH_HOST}..."
  REMOTE_LOG="${WORKSPACE_HOST_PATH}/logs/${JOB_NAME}.log"
  REMOTE_SCRIPT="${WORKSPACE_HOST_PATH}/logs/${JOB_NAME}.sh"
  printf '%s\n' "$STAGE_SCRIPT" | ssh "$SSH_HOST" "cat > '${REMOTE_SCRIPT}' && chmod +x '${REMOTE_SCRIPT}'"
  ssh "$SSH_HOST" "WORKSPACE='${WORKSPACE_HOST_PATH}' REMOTE_LOG='${REMOTE_LOG}' REMOTE_SCRIPT='${REMOTE_SCRIPT}' bash -lc '
    PY_BIN=\$(command -v python3)
    if [[ -x /scratch/sounio-llm/venv/bin/python ]]; then PY_BIN=/scratch/sounio-llm/venv/bin/python; fi
    nohup env WORKSPACE=\"\${WORKSPACE}\" PY_BIN=\"\${PY_BIN}\" PYTHONPATH=\"\${WORKSPACE}/src:\${WORKSPACE}/.pydeps-cu128\" HF_HOME=\"\${WORKSPACE}/.hf-cache\" bash \"\${REMOTE_SCRIPT}\" > \"\${REMOTE_LOG}\" 2>&1 < /dev/null &
    echo \"PID=\$! LOG=\${REMOTE_LOG}\"
  '"
fi
