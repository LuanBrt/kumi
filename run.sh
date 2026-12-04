#!/usr/bin/env bash
# Pretrain one stage of Kumi Tabular (Small) on one node with several GPUs.
#
# Environment (set by polyaxonfile.yaml):
#   STAGE       1, 2 or 3.
#   MAX_STEPS   Override the stage's number of steps (0 keeps Kumo's value);
#               a run with an override is a smoke test in its own directory.
#   COMPILE     1 to compile stage 1 as Kumo does, 0 to run eagerly.
#   NPROC       GPUs (processes) on the node.
#   WORKERS     Prior-sampling workers per GPU process.
#   CKPT_ROOT   Persistent directory for checkpoints, shared between runs.
#   OUT_DIR     Outputs of this run (logs and the final checkpoint).
#   RUN_ID      Unique id of this run.
#   EXTRA_ARGS  Extra flags for train.kumo.tabular.train; they override the stage's values.
set -euo pipefail

: "${STAGE:?STAGE must be 1, 2 or 3}" "${CKPT_ROOT:?}" "${OUT_DIR:?}"
[[ "${EXTRA_ARGS:-}" == None ]] && EXTRA_ARGS=""
read -ra EXTRA <<< "${EXTRA_ARGS:-}"
MAX_STEPS=${MAX_STEPS:-0}
COMPILE=${COMPILE:-1}
NPROC=${NPROC:-8}
WORKERS=${WORKERS:-15}
RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M%S)}

mkdir -p "$OUT_DIR" "$CKPT_ROOT"
exec > >(tee -a "$OUT_DIR/run.log") 2>&1
# Give Polyaxon time to sync the outputs before the pod ends, even on failure.
trap 'sleep 60' EXIT
set -x

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$CKPT_ROOT/inductor-cache}
# The virtual environment (several GB) lives on the persistent disk next to
# uv's cache, not in the pod's ephemeral storage; hardlinks make it cheap.
export UV_CACHE_DIR=${UV_CACHE_DIR:-$CKPT_ROOT/uv-cache} UV_LINK_MODE=hardlink
export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$CKPT_ROOT/venvs/$RUN_ID}

nvidia-smi
df -h "$PWD" "$CKPT_ROOT" /tmp /dev/shm

# Environment from uv.lock. Its PyTorch (CUDA 13.2) needs NVIDIA driver R580+;
# on older drivers, use the PyTorch 2.14.1 build for CUDA 12.6 instead.
command -v uv >/dev/null || pip install -q uv
uv sync --frozen
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if (( ${DRIVER%%.*} < 580 )); then
  echo "NVIDIA driver $DRIVER < 580: installing torch 2.14.1+cu126"
  VIRTUAL_ENV=$UV_PROJECT_ENVIRONMENT uv pip install \
    "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
fi
uv run --no-sync python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())"

# Kumo Small's hyperparameters for each stage (train/kumo/tabular/README.md).
COMMON=(--task classification --size small --seed 42 --precision bf16 --workers "$WORKERS")
case "$STAGE" in
  1)
    STEPS=500000
    # Constant learning rate, unlike Kumo's 3e-4 with warmup and cosine decay.
    ARGS=(--lr 1e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9
          --global-batch-size 64 --group-size 8 --mem-preserve-threshold 0 --warmup-proportion 0
          --lr-end-factor 1 --grad-clip 10 --relabel-prob 0 --coarsen-prob 0 --high-cardinality-prob 0
          --near-empty-missingness-prob 0 --latent-driver-missingness-prob 0 --softmax-argmax-prob 0
          --keep-trivial-prob 0)
    if [[ "$COMPILE" == 1 ]]; then ARGS+=(--compile); fi
    ;;
  2)
    STEPS=40000
    ARGS=(--lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81
          --global-batch-size 128 --group-size 4 --mem-preserve-threshold 2048 --warmup-proportion 0.01
          --lr-end-factor 0.001 --grad-clip 10)
    ;;
  3)
    STEPS=12000
    ARGS=(--lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81
          --global-batch-size 128 --group-size 2 --mem-preserve-threshold 512 --warmup-proportion 0.01
          --lr-end-factor 0.01 --grad-clip 1 --replay-small --max-columns-ladder '[[null,100]]')
    ;;
  *) echo "STAGE must be 1, 2 or 3 (got $STAGE)"; exit 2 ;;
esac

if (( MAX_STEPS > 0 )); then
  # Smoke test: its own directory, never a stage's real checkpoints.
  STEPS=$MAX_STEPS
  NAME=smoke-stage$STAGE-$RUN_ID
else
  NAME=stage$STAGE
fi
CKPT_DIR=$CKPT_ROOT/$NAME
OUTPUT=$CKPT_ROOT/kumi-small-$NAME.pt

# Resume this stage if an earlier run left recovery checkpoints; otherwise
# start stage 2 or 3 from the previous stage's output.
LATEST=$(ls "$CKPT_DIR"/step-*.pt 2>/dev/null | sort | tail -1 || true)
if [[ -n "$LATEST" ]]; then
  INIT=(--resume "$LATEST")
elif (( STAGE > 1 )); then
  PREVIOUS=$CKPT_ROOT/kumi-small-stage$((STAGE - 1)).pt
  [[ -f "$PREVIOUS" ]] || { echo "Missing $PREVIOUS: run stage $((STAGE - 1)) first"; exit 2; }
  INIT=(--init-checkpoint "$PREVIOUS")
else
  INIT=()
fi

# Training deletes all but its 5 latest checkpoints: keep one every 5000 steps.
KEEP_DIR=$CKPT_ROOT/keep/$NAME
mkdir -p "$KEEP_DIR"
(set +x; while sleep 60; do ln "$CKPT_DIR"/step-*[05]000.pt "$KEEP_DIR/" 2>/dev/null || true; done) &

uv run --no-sync torchrun --standalone --nproc-per-node="$NPROC" -m train.kumo.tabular.train \
  "${COMMON[@]}" "${ARGS[@]}" --max-steps "$STEPS" "${INIT[@]}" \
  --checkpoint-dir "$CKPT_DIR" --output "$OUTPUT" "${EXTRA[@]}"

cp "$OUTPUT" "${OUTPUT%.pt}-sdm.pt" "$OUT_DIR/"
ls -la "$OUT_DIR" "$CKPT_DIR"
rm -rf "$UV_PROJECT_ENVIRONMENT"
