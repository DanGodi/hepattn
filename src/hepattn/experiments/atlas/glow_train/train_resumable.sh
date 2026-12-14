#!/bin/bash
# Body of a GLOW training job, independent of the batch system (see README.md).
# Resumes from the newest loadable checkpoint in $OUT_DIR/resume/$RUN_NAME, so the same
# job can be resubmitted or requeued any number of times. Exits when the last epoch exists.

: "${RUN_NAME:?}" "${CONFIG:?}" "${DATA_DIR:?}" "${OUT_DIR:?}"
NGPU=${NGPU:-4}
MAX_EPOCHS=${MAX_EPOCHS:-4}
SAVE_EVERY=${SAVE_EVERY:-1000}
NUM_TRAIN=${NUM_TRAIN:--1}
NUM_VAL=${NUM_VAL:-1000}
NUM_WORKERS=${NUM_WORKERS:-2}
NEED_GB=${NEED_GB:-550}
JOBID=${LSB_JOBID:-${PBS_JOBID:-${SLURM_JOB_ID:-local}}}
JOBID=${JOBID%%.*}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ATLAS=$(dirname "$HERE")
SRC=$(cd "$ATLAS/../../.." && pwd)
RESUME=$OUT_DIR/resume/$RUN_NAME

[ -n "$ENV_ACTIVATE" ] && eval "$ENV_ACTIVATE"
cd "$ATLAS" || exit 1

# main.py re-execs itself as `python -S`, so site-packages must be on PYTHONPATH.
SITE=$(python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
export PYTHONPATH="$SRC:$SITE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export COMET_WORKSPACE=${COMET_WORKSPACE:-glow-atlas}
export COMET_PROJECT_NAME=${COMET_PROJECT_NAME:-runs}

echo "[run] $RUN_NAME host=$(hostname) jobid=$JOBID date=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

LAST_EPOCH=$(printf "epoch=%03d" $((MAX_EPOCHS - 1)))
if ls "$OUT_DIR"/${RUN_NAME}_2*-T*/ckpts/${LAST_EPOCH}-*.ckpt >/dev/null 2>&1; then
  echo "[run] all $MAX_EPOCHS epochs are done, nothing to do"
  exit 0
fi

mkdir -p "$RESUME"
ls -t "$RESUME"/*.ckpt 2>/dev/null | tail -n +3 | xargs -r rm -f
CKPT_ARG=()
for c in $(ls -t "$RESUME"/*.ckpt 2>/dev/null); do
  if python -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu', weights_only=False)" "$c" 2>/dev/null; then
    CKPT_ARG=(--ckpt_path "$c")
    echo "[run] resuming from $c"
    break
  fi
  echo "[run] cannot load $c, trying the one before"
done

# The memmap cache of the training file (~516 GB for the all-tracks sample) is built in $TMPDIR,
# which should be node-local disk.
export TMPDIR=${SCRATCH_DIR:-${TMPDIR:-/tmp}}/glow_${RUN_NAME}_${JOBID}
mkdir -p "$TMPDIR"
FREE_GB=$(df -BG --output=avail "$TMPDIR" | tail -1 | tr -dc '0-9')
echo "[run] scratch $TMPDIR need=${NEED_GB}GB free=${FREE_GB}GB"
if [ "$FREE_GB" -lt "$NEED_GB" ]; then
  echo "[run] ERROR: not enough node-local scratch for the memmap cache"
  exit 1
fi

python -u -S main.py fit \
    -c "$CONFIG" \
    --name "$RUN_NAME" \
    --trainer.devices "$NGPU" \
    --trainer.max_epochs "$MAX_EPOCHS" \
    --trainer.default_root_dir "$OUT_DIR" \
    --trainer.callbacks+="{class_path: lightning.pytorch.callbacks.ModelCheckpoint, init_args: {dirpath: $RESUME, filename: 'step={step}', auto_insert_metric_name: false, monitor: step, mode: max, save_top_k: 2, every_n_train_steps: $SAVE_EVERY}}" \
    --data.train_path "$DATA_DIR/JZ_all_train.root" \
    --data.valid_path "$DATA_DIR/JZ_all_val.root" \
    --data.test_path "$DATA_DIR/JZ_all_test.root" \
    --data.num_train="$NUM_TRAIN" \
    --data.num_val "$NUM_VAL" \
    --data.num_workers "$NUM_WORKERS" \
    --model.model.init_args.matcher.init_args.n_jobs=4 \
    "${CKPT_ARG[@]}" $EXTRA_ARGS
RC=$?
echo "[run] exit=$RC date=$(date)"
exit $RC
