#!/bin/bash
# Usage: bash submit.sh regular|stochastic   (settings: see README.md)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${DATA_DIR:?}" "${OUT_DIR:?}"

case "$1" in
  regular)    RUN_NAME=${RUN_NAME:-glow_alltracks};            CONFIG=configs/base.yaml ;;
  stochastic) RUN_NAME=${RUN_NAME:-glow_alltracks_stochastic}; CONFIG=configs/base_stochastic.yaml ;;
  *) echo "usage: $0 regular|stochastic"; exit 1 ;;
esac
SCHEDULER=${SCHEDULER:-pbs}
NGPU=${NGPU:-4}
WALLTIME=${WALLTIME:-72:00:00}

LOGS=$OUT_DIR/logs
mkdir -p "$LOGS"
JOB=$LOGS/$RUN_NAME.job
umask 077
{
  echo "#!/bin/bash"
  if [ "$SCHEDULER" = pbs ]; then
    echo "#PBS -N $RUN_NAME"
    echo "#PBS -q ${QUEUE:-gpu}"
    echo "#PBS -l walltime=$WALLTIME,mem=${MEM:-200gb},ncpus=${NCPUS:-48},ngpus=$NGPU,io=0.1${GPUTYPE:+,gputype=$GPUTYPE}"
    echo "#PBS -o $LOGS/$RUN_NAME.out"
    echo "#PBS -e $LOGS/$RUN_NAME.err"
  else
    echo "#BSUB -J $RUN_NAME"
    echo "#BSUB -q ${QUEUE:-long-gpu}"
    echo "#BSUB -R \"span[hosts=1] rusage[mem=${MEM_MB:-128000}] affinity[core(24)]\""
    echo "#BSUB -gpu \"num=$NGPU:j_exclusive=yes${GPUTYPE:+:gmodel=$GPUTYPE}\""
    echo "#BSUB -W ${WALLTIME%:*}"
    echo "#BSUB -o $LOGS/$RUN_NAME.out"
    echo "#BSUB -e $LOGS/$RUN_NAME.err"
  fi
  for v in RUN_NAME CONFIG DATA_DIR OUT_DIR ENV_ACTIVATE SCRATCH_DIR NGPU MAX_EPOCHS SAVE_EVERY NUM_TRAIN NUM_VAL \
           NUM_WORKERS NEED_GB EXTRA_ARGS IOTHROTTLE_LIMIT COMET_API_KEY COMET_WORKSPACE COMET_PROJECT_NAME; do
    [ -n "${!v+x}" ] && echo "export $(declare -p $v | cut -d' ' -f3-)"
  done
  echo "exec bash $HERE/train_resumable.sh"
} > "$JOB"

if [ "$SCHEDULER" = pbs ]; then qsub "$JOB"; else bsub < "$JOB"; fi
