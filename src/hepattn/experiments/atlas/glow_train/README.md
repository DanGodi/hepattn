# GLOW training jobs

`submit.sh` writes a job file to `$OUT_DIR/logs/<run>.job` and submits it with `qsub` (PBS) or `bsub` (LSF).
The job runs `train_resumable.sh`, which resumes from the newest checkpoint in `$OUT_DIR/resume/<run>/`,
so a run continues by submitting the same command again (after the walltime limit or a preemption).

```shell
export DATA_DIR=/path/to/noPU_alltracks          # JZ_all_{train,val,test}.root
export OUT_DIR=/path/to/experiments              # checkpoints, logs
export ENV_ACTIVATE="source /path/to/conda/bin/activate <env>"
export COMET_API_KEY=...                         # optional, for the Comet logger
bash submit.sh regular       # configs/base.yaml
bash submit.sh stochastic    # configs/base_stochastic.yaml (MoG kinematics, Dirichlet incidence, sampled class)
```

| Variable | Default | Meaning |
|---|---|---|
| `SCHEDULER` | `pbs` | `pbs` or `lsf` |
| `QUEUE` | `gpu` / `long-gpu` | queue name |
| `GPUTYPE` | none | PBS `gputype=`, LSF `gmodel=` |
| `NGPU` | 4 | GPUs on one node |
| `WALLTIME` | 72:00:00 | job time limit |
| `MEM`, `NCPUS` | 200gb, 48 | PBS resources (LSF: `MEM_MB`, 128000) |
| `SCRATCH_DIR` | `$TMPDIR` or `/tmp` | node-local disk for the memmap cache |
| `NEED_GB` | 550 | free space required in `SCRATCH_DIR` (the all-tracks train cache is ~516 GB) |
| `MAX_EPOCHS` | 4 | |
| `NUM_TRAIN`, `NUM_VAL` | -1, 1000 | events per epoch (-1 = all 9.14M) |
| `SAVE_EVERY` | 1000 | steps between resume checkpoints |
| `EXTRA_ARGS` | none | extra arguments to `main.py fit` |

Reference speed: 0.62 it/s on 4 L40S at batch 32 per GPU, 71,389 steps per epoch (~31 h).
