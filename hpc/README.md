# Training on the NYU HPC (Cloud Bursting)

CPU-only training on one 48-core node per job: Singularity image + a conda overlay, Slurm partition `n2c48m24`, account `rob_gy_6323-2026fa`.

**None of this has run on the HPC yet.** Each script was syntax-checked and dry-run on the Mac with a stand-in `singularity`. Every script stops at the first error and prints the step and line. What still has to be confirmed there is listed at the end.

| File | What it does | Where it runs |
|---|---|---|
| `config.sh` | The three variables: `IMAGE`, `OVERLAY`, `REPO` | read by the others |
| `setup_env.sh` | Installs Miniforge and the `grf` env into the overlay | inside the container, overlay `:rw`, once |
| `build_and_test.sh` | Builds the engine, runs the tests, measures steps per second | inside the container, overlay `:rw`, on a compute node |
| `train.sbatch` | Trains one preset with one seed, then checks its gate | `sbatch` from the repo root |
| `submit_batch1.sh` | Submits the first batch: stages 1 and 2, chained | Jupyter terminal, repo root |

## 1. Find an image and make an overlay

This semester the only way in is Open OnDemand: <https://ood.burst.hpc.nyu.edu/> (NYU VPN needed off campus). There is no SSH login node.

1. In OOD, launch a Jupyter session. Pick partition `n2c48m24` if the form offers it, otherwise `interactive`, with account `rob_gy_6323-2026fa`.
2. In Jupyter, open a terminal (New → Terminal). Every command below runs there, including `sbatch`.
3. Clone the repo somewhere with room for it and the overlay (about 20 GB together). Check with `df -h $HOME /scratch/$USER`. The examples use `/scratch/$USER`; use `$HOME` if that folder does not exist.

```bash
ls /share/apps/images             # Singularity OS images (*.sif)
ls /share/apps/overlay-fs-ext3    # overlay templates (overlay-<size>-<files>.ext3.gz)
```

- **Image:** any Ubuntu 22.04 image. CUDA images work too, the GPU parts are just unused. Everything the build needs comes from conda, so nothing is installed with `apt`.
- **Overlay:** copy a template of 15 GB or more and unzip it. The env needs about 6 GB and roughly 100 K files.

```bash
mkdir -p /scratch/$USER/overlays && cd /scratch/$USER/overlays
cp /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz .
gunzip overlay-15GB-500K.ext3.gz
```

Then set the two paths in `hpc/config.sh` (`IMAGE`, `OVERLAY`). `REPO` defaults to the folder you submit from. All three can also be set in the environment for one command, for example `OVERLAY=/other/overlay.ext3 sbatch ...`.

## 2. Create the env (once, about 15 minutes)

From the repo root. The overlay is writable here, so no other job may be using it. If the Jupyter terminal is already on an `n2c48m24` node (`nproc` prints 48), drop the `srun ... --pty` part and run the `singularity exec` directly.

```bash
cd /scratch/$USER/rl_proj
source hpc/config.sh
srun --account=rob_gy_6323-2026fa --partition=n2c48m24 --nodes=1 --cpus-per-task=48 --time=02:00:00 --pty \
  singularity exec --overlay "$OVERLAY:rw" "$IMAGE" /bin/bash
```

Inside the container:

```bash
bash hpc/setup_env.sh
```

It needs internet access (Miniforge, conda-forge, the CPU-only torch wheel).

## 3. Build, test, benchmark (same shell, about 20 minutes)

```bash
bash hpc/build_and_test.sh
```

- Builds the engine with `./build.sh --clean`.
- Runs the whole test suite.
- Prints steps per second for 1, 8, 16, 32 and 44 games. Keep the 44-game line: the time limits in step 4 come from it.

Leave the container (`exit`) before submitting jobs: they mount the overlay read-only, which fails while a writable mount is open.

## 4. First batch: stages 1 and 2

The first batch is `D1a_shoot` → `D1b_shoot` → `D2_pass` only. The stage 3 and 4 presets exist in `mappo/presets.py` but are not submitted yet.

```bash
cd /scratch/$USER/rl_proj
DRY_RUN=1 bash hpc/submit_batch1.sh 1    # prints the three sbatch commands, submits nothing
bash hpc/submit_batch1.sh 1              # seed 1
```

- Each stage starts from the checkpoint of the one before (`run.init_from`).
- Each job ends with its gate check on 500 greedy episodes. A stage whose gate fails ends as FAILED and Slurm cancels the stages after it.
- Budgets are the upper ends from the stage table: 5 M, 5 M and 25 M env steps. With 44 games × 200 steps per update that is 569, 569 and 2,841 updates. Change them with `STEPS1A=... STEPS1B=... STEPS2=...`.
- Time limits default to 2 h, 2 h and 8 h and are guesses. Set them from the benchmark: hours ≈ steps ÷ (steps per second × 3600), plus about 30% for updates and evaluations. Override with `T1A=... T1B=... T2=...`.

| Stage | Preset | Scenes | Gate (500 greedy episodes) |
|---|---|---|---|
| 1a | `D1a_shoot` | `ss_1v0_attack`, start x 0.6 to 0.85 | goals ≥ 70% |
| 1b | `D1b_shoot` | `ss_1v0_attack`, start x 0.0 to 0.85 | goals ≥ 60% |
| 2 | `D2_pass` | `academy_pass_and_shoot_with_keeper`, `academy_run_pass_and_shoot_with_keeper`, `ss_2v1_attack`, a third each | goals ≥ 60%, and a completed pass in ≥ 25% of pass-and-shoot attacks |

### One job by hand

```bash
mkdir -p logs
sbatch --time=02:00:00 hpc/train.sbatch D1a_shoot 1
sbatch --time=02:00:00 hpc/train.sbatch D1b_shoot 1 --set run.init_from=runs/D1a_shoot/D1a_shoot_s1/checkpoint.pt
```

- Arguments: `<preset> <seed> [--set section.key=value ...]`. `--time` is required on the command line.
- The run folder is always `runs/<preset>/<preset>_s<seed>/`.
- `env.n_envs` is the job's CPUs minus 4, so 44. A `--set env.n_envs=...` of your own wins.
- `GATE_EVAL=0` skips the gate check. `GATE_STRICT=1` makes a failed gate fail the job (exit 3). Pass them with `sbatch --export=ALL,GATE_STRICT=1 ...`.

### Watching, resuming, checking a gate again

```bash
squeue -u $USER
tail -f logs/D1a_s1_<jobid>.out
grep GATE logs/*_s1_*.out
```

- **Timed out or node shut down:** submit the same `sbatch` command again. The job finds `checkpoint.pt` in the run folder and continues from it. Jobs are submitted with `--requeue`, so Slurm restarts a job whose node went away by itself.
- **Gate failed:** the later stages were cancelled. Train the failed stage longer (raise `run.updates` and resubmit; it resumes), or look at the evaluation numbers in the log first. Then submit the remaining stages by hand as above.
- **Gate check on its own**, inside the container (`singularity exec --overlay "$OVERLAY:ro" "$IMAGE" /bin/bash`, then `source /ext3/env.sh`):

```bash
conda activate grf && python -m mappo.evaluate --checkpoint runs/D1a_shoot/D1a_shoot_s1/checkpoint.pt --greedy --gate
```

It exits 0 when the gate is met and 3 when it is not.

## Not verified without the HPC

- **The Linux build.** The engine has only been built on the Mac. `setup_env.sh` replaces the Dockerfile's `apt` packages with conda-forge ones (`cxx-compiler`, `make`, `mesalib`, `libglu`, `libgl-devel`, `libegl-devel`, `libopengl-devel`, `libglx-devel`). The package names and whether CMake finds OpenGL and EGL in the env are untested. The script checks for the headers and libraries and stops with the missing names.
- **Headless rendering context.** Whether the engine starts on a node with no display and no GPU, using the software Mesa from conda. The test suite in step 3 is the check.
- **File names.** The folders are `/share/apps/images` and `/share/apps/overlay-fs-ext3` (from the HPC email); which image and template files they hold is not known. Also where to keep the repo and overlay (`/scratch/$USER` or `$HOME`) and the quota there.
- **Open OnDemand.** Whether the Jupyter terminal has `singularity`, `sbatch` and `srun` on its PATH, and whether `srun --pty` works from inside it. The email says batch jobs can be submitted from there.
- **Idle shutdown.** The email says instances with low GPU use over 20 minutes are shut down. `n2c48m24` has no GPU, so this should not apply, but it is not confirmed. A job that is shut down restarts and resumes.
- **Slurm details.** Whether `--mem=0` is accepted on `n2c48m24` (if not, set `--mem` in `train.sbatch`), the maximum `--time`, and whether `--kill-on-invalid-dep=yes` is allowed.
- **Memory.** On the Mac one game process uses about 355 MB. A training job runs 44 of them plus 4 evaluation games and the learner, about 18 GB, on a node with 24 GB. If jobs are killed for memory, add `--set env.n_envs=32` (and raise `run.updates` to keep the same budget).
- **Speed.** Steps per second on the node, and so every time limit. The Mac does about 1,100 to 1,450 steps per second with 8 games.
- **Internet on compute nodes** for step 2.
