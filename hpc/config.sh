# Edit these three, once. Every script in hpc/ reads this file.
# How to find an image and an overlay: hpc/README.md, step 1.

# The Singularity image (an Ubuntu 22.04 image without CUDA is enough: training is CPU-only).
# Pick one from: ls /share/apps/images
IMAGE="${IMAGE:-/share/apps/images/EDIT_ME.sif}"

# Your own ext3 overlay file (a copy of a template from /share/apps/overlay-fs-ext3, unzipped). setup_env.sh installs conda into it.
OVERLAY="${OVERLAY:-/scratch/$USER/EDIT_ME/overlay-15GB-500K.ext3}"

# The repo checkout. Default: the folder you run sbatch / the scripts from.
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
