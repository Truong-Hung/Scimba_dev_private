#!/bin/bash

if [ -z "$1" ]; then
  echo "Usage: $0 <python_file>"
  exit 1
fi

PYFILE="$1"
shift
JOBNAME=$(basename "$PYFILE" .py)

# Create a temporary SLURM script
TMP_SLURM_SCRIPT=$(mktemp)

cat <<EOF > "$TMP_SLURM_SCRIPT"
#!/bin/bash
#SBATCH --partition=public
#SBATCH --time=10:00:00
#SBATCH --job-name=$JOBNAME
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16

source /home/u2/micheldansac/scimba/.venv/bin/activate
srun python "$PYFILE" "$@"
EOF

# Submit the job
sbatch "$TMP_SLURM_SCRIPT"

# Optionally delete the script after a short delay
# (You can comment this out if you want to keep it for debugging)
sleep 1
rm -f "$TMP_SLURM_SCRIPT"
