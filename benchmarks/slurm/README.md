# Running the benchmarks on a SLURM cluster

A run is one job on one whole node (`--exclusive`, so that no other job
disturbs the timings), with one worker per GPU of the node. The workers share
a queue of benchmark families: each takes the next family as soon as it is
done with the previous one. The families known to be the longest
(`dg_enriched_well_balanced`, `geometries_2d`, `pinns`, `nonlinear_solvers`,
see `LONGEST_FAMILIES` in `queue.sh`) go first, so that a GPU starts on them at
once rather than last, while the others sit idle.

The node is chosen when submitting (`-w`), not written in the scripts: nodes
come and go on the cluster. Timings are only comparable between identical
nodes, host CPU included (compilation runs on the CPU), so keep to one node
for the runs you mean to compare. Two nodes with the same SLURM features may
still differ: on 2026-09-30, `gpuh100&gpu40g` selected both hpc-n932 (H100
PCIe, AMD EPYC 7713) and hpc-n982 (H100 NVL, AMD EPYC 9334).

| File | Role |
| --- | --- |
| `submit.sh` | prepares the run (queue, logs) and submits its job on the chosen node |
| `run_benchmarks.sbatch` | a job: activates the environment, checks the GPU, starts one worker per GPU |
| `worker.sh` | a worker: runs families on its GPU, taking them from the queue |
| `queue.sh` | the queue shared by the workers (order, lock, take, put back) |
| `env.sh.example` | optional environment hook, for cases the default does not cover |

## Setting up, once

On the login node, from the repository root. uv, if not already installed:

    curl -LsSf https://astral.sh/uv/install.sh | sh

Then the virtual environment, `.venv` at the repository root, with JAX for
CUDA 12 and benchopt:

    uv sync --no-default-groups --group scimba_jax --group benchmarks

`--no-default-groups` leaves out the `dev` group (documentation, linters) that
`uv sync` installs by default. The login node has no GPU, but the CUDA wheels
of JAX install there all the same: they only need the NVIDIA driver of the
compute nodes to run. The jobs activate this `.venv`; point `SCIMBA_VENV` at
another environment to use it instead.

The repository, hence the queue and the logs, must be on a file system the
compute nodes see (`/home2020` here). A node that does not mount it makes the
job fail at once, without any output (`FAILED`, `ExitCode 0:53` in `sacct`).

## Running

    benchmarks/slurm/submit.sh -w hpc-n932 -n run_test          # print the sbatch command only
    benchmarks/slurm/submit.sh -w hpc-n932 run_test             # every jax family
    benchmarks/slurm/submit.sh -w hpc-n932 run_test jax pinns   # one family
    benchmarks/slurm/submit.sh -w 'hpc-n[932-934],hpc-n982' run_test   # first of these nodes free
    squeue -u $USER

`-w` takes one node or a list of nodes. SLURM reads `--nodelist` as "all of
these nodes", so for a list `submit.sh` asks for any one of them by excluding
(`--exclude`) every other node of the partition, as listed by `sinfo` at
submission.

`submit.sh -h` lists the options (node or constraint, partition, GPUs, time
limit). To choose a node, the GPU nodes and their features:

    sinfo -p publicgpu -N -O nodelist:12,gres:24,features:100,statecompact:8

and the exact GPU and CPU models of one of them:

    srun -p publicgpu -w <node> --gres=gpu:1 -t 2 bash -c \
      'nvidia-smi --query-gpu=name --format=csv,noheader | sort -u; grep -m1 "model name" /proc/cpuinfo'

Everything about a run goes to `benchmarks/slurm/logs/<date>-<backend>-<target>/`:

* `slurm-<job id>.out`: the node and GPUs the job got, and when each family
  started and ended on which GPU. A job stops right away if JAX (or torch)
  sees no GPU, rather than timing a CPU run.
* `<family>.log`: the output of `make <target>` for that family.
* `<family>.status`: `running`, `done` or `FAILED`, with the node, the GPU and
  the time taken. The state of the whole run: `grep . <run dir>/*.status`.
  `FAILED` also covers a solver that raised an exception or diverged, which
  benchopt itself does not report as a failure; the end of `<family>.log`
  lists what failed (see `benchmarks/nonregression/README.md`, "Failed runs").

The results go to each family's `outputs/`, as with a local run, ready for
`benchmarks/nonregression` (`make archive-test` after a `run_test`).

## Preemption

On `publicgpu`, the GPU nodes belong to groups with a partition of their own:
a job of theirs preempts ours (`CANCELLED ... DUE TO PREEMPTION` in the job's
output). SLURM then requeues the job (`--requeue`) under the same job id. Once
it starts again, the job puts back first in the queue the families it had not
finished (those still `running` under its id), and appends to its
`slurm-<job id>.out`. The points benchopt had already computed are in its
cache and are not computed again; their timings are those of the first
attempt. A job submitted with `-w` and one node restarts on the same node. One
submitted with a list of nodes, or with `-C`, may restart on another node of
the list or matching the constraint: the first start
records the GPU and CPU models in `<run dir>/machine`, and a restart on a node
with other models stops at once (exit code 3, both sets of models in
`slurm-<job id>.out`), since `benchmarks/nonregression/archive.py` would refuse
the mixed run anyway. Finish it on the right node, from the repository root:

    sbatch -w <node> benchmarks/slurm/run_benchmarks.sbatch <run dir> <target> <backend>

A job killed for good (`scancel`, time limit) leaves its unfinished families
`running`: `grep running <run dir>/*.status` lists them, to be run again.
