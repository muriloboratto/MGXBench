# JUPITER baseline campaign

The manifest covers 4,032 configurations on GH200. It combines 1, 4, 8, 16, 32 and 64 MPI ranks, eight matrix sizes from 4,096 to 524,288, 1D and 2D decompositions, seven communication strategies, CUDA and cuBLAS, and three requested memory modes. The single-rank geometry uses one GPU on one node. Every larger geometry places four ranks and four GPUs per node.

The baseline has one external warmup and one timed launch per case. A case stores the original benchmark report when available. A measured result has positive finite time and passes numerical validation. Native capacity, backend or transport rejections remain distinct from measured results. The benchmark receives `--memory-preflight off`, preserving native hard allocation and overflow checks. Large cases may be rejected by those checks, even when requested memory and node geometry match the intended experiment.

## Launch

On the JUPITER login host, use a frozen MGXBench source snapshot and the corresponding GH200 build. Keep the campaign directory under the project scratch area.

```bash
campaign=/e/scratch/mgx/path/to/baseline
source_tree=/e/scratch/mgx/path/to/source
build_dir=/e/scratch/mgx/path/to/build
script="$source_tree/slurm/jupiter/baseline_campaign.py"
python3 "$script" plan "$campaign"
python3 "$script" submit "$campaign" \
  --source "$source_tree" --build-dir "$build_dir" \
  --env-script "$source_tree/slurm/jupiter/campaign_environment.sh" \
  --account mgx --partition booster --time 00:30:00 --ranks 4 --wave pilot
```

The pilot evaluates MMM, NNN and SSS for both decompositions at N=4,096 with cuBLAS and explicit memory. The standard wave includes those records and completes the four sizes up to 32,768. The extended wave covers the four larger sizes. Each retry uses a new directory. Interrupted writes preserve the prior native report, and workers reconcile completed reports before attempting the case again.

For a longer campaign, run the controller from a durable login session using a site-verified walltime and an explicit allocation limit.

```bash
python3 "$script" controller "$campaign" \
  --source "$source_tree" --build-dir "$build_dir" \
  --env-script "$source_tree/slurm/jupiter/campaign_environment.sh" \
  --account mgx --partition booster --time 02:30:00 --wave all \
  --max-active 1 --max-allocations 32
```

This example permits at most 32 allocations under the given controller journal. It checks the user's queued and running jobs before adding allocations and stops issuing a GPU class after two allocations without progress. The largest cases require at least 82 minutes of remaining allocation time to start under the configured per-launch time limit. Slurm may apply a different account cap or walltime limit.

Use `status` to print counts by GPU class and write `campaign-outcomes.csv`. Use `reports` to list paths to validated raw reports relative to the campaign directory. Commands, job assignments, failure classifications and raw evidence remain in the campaign tree.
