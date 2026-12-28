# SDumont setup

Use an OpenSSH alias from your local SSH configuration or the SDumont login hostname. If your account needs interactive authentication, establish an authenticated connection in Terminal and leave it open during the demonstration.

```bash
mkdir -m 700 -p "$HOME/.ssh/mgxbench-live"
ssh -M -S "$HOME/.ssh/mgxbench-live/sdumont" -o StrictHostKeyChecking=yes username@login.sdumont.lncc.br
```

Replace `username` with your cluster account. Enter the control socket path in **Settings** and set the SSH username, checkout and a writable remote working directory. To persist the profile, copy `studio/profiles/sdumont.yaml` to `~/.mgxbench-studio/profiles/sdumont.yaml` and fill in your values. The checkout needs `benchmark.py`, the optional event module `configuration/live_events.py`, and a compatible `build/mm_2d` for the demo. Consult the [official SDumont website](https://sdumont.lncc.br/) for host identity and site policies.

The reviewed validation used `treinamento`, `sequana_gpu_dev`, QoS `normal`, and one node with four V100 GPUs. These values came from that user's SLURM association and inventory. The loaded modules `nvshmem/3.1.7_cuda-11.2_sequana` and `anaconda3/2024.02_sequana` supplied Open MPI 4.1.4 and Python 3.11.7. Discover and validate the settings for each account. The scheduler accepted test-only admission for the demo. The project's remaining quota balance was unavailable.
