# SDumont setup

In `~/.mgxbench-studio/profiles/sdumont.yaml`, set `ssh_username` to your cluster account and `ssh_control_path` to `~/.ssh/mgxbench-live/sdumont`. You can copy `studio/profiles/sdumont.yaml` as a starting point. The profile accepts the SDumont hostname or an alias from your OpenSSH configuration.

From the repository root, start Studio and authenticate in the same terminal with this command.

```bash
./howtoMGXStudioGetStarted.sh --sdumont
```

OpenSSH prompts if authentication is needed. Once Studio opens, select **Enter the MGXBench**, then **Connect to Platform** for SDumont. The SSH connection opened by the launcher can be reused for up to 30 minutes with no active SSH sessions.

You can also establish the connection independently in Terminal and leave it open while using Studio.

```bash
mkdir -m 700 -p "$HOME/.ssh/mgxbench-live"
ssh -M -S "$HOME/.ssh/mgxbench-live/sdumont" -o StrictHostKeyChecking=yes username@login.sdumont.lncc.br
```

Replace `username` with your cluster account. Set the remote checkout and a writable remote working directory in the profile or in **Settings**. The checkout needs `benchmark.py`, the optional event module `configuration/live_events.py`, and a compatible `build/mm_2d` for the demo. Consult the [official SDumont website](https://sdumont.lncc.br/) for host identity and site policies.

The reviewed validation used `treinamento`, `sequana_gpu_dev`, QoS `normal`, and one node with four V100 GPUs. These values came from that user's SLURM association and inventory. The loaded modules `nvshmem/3.1.7_cuda-11.2_sequana` and `anaconda3/2024.02_sequana` supplied Open MPI 4.1.4 and Python 3.11.7. Discover and validate the settings for each account. The scheduler accepted test-only admission for the demo. The project's remaining quota balance was unavailable.
