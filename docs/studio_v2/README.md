# MGXBench Studio 2.0

Install on macOS or Linux with Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r studio/requirements.txt
python -m streamlit run studio/app.py --server.address 127.0.0.1
```

Open the displayed local URL. The welcome animation opens **Workspace** after ten seconds, or choose **Enter Workspace** to go there immediately. Use **Settings** for the connection profile and the Streamlit menu for the theme. **LIVE** connects to a scheduler, **REPLAY** opens a recorded JSONL stream, and **LOCAL** explores local results and models. The Studio works on a Mac without CUDA.

In **Workspace → Platforms**, use **Add platform** for a new NVIDIA GPU cluster with SSH and Slurm. In **Settings**, provide its Slurm account and partition, the remote checkout with a built MGXBench executable, and the site's MPI launcher and environment. Use **Remote Jobs** to validate a single-node allocation before reviewing and submitting the script. **Remove platform** hides the card while keeping its profile and history. Restore it from **Add platform**.

Use **Sweep & Advice** to submit multiple dimensions and strategies in one reviewed job and compare measured execution time, GPU energy and the time versus GPU-seconds Pareto frontier. The [sweep walkthrough](SCALE_CHALLENGE_DEMO.md#sweep-and-measured-advice) describes launch and result retrieval.

- [Architecture](ARCHITECTURE.md)
- [Remote execution](REMOTE_EXECUTION.md)
- [SDumont setup](SDUMONT_SETUP.md)
- [Live Monitoring](LIVE_MONITORING.md)
- [Predictive autotuning](PREDICTIVE_AUTOTUNING.md)
- [Experimental provenance](EXPERIMENTAL_PROVENANCE.md)
- [Security](SECURITY.md)
- [Troubleshooting](TROUBLESHOOTING.md)
- [Validation report](VALIDATION_REPORT.md)
- [SCALE Challenge demo](SCALE_CHALLENGE_DEMO.md)
