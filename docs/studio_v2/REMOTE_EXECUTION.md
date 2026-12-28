# Remote execution

1. Configure a platform in **Settings** and authenticate using OpenSSH.
2. Use **Connect to Platform** to discover scheduler inventory and account associations.
3. Select the allocation and workload and use **Validate Configuration**. Studio checks the checkout, native executable, launcher and CLI, then asks SLURM for test-only admission.
4. Generate the SLURM script, review it and confirm submission. Studio assigns a local experiment ID and records the returned scheduler ID. If submission is uncertain, reconcile the experiment by name before retrying.
5. Use **Live Monitoring** to see job state and telemetry. Follow the job's stdout and stderr from the console.
6. Retrieve the completed job in **Remote Jobs**. Import and export evidence from **Experiments**.

The generated script checks the allocated GPU inventory and runs strict native memory preflight before timed runs. The checkout and its matching CUDA/MPI build must be available on the compute node. The login node handles discovery, submission and transfers. Use each site's reviewed modules and environment initialization. Cancellation requires confirmation of the specific job.
