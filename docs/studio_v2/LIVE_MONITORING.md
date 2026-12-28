# Live Monitoring

The collector samples allocated GPU UUIDs using NVML when available and falls back to `nvidia-smi`. Set the interval from 0.5 to 1 second. GPU utilization, memory, temperatures, power and clocks depend on sensor support. The dashboard renders missing fields as N/A.

The benchmark optionally appends schema 1.0 events to the path in `MGXBENCH_EVENT_FILE`. Events identify the stream, job, node, UTC timestamp, sequence, run and data origin. The job places native preflight output in its own stream. Benchmark events include per-strategy progress, numerical validation, errors and native timing when a repetition completes. GPU events carry sampled sensors and heartbeat events. Polling retains per-stream byte offsets and ignores duplicates across reconnects.

GPU energy is derived by trapezoidal integration over the common sensor observation window. It is GPU-only. Review the window, interval, gaps, counts and coverage alongside the total. The coverage interval can include launch and idle periods. Sampling overhead requires a separate controlled comparison.
