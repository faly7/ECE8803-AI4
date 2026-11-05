# GPU execution amendment

The user requested faster execution and fuller use of the laptop's compute. Before scoring the new test partition, benchmark the existing 31,304-parameter CNN at batch size 128. On the Apple M2 Pro, measured training-batch time was 37.55 ms with three CPU threads, 42.39 ms with six threads, 50.62 ms with ten threads, and 6.82 ms using Metal. These short benchmarks ran while CPU training was active and are approximate.

Run a complete, separate set of all four arms and five seeds on the Apple GPU using PyTorch MPS. Retain the data partitions, initial seeds, architecture, batches, loss definitions, optimizer, stopping rule and evaluation criteria from EXPANSION.md. Use deterministic algorithms where supported. Perform final inference on CPU with three threads to keep the saved evaluation reproducible across the local notebook and serving code. GPU-trained baselines can differ from CPU-trained baselines in finite precision. Interpret the new comparisons within this complete GPU study. The previously reproduced CPU baselines and completed CPU fits remain recorded separately.

Report actual full-run times and device identity. Treat the batch timing as a speed estimate. Select models and the candidate arm using validation data before scoring the new test set. Do not alter the checkpoint-selection rule based on test outcomes.
