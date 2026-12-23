# Green AI practices for a shared GPU cluster

These practices are ordered by how much they usually save for the effort they
take. All of them can be checked with the energy reports of this repository.

1. **Right-size the model.** Start with the smallest model that solves the task
   and move up only when an evaluation on real examples shows it is needed.
   Larger models cost more energy for every token.
2. **Quantise.** 4-bit or 8-bit checkpoints (AWQ, GPTQ, FP8) often keep quality
   close to full precision while needing fewer GPUs and less memory. Benchmark
   both variants with `slurm/benchmark.sbatch` before deciding.
3. **Batch requests.** vLLM batches concurrent requests on its own. Offline work
   (classifying or summarising many documents) should be sent as one batch job
   rather than one request at a time.
4. **Release idle GPUs.** A reserved GPU that waits for a user still draws
   power. Keep interactive server jobs short, and look at the *idle share* in
   the reports to set time limits.
5. **Share one server.** One well-used server for a group uses less energy than
   several private servers with the same model.
6. **Reuse instead of retrain.** Prefer prompting, retrieval or small adapters
   (LoRA) over full fine-tuning, and share trained adapters.
7. **Report.** Publish energy per 1,000 tokens and the GPU hours of the service
   regularly, so users can see the footprint of their choices.

## What the numbers do and do not include

The tool measures GPU board power. CPU, memory, storage, network and cooling are
not included, so totals are a lower bound. CO2e estimates depend on the carbon
intensity of the local electricity, which must be supplied by the site
(`--carbon-intensity`, in gCO2e/kWh).
