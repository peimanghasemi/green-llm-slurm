# Provision and monitoring of compute resources (template)

## Purpose

To share GPUs fairly, keep waiting times short and use energy efficiently.

## Rules

1. **Fair share.** GPUs are allocated through Slurm with fair-share
   scheduling. Groups with large needs plan them with the service team.
2. **Time limits.** Interactive model servers run with short time limits
   (for example 8 hours) and are restarted when needed. Long jobs use batch
   partitions.
3. **Right-sizing.** Jobs request only the GPUs and memory they use. The
   service recommends the smallest suitable model and quantised variants
   (see `docs/green-ai.md`).
4. **Shared services first.** Where a shared model server exists, users use it
   instead of starting a private copy of the same model.
5. **Monitoring.** Every service job records GPU power and utilisation with
   `greenllm monitor`. Jobs with a high idle share are reviewed with their
   owners.
6. **Reporting.** The service publishes GPU hours, energy and energy per
   1,000 tokens at regular intervals.
7. **Change management.** New models, driver updates and configuration
   changes are tested on a staging node and documented before they reach users.
