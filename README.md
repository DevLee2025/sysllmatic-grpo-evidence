# SysLLMatic GRPO evidence

This repository documents the Fall 2026 multi-GPU pilot by Andre Lee, Srreyansh Sethi, and Manas Maligi on Purdue University's VIP Pre-trained Models team. It includes Andre's training and generation records and a summary of Manas's independent evaluation.

**[November 4 evaluation](experiments/grpo_smoke/results/pkb1-adapter-480810/REPORT.md#november-4-evaluation):** One generated all-reduce implementation passed **5/5 correctness trials** on two Purdue Scholar A40 GPUs. Both GPUs matched the reference on every trial. The reference averaged 0.345188 ms and the candidate averaged 0.344549 ms (1.001855×). Both used the same algorithm and ran at effectively the same speed.

The five-step GRPO run used arithmetic rewards to check training and checkpoint recovery. The evaluation tested one fixed candidate. Whether execution feedback improves later revisions remains an open question.

## Evidence map

| Claim | Primary evidence |
|---|---|
| The one-step CPU GRPO path completed and changed a trainable LoRA tensor | [`REPORT.md`](experiments/grpo_smoke/results/20261004T205029Z_cpu_preflight/REPORT.md), [`metrics.json`](experiments/grpo_smoke/results/20261004T205029Z_cpu_preflight/metrics.json), and [`run.log`](experiments/grpo_smoke/results/20261004T205029Z_cpu_preflight/run.log) |
| The saved checkpoint was hashed and reloaded | [`checkpoint_manifest.sha256`](experiments/grpo_smoke/results/20261004T205029Z_cpu_preflight/checkpoint_manifest.sha256) and [`summary.json`](experiments/grpo_smoke/results/20261004T205029Z_cpu_preflight/summary.json) |
| The candidate generator records fixed settings and a shared attempt schema | [`generate_candidate.py`](experiments/grpo_smoke/generate_candidate.py), [`attempt_record.schema.json`](experiments/grpo_smoke/attempt_record.schema.json), and the [archived attempt](experiments/grpo_smoke/results/20261005T211133Z_pkb1_candidate_interface_cpu/attempt.json) |
| The five-step Qwen GPU path completed on a Scholar A40 | [concise report](docs/assets/Andre_A40_GRPO_Report_2026-10-19.md), [run report](experiments/grpo_smoke/results/gpu-20261019T053121Z-478360/REPORT.md), and [machine-readable summary](experiments/grpo_smoke/results/gpu-20261019T053121Z-478360/summary.json) |
| The checkpoint-5 adapter produced a fixed PKB problem 1 candidate | [candidate package](experiments/grpo_smoke/results/pkb1-adapter-480810/), [attempt metadata](experiments/grpo_smoke/results/pkb1-adapter-480810/attempt.json), and [handoff report](experiments/grpo_smoke/results/pkb1-adapter-480810/REPORT.md) |
| Both GPU outputs matched in all five trials and timing was near parity | [November 4 results](experiments/grpo_smoke/results/pkb1-adapter-480810/REPORT.md#november-4-evaluation) and [machine-readable evaluation summary](experiments/grpo_smoke/results/pkb1-adapter-480810/evaluation_summary.json) |
| The earlier model-interface status and limitations are documented | [October 5 status](docs/assets/5Oct2026_Status.md) and [Manas evaluator handoff](docs/assets/Manas_Evaluator_Handoff.md) |

The [evaluator handoff](docs/assets/Manas_Evaluator_Handoff.md) documents the task, candidate, and correctness checks used before timing.

The complete operating instructions and pass criteria are in [`experiments/grpo_smoke/README.md`](experiments/grpo_smoke/README.md).

## Reproduce the CPU preflight

From Ubuntu under WSL 2:

```bash
bash /mnt/c/path/to/sysllmatic-grpo-evidence/experiments/grpo_smoke/run_cpu_preflight.sh
```

The wrapper creates an isolated environment and keeps downloaded models, package caches, and generated checkpoints outside the repository. Exact package pins are in [`requirements-cpu.txt`](experiments/grpo_smoke/requirements-cpu.txt). The committed result is audit-sized and excludes model weights.

## Fixed candidate settings

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Revision: `7ae557604adf67be50417f59c2c2f167def9a775`
- Decoding: greedy, one sequence
- Seed: `42`
- Maximum new tokens: `2048`

The October 26 [generation record](experiments/grpo_smoke/results/pkb1-adapter-480810/attempt.json) preserves the pre-evaluation fields recorded on Scholar. The November 4 [evaluation summary](experiments/grpo_smoke/results/pkb1-adapter-480810/evaluation_summary.json) identifies the same file by attempt ID and SHA-256. The earlier October 5 CPU run used a provisional task and has its own attempt ID.

## Scope and provenance

This is a student-maintained evidence repository prepared for course and project review. It is not an official Purdue University or Purdue Duality Lab release. The evaluation summary transcribes Manas Maligi's November 4, 2026 team report. The raw evaluator logs and model weights are outside this repository.

[`MANIFEST.sha256`](MANIFEST.sha256) covers the files as stored in Git. Use an LF checkout or a Git archive to verify the checksums.

No repository-wide reuse license is asserted in this snapshot. Referenced models, datasets, repositories, and software remain subject to their respective licenses.
