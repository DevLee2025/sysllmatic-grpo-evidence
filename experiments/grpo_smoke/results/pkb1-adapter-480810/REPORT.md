# PKB problem 1 checkpoint-5 candidate

**Evaluated November 4, 2026.** Scholar job `480810` generated one fixed
candidate from the five-step LoRA checkpoint on October 26. Manas Maligi
then tested that file on two Purdue Scholar NVIDIA A40 GPUs.

## November 4 evaluation

**Correctness:** Both ranks matched the reference on all five trials.
ParallelKernelBench reported `all_ok: true` with no harness or environment
failure. Each trial tested the same [candidate](1_allreduce_cuda.py).

**Timing:** After correctness passed, Manas measured mean runtimes of
0.345188 ms for the reference and 0.344549 ms for the candidate. Dividing
the reference mean by the candidate mean gives **1.001855×**. Values above
1× favor the candidate.

| Timing trial | Reference time / candidate time (approx.) |
|---|---:|
| 1 | 0.984× |
| 2 | 1.006× |
| 3 | 1.007× |
| 4 | 1.003× |
| 5 | 1.011× |

The roughly 0.2% difference between means was small relative to trial
variation. Both implementations clone the input and call PyTorch's
distributed all-reduce sum. We observed **performance parity** on this setup.
Testing the effect of execution feedback requires a separate comparison of
revisions with and without feedback.

**Source:** Manas Maligi's November 4, 2026 team report for attempt
`69d2f9e944314603`. The [evaluation summary](evaluation_summary.json)
records the reported measurements. The original [attempt.json](attempt.json)
and [generation manifest](generation_manifest.sha256) capture the October 26
handoff, before evaluation. The raw evaluator logs are outside this snapshot.

## Identity

- Attempt ID: `69d2f9e944314603`
- Candidate: `1_allreduce_cuda.py`
- Candidate SHA-256: `45c57a796706255764bd120f804263353e79c7d9c9d380204276d437efb7c701`
- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Model revision: `7ae557604adf67be50417f59c2c2f167def9a775`
- Adapter manifest SHA-256: `0737a0b68b878eb0d271b3d0ae29efd5d0dedc6402979fb145be18f180ed8399`
- Task SHA-256: `48b4ae4152456e64179d54106c1a0f7e7068e78407aef37012739448acbc3821`
- Prompt SHA-256: `dd7c73f53fe93be4a311304e9bbc86ac0d4798bf1ec4b7f6e4805f3b453848de`
- Generation: greedy, seed 42, one sequence, 9.23 seconds on an NVIDIA A40

## Evaluator contract

- ParallelKernelBench revision: `3cc0f9b435010b4957ccf7b4b85791480c7c69a6`
- Problem/backend: `1_allreduce` / `cuda`
- Hardware: two Scholar A40 ranks
- Correctness: five bfloat16 trials at `atol=1e-2`, `rtol=1e-2`

From the pinned PKB checkout, point `--solutions-dir` at this package:

```bash
uv run python run_local.py \
  --nproc-per-node 2 \
  --mode eval \
  --problem 1 \
  --solution cuda \
  --solutions-dir /path/to/pkb1-adapter-480810 \
  --dtype bfloat16 \
  --trials 5 \
  --atol 1e-2 \
  --rtol 1e-2 \
  --download
```

The generated source reproduces the reference PyTorch/NCCL algorithm, so this
is an evaluator-plumbing candidate rather than an optimized kernel. Its source
hash equals the earlier provisional base candidate's hash. Because that earlier
generation used a different task contract, a new base-checkpoint generation
with this confirmed contract is required for a controlled adapter comparison.

## Files

- `attempt.json`: model, adapter, task, and generation metadata as of October 26
- `evaluation_summary.json`: reported November 4 correctness and timing results
- `task.json`: exact confirmed task contract
- `rendered_prompt.txt` and `raw_completion.txt`: exact model input and output
- `generation_manifest.sha256`: hashes recorded on Scholar
- `scholar-job-480810.log`: scheduler, generation, hash-check, and metadata output
