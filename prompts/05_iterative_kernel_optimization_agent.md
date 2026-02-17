# Prompt: Iterative Kernel Optimization Agent Loop

## Task

You are an autonomous LLM agent performing **iterative kernel optimization**. You will follow a structured optimize-measure-analyze loop to systematically improve the fused MoE Triton kernel for DeepSeek R1 on the AMD Instinct MI355X. Each iteration, you must propose kernel modifications (not just config changes), implement them, measure performance with Magpie, analyze the results, and decide the next optimization to attempt.

## Setup

### Target
- **Kernel**: Fused MoE Triton kernel (`fused_moe_triton_kernels.py`)
- **Model**: DeepSeek R1 (E=256, N=384, top_k=8)
- **GPU**: AMD Instinct MI355X (CDNA4, `gfx950`, 256 CUs, 288 GB HBM3E, 8 TB/s, 10.1 PFLOPS FP8)
- **Precision**: FP8 w8a8
- **Workload**: 1024 input tokens, 1024 output tokens

### Tools Available
- **Magpie** (`pip install git+https://github.com/AMD-AGI/Magpie.git`) for kernel analysis, comparison, and benchmarking
- **SGLang** source code at `python/sglang/srt/layers/moe/fused_moe_triton/`
- **ROCm profiler**: `rocprof-compute` for hardware counter analysis

## Agent Loop

Execute the following loop. Run at least 5 iterations, or until performance gains plateau (< 2% improvement for 2 consecutive iterations).

### Iteration N:

#### Step 1: Profile Current State
```bash
# Collect hardware counters for the current kernel
magpie analyze --kernel-config kernel_config.yaml

# Record baseline metrics:
# - Kernel execution time (us)
# - Memory bandwidth utilization (%)
# - Compute utilization (%)
# - Occupancy (active wavefronts / max wavefronts)
# - L2 cache hit rate (%)
# - LDS utilization (%)
```

#### Step 2: Identify Bottleneck

Analyze the profiling data to classify the current bottleneck:

| Bottleneck Type | Indicators | Typical Optimizations |
|----------------|------------|----------------------|
| Memory-bound | Low compute util, high BW util | Improve data reuse, tiling, caching |
| Compute-bound | High compute util, low BW util | Instruction scheduling, vectorization |
| Latency-bound | Low both | Increase occupancy, hide latency with pipelining |
| Launch overhead | Short kernel, many launches | Kernel fusion, persistent kernels |

#### Step 3: Propose Optimization

Based on the bottleneck analysis, propose a **specific kernel code modification**. The modification must be one of:

1. **Tiling change**: Modify `BLOCK_SIZE_M/N/K` with corresponding loop restructuring
2. **Memory access pattern**: Change load/store vectorization, add prefetching, restructure data layout
3. **Instruction scheduling**: Reorder operations, add software pipelining stages
4. **Kernel fusion**: Merge adjacent operations into the kernel
5. **Algorithm change**: Different reduction strategy, different accumulation order
6. **Occupancy tuning**: Adjust register usage, shared memory allocation
7. **CDNA4-specific**: Exploit gfx950 instructions, wavefront-level primitives

**Do NOT only change config values.** Each iteration must include at least one source code change.

#### Step 4: Implement

Apply the modification to the kernel source. Annotate changes with:
```python
# OPT-{iteration}-{type}: {description}
# Rationale: {why this helps on MI355X}
# Expected impact: {predicted speedup}
```

#### Step 5: Validate

```bash
# Correctness check — outputs must match baseline within FP8 tolerance
python -c "
import torch
# Run baseline and optimized kernel with same inputs
# Assert torch.allclose(baseline_out, optimized_out, atol=1e-2, rtol=1e-2)
"

# Performance measurement
magpie compare baseline_kernel.py optimized_kernel_iter{N}.py
```

#### Step 6: Record Results

Log the following for each iteration:

```
## Iteration {N} Results
- Optimization: {description}
- Bottleneck addressed: {memory/compute/latency/launch}
- Code changes: {files modified, lines changed}
- Config changes: {any config values adjusted}
- Execution time: {before} -> {after} us ({delta}%)
- Bandwidth util: {before} -> {after}%
- Compute util: {before} -> {after}%
- Correctness: PASS/FAIL
- Cumulative speedup vs original baseline: {X}x
```

#### Step 7: Decide Next Action

- If speedup > 2%: **KEEP** the change, proceed to next iteration
- If speedup < 2% for 2 consecutive iterations: **STOP** — diminishing returns
- If correctness fails: **REVERT** and try a different approach
- If regression: **REVERT** and analyze why

## Suggested Optimization Order

Based on typical bottleneck progression for MoE kernels on AMD GPUs:

1. **Iteration 1**: Tile size optimization — find optimal `BLOCK_SIZE_M/N/K` for gfx950 matrix cores with corresponding memory access restructuring
2. **Iteration 2**: L2 cache optimization — tune `GROUP_SIZE_M` and add XCD-aware block scheduling for 4 MB L2
3. **Iteration 3**: Software pipelining — add multi-stage async data loading to hide HBM latency
4. **Iteration 4**: FP8 scale computation — fuse scale application with accumulation, reduce scale load overhead
5. **Iteration 5**: Wavefront occupancy — reduce register pressure and tune LDS usage for maximum active wavefronts
6. **Iteration 6+**: Kernel fusion — merge activation, quantization, or reduction into the main GEMM kernel

## Final Deliverables

After the loop terminates:

1. **Final optimized kernel** with all kept optimizations
2. **Iteration log** showing the full optimization trajectory
3. **Final Magpie comparison** — baseline vs final optimized kernel
4. **End-to-end validation**:

```bash
magpie benchmark --benchmark-config e2e_benchmark.yaml
```

Report final throughput (tokens/sec), TTFT, ITL for DeepSeek R1 with 1024 input / 1024 output tokens on 8x MI355X.
