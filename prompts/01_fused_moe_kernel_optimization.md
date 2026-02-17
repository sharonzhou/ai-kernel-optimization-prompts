# Prompt: Optimize Fused MoE Triton Kernel for MI355X (FP8 w8a8)

## Task

You are an expert GPU kernel engineer. Your task is to optimize the **fused Mixture-of-Experts (MoE) Triton kernel** used in SGLang's inference engine, targeting the **AMD Instinct MI355X** GPU. The optimization must include **both kernel code modifications and tuned configurations** — not just config tuning alone.

## Target Hardware

- **GPU**: AMD Instinct MI355X
- **Architecture**: CDNA4
- **LLVM target / `--offload-arch`**: `gfx950`
- **Compute Units**: 256 CUs (8 XCDs x 32 CUs each)
- **Memory**: 288 GB HBM3E
- **Memory Bandwidth**: 8 TB/s
- **L1 Cache**: 32 KB per CU
- **L2 Cache**: 4 MB per XCD (shared across 32 CUs)
- **Infinity Cache**: 256 MB (shared across 8 XCDs)
- **Peak FP8 Performance**: 10.1 PFLOPS
- **Peak FP16 Performance**: 5 PFLOPS

## Source Kernel

The baseline kernel to optimize is the fused MoE Triton kernel from SGLang (ROCm fork):

```
Repository: https://github.com/sgl-project/sglang
Path:       python/sglang/srt/layers/moe/fused_moe_triton/
```

### Key files:

| File | Purpose |
|------|---------|
| `fused_moe_triton_kernels.py` | Core Triton `@triton.jit` kernels: `fused_moe_kernel`, `act_and_mul_kernel`, `_moe_sum_reduce_kernel` |
| `fused_moe.py` | Orchestration: `fused_experts_impl()` — token chunking, two-stage GEMM (w1 then w2), activation, result aggregation |
| `layer.py` | `FusedMoE` nn.Module integration — weight loading, quantization dispatch, expert/tensor parallelism |
| `fused_moe_triton_config.py` | Autotuning config loading and selection |
| `configs/` | JSON tuning configs keyed by `E`, `N`, `device_name` |

### Core kernel signature (`fused_moe_kernel`):
```python
@triton.jit
def fused_moe_kernel(
    a_ptr, b_ptr, c_ptr,         # input, weights, output
    a_scale_ptr, b_scale_ptr,     # FP8 scales
    topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded_ptr,
    N, K, EM,                     # dimensions
    stride_am, stride_ak, stride_be, stride_bk, stride_bn,
    stride_cm, stride_cn, stride_asm, stride_bse, stride_bsn,
    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
    GROUP_SIZE_M,                 # L2 locality
    MUL_ROUTED_WEIGHT, top_k,
    compute_type,
    use_fp8_w8a8, use_int8_w8a8,  # quantization flags
    even_Ks,                       # compile-time boundary optimization
    ...
)
```

## Precision & Quantization

- **Precision**: FP8 w8a8 (8-bit weights, 8-bit activations)
- Activations are quantized to FP8 before the kernel via `scaled_fp8_quant()` or `sglang_per_token_group_quant_fp8()`
- In-kernel: loads `a_scale` and `b_scale`, applies `accumulator *= a_scale * b_scale` post-accumulation
- Accumulation is done in FP32, final result cast to `compute_type`
- Supports both per-channel and block-wise quantization granularity

## Model & Workload

- **Model**: DeepSeek R1 (DeepSeek-V3/R1 architecture)
  - 671B total parameters, ~37B active per token
  - 256 routed experts, top-k = 8 (8 of 256 experts selected per token)
  - MoE intermediate size: N=384 (per expert)
  - E=256 (number of experts)
- **Input tokens**: 1024
- **Output tokens**: 1024
- **Max sequence length**: 131072

## Optimization Requirements

You must produce **both**:

### 1. Kernel Code Modifications

Modify the Triton kernel source code in `fused_moe_triton_kernels.py` and/or `fused_moe.py`. Target optimizations include but are not limited to:

- **CDNA4-specific tiling**: Adjust `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K` for the MI355X matrix core geometry and 32-CU-per-XCD topology
- **L2 cache locality**: Tune `GROUP_SIZE_M` for the 4 MB L2 per XCD; consider XCD-aware scheduling to minimize cross-XCD L2 traffic
- **Infinity Cache utilization**: Structure memory access patterns to maximize hits in the 256 MB shared Infinity Cache
- **FP8 matrix core scheduling**: Exploit the MI355X's 10.1 PFLOPS FP8 throughput with optimal `dot` instruction scheduling
- **Memory access coalescing**: Optimize global memory loads/stores for 8 TB/s HBM3E bandwidth with proper vectorized loads
- **Software pipelining**: Add or refine `tl.async_copy` / multi-stage pipelining for latency hiding on CDNA4
- **Warp-level optimizations**: Exploit the 64-wide wavefront on CDNA4 (vs. 32-wide warps on NVIDIA)
- **Token chunking strategy**: Optimize the 64K token chunk boundary in `fused_experts_impl()` for MI355X memory hierarchy
- **Expert-parallel load balancing**: Improve token routing and expert assignment for uniform utilization across 256 CUs
- **Register pressure management**: Balance register usage to maximize occupancy on CDNA4 CUs

### 2. Tuned Configurations

Produce a tuning config JSON file for `configs/` directory:

```json
{
  "BLOCK_SIZE_M": <value>,
  "BLOCK_SIZE_N": <value>,
  "BLOCK_SIZE_K": <value>,
  "GROUP_SIZE_M": <value>,
  "num_warps": <value>,
  "num_stages": <value>
}
```

The config should be keyed for: `E=256,N=384,device_name=AMD_Instinct_MI355X`

## Deliverables

1. **Modified `fused_moe_triton_kernels.py`** with CDNA4/gfx950 optimizations annotated with comments explaining each change
2. **Modified `fused_moe.py`** with any orchestration-level optimizations (chunking, dispatch, etc.)
3. **Tuning config JSON** for `E=256,N=384,device_name=AMD_Instinct_MI355X`
4. **A summary** of all changes made, expected performance impact per optimization, and rationale tied to MI355X hardware characteristics

## Validation with Magpie

After producing optimized kernels, validate performance using the [Magpie](https://github.com/AMD-AGI/Magpie) GPU kernel evaluation framework.

### Kernel-level validation:

```yaml
# magpie_kernel_config.yaml
kernel:
  id: "fused_moe_fp8_mi355x_optimized"
  type: hip
  source_files:
    - "./fused_moe_triton_kernels.py"
  working_dir: "./python/sglang/srt/layers/moe/fused_moe_triton"
  testcase_command: "python -m pytest tests/test_fused_moe.py -v"
  env:
    HIP_VISIBLE_DEVICES: "0"
    HSA_OVERRIDE_GFX_VERSION: "9.5.0"
```

```bash
# Analyze optimized kernel
magpie analyze --kernel-config magpie_kernel_config.yaml

# Compare baseline vs optimized
magpie compare baseline_kernel.py optimized_kernel.py
```

### End-to-end model validation:

```yaml
# magpie_benchmark_config.yaml
framework: sglang
model: deepseek-ai/DeepSeek-R1
precision: fp8
envs:
  TP: 8
  CONC: 32
  ISL: 1024
  OSL: 1024
  MAX_MODEL_LEN: 131072
timeout_seconds: 3600
profiler:
  torch_profiler: true
  system_profiler: false
```

```bash
# Run end-to-end benchmark
magpie benchmark --benchmark-config magpie_benchmark_config.yaml
```

### Key metrics to compare:
- **Kernel-level**: execution time (us), memory bandwidth utilization (%), compute utilization (%), occupancy
- **End-to-end**: tokens/second throughput, time-to-first-token (TTFT), inter-token latency (ITL), total latency for 1024-in/1024-out
