# Evaluation Protocol: Parallelization Strategy Efficiency for DNN Training

**Author:** Saaduddin Mohammed  
**Date:** March 2026  
**Course:** ARE-I — Assignment 03 (Sprint 4 Bridge)

---

## 1. Research Question + Hypothesis

**Research Question:**  
How do parallelization framework wrappers (DataParallel vs. DistributedDataParallel) and training optimizations (mixed-precision AMP, gradient accumulation) affect training throughput and convergence stability for image classification on a resource-constrained single-GPU environment?

**Connection to A02 Gap:**  
Our A02 literature review identified that no existing study jointly benchmarks quantized RAG inference across latency, energy, and faithfulness. Before scaling to that full study in ARE-II, this pilot validates the *experimental methodology*: can we reliably measure speedup, isolate optimization effects via ablations, and control confounders on constrained hardware? The parallelization and optimization techniques tested here (AMP, gradient accumulation, DDP) are the same infrastructure required for the full RAG quantization study.

**Falsifiable Hypothesis (H₁):**  
> Combining DistributedDataParallel (DDP) with Automatic Mixed Precision (AMP) and 4-step gradient accumulation will achieve **≥20% higher throughput** (samples/sec) than vanilla single-GPU training while maintaining test accuracy within **±1%** of the baseline, on ResNet-18/CIFAR-10 with batch size 128 on a single NVIDIA T4 GPU.

**Refutation Criteria:**  
H₁ is refuted if *either*: (a) the combined DDP+AMP+GradAccum configuration does NOT achieve ≥20% throughput improvement over single-GPU baseline, OR (b) test accuracy drops by more than 1 percentage point absolute.

---

## 2. System Under Test

| Component       | Specification                                          |
|-----------------|--------------------------------------------------------|
| Hardware        | Google Colab — NVIDIA T4 GPU (16 GB VRAM), ~12 GB RAM |
| Software        | Python 3.10, PyTorch 2.x, torchvision, CUDA 12.x      |
| Model           | ResNet-18 (11.7M parameters), adapted for 32×32 input |
| Dataset         | CIFAR-10 (50k train / 10k test, 10 classes)            |
| Batch size      | 128 (constant; effective batch varies with grad accum) |
| Epochs          | 5 per run                                              |
| Optimizer       | SGD (lr=0.01, momentum=0.9, weight_decay=5e-4)        |

---

## 3. Baselines

- **Baseline #1 (R1):** Single GPU, vanilla training — no parallelization wrapper, no optimizations. This is the reference for all speedup calculations.
- **Baseline #2 (R3):** DDP with `world_size=1` — the standard distributed framework with no additional optimizations. Measures pure framework overhead.

---

## 4. Independent Variables (Factors)

1. **Parallelization strategy:** {None, DataParallel, DDP (world_size=1)}
2. **Mixed precision (AMP):** {off, on} — uses `torch.cuda.amp.autocast` + `GradScaler`
3. **Gradient accumulation steps:** {1 (off), 4 (on)} — simulates effective batch of 512

---

## 5. Dependent Variables (Metrics)

**Required metrics:**

| Metric                | Unit        | How Measured                                   |
|-----------------------|-------------|------------------------------------------------|
| Time per epoch        | seconds     | `torch.cuda.synchronize()` + `time.time()`     |
| Throughput            | samples/sec | `len(dataset) / epoch_time`                    |
| Speedup               | ratio       | `throughput(Rn) / throughput(R1)`               |
| Scaling efficiency    | ratio       | Always 1.0 (single GPU); theoretical predicted |

**Additional metrics:**

| Metric           | Unit | How Measured                              |
|------------------|------|-------------------------------------------|
| Peak GPU memory  | MB   | `torch.cuda.max_memory_allocated()`        |
| Test accuracy    | %    | Evaluation on CIFAR-10 test set            |
| GPU utilization  | %    | `nvidia-smi` sampling during training      |

---

## 6. Ablation Plan

**One-Factor-at-a-Time (OFAT) Design:**

| Comparison | What Changes         | What Is Held Constant     |
|------------|----------------------|---------------------------|
| R1 → R2    | + DataParallel       | No AMP, no grad accum     |
| R1 → R3    | + DDP wrapper        | No AMP, no grad accum     |
| R1 → R4    | + AMP                | Single GPU, no grad accum |
| R1 → R5    | + Grad accumulation  | Single GPU, no AMP        |
| R3 → R6    | + AMP under DDP      | DDP, no grad accum        |
| R3 → R7    | + Grad accum (DDP)   | DDP, no AMP               |
| R6/R7 → R8 | AMP + Grad accum     | DDP                       |

**Constants across all ablations:** model architecture, dataset, learning rate, optimizer, number of epochs, base batch size, random seed (42).

---

## 7. Acceptance Criteria

| Rule                 | Specification                                                |
|----------------------|--------------------------------------------------------------|
| Warmup policy        | First epoch excluded from timing (CUDA JIT, caching warmup)  |
| Repetitions          | 3 runs per configuration; **median** values reported          |
| Convergence check    | All runs must reach ≥70% test accuracy after 5 epochs        |
| Speedup validity     | A speedup claim is valid only if delta > measurement noise   |
| Reproducibility      | Fixed seed=42; configs stored in `configs/` YAML files        |

---

## 8. Threats to Validity

| Threat                           | Category | Mitigation                                                         |
|----------------------------------|----------|--------------------------------------------------------------------|
| Colab GPU variability            | External | Report GPU model; warmup epoch; median of 3 runs                   |
| Thermal throttling               | External | Short runs (5 epochs); monitor for anomalous slowdowns             |
| Single-GPU limitation            | Internal | Label as "wrapper overhead analysis"; provide theoretical scaling  |
| CIFAR-10 simplicity              | Internal | Chosen deliberately to isolate framework overhead; acknowledged    |
| Random seed variation            | Internal | Fixed `seed=42` + offset per repeat                                |
| I/O bottleneck                   | External | `num_workers=2`, `pin_memory=True`                                 |
| Background Colab processes       | External | Restart runtime before experimental runs                           |
| Gradient accumulation ≠ true DP  | Internal | Explicitly noted: grad accum has identical gradients, not averaged  |
