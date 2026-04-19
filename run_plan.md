# Run Plan Table

**Assignment:** A03 — Sprint 4 Bridge (Deliverable 1B)  
**System:** ResNet-18 / CIFAR-10 / Single T4 GPU (Colab)

---

## Run Plan

| Run ID | Strategy            | AMP | Grad Accum Steps | Effective Batch | What Is Held Constant        | Expected Outcome (Prediction)                              | Metric(s) / Plot(s) Produced        |
|--------|---------------------|-----|-------------------|-----------------|------------------------------|-------------------------------------------------------------|--------------------------------------|
| R1     | Single GPU (vanilla)| Off | 1                 | 128             | Model, dataset, lr, epochs   | Reference performance baseline                              | Time/epoch, throughput, accuracy     |
| R2     | DataParallel        | Off | 1                 | 128             | Same as R1                   | Slight overhead (~2-5%) due to wrapper on single GPU        | Throughput, speedup, memory          |
| R3     | DDP (world_size=1)  | Off | 1                 | 128             | Same as R1                   | Small overhead from DDP initialization and gradient hooks   | Throughput, speedup, memory          |
| R4     | Single GPU          | On  | 1                 | 128             | No parallelization wrapper   | ~30-50% throughput gain from FP16 compute on T4 Tensor Cores| Throughput, speedup, memory          |
| R5     | Single GPU          | Off | 4                 | 512 (effective) | No parallelization, no AMP   | Slightly lower throughput (extra forward passes per step)   | Throughput, memory comparison        |
| R6     | DDP (world_size=1)  | On  | 1                 | 128             | DDP wrapper, no grad accum   | AMP benefit minus DDP overhead; net positive speedup        | Throughput, speedup                  |
| R7     | DDP (world_size=1)  | Off | 4                 | 512 (effective) | DDP wrapper, no AMP          | Lower throughput than R3 due to accumulation overhead        | Throughput, memory                   |
| R8     | DDP (world_size=1)  | On  | 4                 | 512 (effective) | DDP wrapper                  | Best throughput of DDP variants (~20%+ over R1 from AMP)    | Throughput, speedup (hypothesis test)|

---

## Summary of Comparisons

**Parallelization strategy comparisons (Step 1):**
- R1 vs R2 vs R3 → overhead of DataParallel vs DDP on single GPU

**Optimization ablations (Step 2):**
- R1 vs R4 → AMP effect (compute-side optimization)
- R1 vs R5 → Gradient accumulation effect (communication-side proxy)
- R3 vs R6 → AMP under DDP
- R3 vs R7 → Gradient accumulation under DDP
- R8 → Combined (hypothesis test configuration)

**Figures planned:**
1. Bar chart: throughput (samples/sec) across all 8 runs
2. Bar chart: speedup relative to R1 baseline
3. Bar chart: peak GPU memory usage across all 8 runs
