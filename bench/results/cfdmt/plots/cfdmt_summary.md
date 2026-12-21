| Platform | Time per block | Real-time factor | Coarse trials | DM rows | Useful fraction | Engine memory (estimate) | Peak memory (measured) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA RTX 6000 Ada Generation | 2.8 ms | 48.91× | 1 | 37 | 79% | 825 MiB | 924 MiB |
| AMD EPYC 9654 96-Core Processor, 8 threads | 46.5 ms | 2.96× | 1 | 37 | 79% | 825 MiB | 1139 MiB |

Time per block (GPU: median of 3 after warm-up; CPU: one measurement). *Engine memory*: the plan's estimate (`memory_estimate()`, a lower bound); *peak memory*: process peak resident set size (CPU) or device memory in use (GPU) of the same run.

dmt version(s): 0.9.5; FFTW planner: measure.
