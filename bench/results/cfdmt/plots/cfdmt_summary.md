| Platform | Time per block | Real-time factor | Coarse trials | DM rows | Useful fraction | Engine memory (estimate) | Peak memory (measured) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA RTX 6000 Ada Generation | 2.9 ms | 46.76× | 1 | 37 | 79% | 825 MiB | 1042 MiB |
| AMD EPYC 9654 96-Core Processor, 8 threads | 44.9 ms | 3.06× | 1 | 37 | 79% | 825 MiB | 1137 MiB |

Time per block (GPU: median of 3 after warm-up; CPU: one measurement). *Engine memory*: the plan's estimate (`memory_estimate()`, a lower bound); *peak memory*: process peak resident set size (CPU) or device memory in use (GPU) of the same run.

dmt version(s): 0.9.0; FFTW planner: measure.
