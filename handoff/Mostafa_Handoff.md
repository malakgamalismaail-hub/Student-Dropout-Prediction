# Mostafa — Big Data Processing & Benchmarking Handoff

## Scope
This package contains the independent Big Data processing and benchmarking workstream. It does not include or alter the team's original model, dashboard, data file, SHAP/fairness artifacts, report, or presentation.

## Dataset and workload design
The base dataset contains 4,424 rows. Benchmarks used 1x (4,424), 10x (44,240), and 100x (442,400) workloads. The larger workloads are replicated copies used only to test computational behavior; they are not additional real students and must not be used for model training, evaluation, or fairness claims.

## Execution evidence
The Colab run supplied by the user reports 36 successful runs: 9 Pandas and 27 PySpark, three repetitions per configuration, across Spark local[1], local[2], and local[4]. All runs passed validation and there were no invalid runs. The benchmark compares equivalent ingestion, quality checks, group aggregations, and materialized small outputs.

Environment: Python 3.13.18, Pandas 2.2.3, PySpark 4.0.1, Java 21, Linux, 2 CPU cores, 12.67 GB RAM. This is local Spark execution, not a physical multi-machine cluster.

## Results (median runtime)
| Workload | Rows | Pandas | Spark local[1] | Spark local[2] | Spark local[4] |
|---|---:|---:|---:|---:|---:|
| 1x | 4,424 | 0.048294 s | 31.427617 s | 32.969895 s | 31.039750 s |
| 10x | 44,240 | 0.227103 s | 34.455469 s | 35.058292 s | 35.818712 s |
| 100x | 442,400 | 2.158552 s | 48.018672 s | 50.241319 s | 54.202530 s |

Pandas is faster for all tested workloads in this local environment. This does not establish that Pandas is universally faster; Spark's startup/JVM and distributed-processing overhead are significant for these workload sizes. Increasing local parallelism did not improve runtime here. `local[4]` does not mean four physical CPU cores were available; the reported environment has two CPU cores.

## Validation and limitations
All 36 runs are reported as `validation_passed=True`, with zero invalid runs and 0.01 numerical tolerance. The historical Spark output cross-checks for target distribution, gender analysis, and academic performance were also reported as matching. The full raw 36-run CSV was present in the user's Colab workspace but was not attached to this ChatGPT session; this handoff therefore includes grouped summary measurements and a concise execution record, not a reconstructed raw-run file.

Peak memory is an estimate from sampled process-tree RSS (50 ms sampling) and includes the Spark JVM.

## Reproduction
From the project workspace, run:
`python scripts/benchmark_runner.py --data PATH_TO_data.csv --workloads 1,10,100 --repetitions 3 --spark`

Use the supplied Colab notebook for an upload-based run without mounting Google Drive.
