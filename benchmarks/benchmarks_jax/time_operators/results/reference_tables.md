# Reference timings, phase 1a (before), Apple arm64 CPU, 2026-11-04/05

Reference = 1-min load <= 2 before the run; 5 interleaved rounds, one fresh process per run; us/step = median warm call / (n x batch). Spread = (max-min)/median. Per-call python overhead of the API is ~100 us (call_overhead_rk4_n1), so small-n rows are dominated by it.

### results/2026-11-04_full_c1.jsonl

| variant | refs/runs | median us/step | spread | ns/item-step | compile s | cold compiles | temp MB | rss MB | flag |
|---|---|---|---|---|---|---|---|---|---|
| api_fwd_n10_b1 | 5/5 | 1.621e+04 | 1.1% | - | 0.37 | 1 | 29.1 | 391.9 |  |
| hand_fwd_n10_b1 | 5/5 | 1.627e+04 | 2.3% | - | 0.35 | 1 | 29.1 | 396.2 |  |
| api_fwd_n100_b1 | 5/5 | 1.685e+04 | 1.1% | - | 0.42 | 1 | 30.9 | 400.8 |  |
| hand_fwd_n100_b1 | 5/5 | 1.69e+04 | 1.9% | - | 0.35 | 1 | 30.9 | 399.3 |  |
| api_fwd_n10_b8 | 5/5 | 1.67e+04 | 3.5% | - | 0.48 | 1 | 106 | 586.4 |  |
| hand_fwd_n10_b8 | 5/5 | 1.665e+04 | 1.1% | - | 0.44 | 1 | 106 | 584.9 |  |
| api_grad_n10_b1 | 5/5 | 5.706e+04 | 4.5% | - | 1.57 | 1 | 2.68e+03 | 3062.1 |  |
| hand_grad_n10_b1 | 5/5 | 5.585e+04 | 9.3% | - | 1.47 | 1 | 2.68e+03 | 3081.5 | SPREAD>5% |
| api_grad_n10_b8 | 5/5 | 5.864e+04 | 3.6% | - | 6.01 | 1 | 2.13e+04 | 20656.7 |  |
| hand_grad_n10_b8 | 5/5 | 5.882e+04 | 4.0% | - | 5.76 | 1 | 2.13e+04 | 20861.0 |  |
| api_grad_n100_b1 | 5/5 | 5.552e+04 | 2.2% | - | 8.46 | 1 | 2.59e+04 | 25029.2 |  |
| hand_grad_n100_b1 | 5/5 | 5.502e+04 | 19.5% | - | 6.21 | 1 | 2.59e+04 | 25044.1 | SPREAD>5% |
| hand_gradremat_n100_b1 | 5/5 | 5.182e+04 | 2.5% | - | 0.98 | 1 | 191 | 1172.3 |  |
| fno_alone_fwd | 8/8 | 4800 | 2.5% | - | 0.19 | 1 | 22.3 | 357.3 |  |
| fno_alone_vjp | 8/8 | 1.086e+04 | 11.0% | - | 0.33 | 1 | 51.2 | 489.7 | SPREAD>5% |

### results/2026-11-04_full_c2.jsonl

| variant | refs/runs | median us/step | spread | ns/item-step | compile s | cold compiles | temp MB | rss MB | flag |
|---|---|---|---|---|---|---|---|---|---|
| rk4_n100 | 5/5 | 1.038 | 5.7% | - | 0.04 | 1 | 0.00212 | 219.7 | SPREAD>5% |
| rk4_n1000 | 5/5 | 0.1226 | 9.2% | - | 0.04 | 1 | 0.0165 | 219.8 | SPREAD>5% |
| rk4_n10000 | 5/5 | 0.0363 | 8.8% | - | 0.04 | 1 | 0.161 | 218.2 | SPREAD>5% |
| euler_n100 | 5/5 | 1.008 | 8.1% | - | 0.03 | 1 | 0.00193 | 220.6 | SPREAD>5% |
| euler_n1000 | 5/5 | 0.1141 | 7.4% | - | 0.03 | 1 | 0.0163 | 216.4 | SPREAD>5% |
| euler_n10000 | 5/5 | 0.01893 | 7.4% | - | 0.03 | 1 | 0.16 | 217.6 | SPREAD>5% |
| verlet_n100 | 5/5 | 1.849 | 6.8% | - | 0.06 | 3 | 0.00212 | 224.5 | SPREAD>5% |
| verlet_n1000 | 5/5 | 0.1889 | 7.6% | - | 0.06 | 3 | 0.0165 | 223.4 | SPREAD>5% |
| verlet_n10000 | 5/5 | 0.02949 | 9.5% | - | 0.06 | 3 | 0.16 | 221.1 | SPREAD>5% |
| hand_rk4_n100 | 5/5 | 0.09583 | 9.6% | - | 0.03 | 1 | 0.00212 | 215.8 | SPREAD>5% |
| hand_rk4_n1000 | 5/5 | 0.03375 | 7.8% | - | 0.03 | 1 | 0.0165 | 218.7 | SPREAD>5% |
| hand_rk4_n10000 | 5/5 | 0.02581 | 2.9% | - | 0.03 | 1 | 0.161 | 216.2 |  |
| hand_euler_n100 | 5/5 | 0.07958 | 11.0% | - | 0.03 | 1 | 0.00193 | 219.4 | SPREAD>5% |
| hand_euler_n1000 | 5/5 | 0.01537 | 12.5% | - | 0.03 | 1 | 0.0163 | 220.7 | SPREAD>5% |
| hand_euler_n10000 | 5/5 | 0.01001 | 7.0% | - | 0.03 | 1 | 0.16 | 219.1 | SPREAD>5% |
| call_overhead_rk4_n1 | 5 | - | - | - | - | - | - | - | 98.99993892759085 |
| phases_rk4 | 5 | - | - | - | - | - | - | - | {"start": 2, "cold": 1, "n_change": 1, "rebuild_same_flow": 1, "dt_change": 1} |
| phases_verlet | 5 | - | - | - | - | - | - | - | {"start": 1, "cold": 3, "n_change": 2, "rebuild_same_flow": 1, "dt_change": 1} |
| jaxpr_histograms | 5 | - | - | - | - | - | - | - |  |
| handcond_euler_n10000 | 5/5 | 0.009117 | 19.2% | - | 0.03 | 1 | 0.16 | 215.9 | SPREAD>5% |
| handcond_rk4_n10000 | 4/4 | 0.01536 | 6.0% | - | 0.04 | 1 | 0.161 | 218.2 | SPREAD>5% |

### results/2026-11-04_full_c3.jsonl

| variant | refs/runs | median us/step | spread | ns/item-step | compile s | cold compiles | temp MB | rss MB | flag |
|---|---|---|---|---|---|---|---|---|---|
| rk4_b10000 | 5/5 | 57.44 | 7.1% | 5.744 | 0.07 | 2 | 16.6 | 279.2 | SPREAD>5% |
| rk4_b100000 | 5/5 | 294 | 1.1% | 2.94 | 0.07 | 2 | 166 | 874.3 |  |
| verlet_b10000 | 5/5 | 25.57 | 6.7% | 2.557 | 0.08 | 4 | 16.2 | 328.7 | SPREAD>5% |
| verlet_b100000 | 5/5 | 215.1 | 1.6% | 2.151 | 0.09 | 4 | 162 | 716.5 |  |
| gradmlp_b10000 | 5/5 | 1229 | 2.6% | 122.9 | 0.12 | 1 | 728 | 987.0 |  |
