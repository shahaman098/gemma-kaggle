# Budget ledger

Source: `artifacts/kernels/out_gemma4-agent-confirm-72/diag_summary.csv`

Budget: **12 h** across **120** tasks (pessimistic: 129).
Reserve for sandbox setup and harness overhead: **30 min**.

The simulation assumes a task cut off by the cap does not resolve, which is
what the 5-minute run showed. It is an upper bound on the loss: a task that
ran long might still have resolved with a smaller edit.

## datasets_krisshah123_gemma4_agent_arm_n

- Observed tasks: 72
- Mean / median / p90: 374s / 403s / 488s
- Resolved: 28/72

| Cap (min) | Resolved kept | Lost to cap | Projected 120-task hours | Fits 12 h |
| ---: | ---: | ---: | ---: | :---: |
| 4.5 | 14/28 | 14 | 8.21 | yes |
| 5.0 | 16/28 | 12 | 8.90 | yes |
| 5.5 | 19/28 | 9 | 9.54 | yes |
| 6.0 | 20/28 | 8 | 10.13 | yes |
| 6.5 | 21/28 | 7 | 10.69 | yes |
| 7.0 | 22/28 | 6 | 11.19 | yes |
| 8.0 | 24/28 | 4 | 12.07 | no |

Largest cap that fits with reserve: **7.34 min** for 120 tasks, **6.51 min** for 129 tasks.

## datasets_krisshah123_gemma4_agent_arm_v2

- Observed tasks: 72
- Mean / median / p90: 361s / 364s / 485s
- Resolved: 28/72

| Cap (min) | Resolved kept | Lost to cap | Projected 120-task hours | Fits 12 h |
| ---: | ---: | ---: | ---: | :---: |
| 4.5 | 18/28 | 10 | 8.00 | yes |
| 5.0 | 18/28 | 10 | 8.66 | yes |
| 5.5 | 20/28 | 8 | 9.28 | yes |
| 6.0 | 22/28 | 6 | 9.83 | yes |
| 6.5 | 25/28 | 3 | 10.30 | yes |
| 7.0 | 25/28 | 3 | 10.73 | yes |
| 8.0 | 26/28 | 2 | 11.45 | yes |

Largest cap that fits with reserve: **8.16 min** for 120 tasks, **6.96 min** for 129 tasks.

## What the ledger says

- The observed mean is already at or above the 6-minute-per-task line.
- A cap that merely matches the mean still leaves no room for the slow tail;
  the safe cap is set by the projected total, not by the mean.
- Any next-cycle bundle should be tested at the safe cap, not at 8 minutes,
  and should record the same per-task ledger.

## Limits

- One 72-task sample; the hidden set may be faster or slower.
- The simulation does not model partial credit or a late-but-correct patch.
- Setup time is a reserve constant, not a measured per-task value.

