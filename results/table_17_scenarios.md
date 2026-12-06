# The 17 scenarios

3700 evaluation episodes: 17 scenarios on 50 reserved worlds (seeds 90000--90049), 16 STA, 760-way joint action.

Energy efficiency is a ratio of means, mean(E)/mean(throughput). Error bars elsewhere: 95% bootstrap CI over the 50 evaluation worlds, 2000 resamples.

| # | Scenario | Type | n | E (J) | Thr. (Mb/s) | J/Mb/s | Fairness | Delay (ms) | Viol. (%) | OFDMA (%) |
|--:|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | No TWT, no OFDMA | baseline | 1 | 441.1 | 24.95 | 17.68 | 0.413 | 2637 | 23.9 | 0.0 |
| 2 | Static TWT | baseline | 1 | 173.3 | 21.03 | 8.24 | 0.413 | 2789 | 36.5 | 0.0 |
| 3 | Static TWT + OFDMA | baseline | 1 | 282.2 | 19.82 | 14.24 | 0.415 | 2823 | 39.5 | 100.0 |
| 4 | Random TWT | baseline | 1 | 171.1 | 14.47 | 11.83 | 0.381 | 3159 | 63.1 | 0.0 |
| 5 | Random TWT + OFDMA | baseline | 1 | 228.5 | 13.51 | 16.92 | 0.387 | 3188 | 66.1 | 100.0 |
| 6 | OFDMA only, no TWT | baseline | 1 | 477.8 | 24.30 | 19.67 | 0.413 | 2652 | 25.4 | 100.0 |
| 7 | Random joint action | baseline | 1 | 198.8 | 14.29 | 13.91 | 0.378 | 3157 | 63.4 | 47.6 |
| 8 | Hand-designed, OFDMA on | baseline | 1 | 265.5 | 18.37 | 14.45 | 0.407 | 2904 | 42.8 | 100.0 |
| 9 | Hand-designed, free choice | baseline | 1 | 166.5 | 19.22 | 8.66 | 0.404 | 2888 | 40.7 | 0.0 |
| 10 | IQL | offline | 10 | 103.8 | 21.13 | 4.91 | 0.417 | 2786 | 36.9 | 0.0 |
| 11 | Dueling+CQL | offline | 10 | 145.5 | 20.07 | 7.25 | 0.412 | 2844 | 40.8 | 5.5 |
| 12 | DQN+CQL | offline | 10 | 146.4 | 19.88 | 7.36 | 0.413 | 2851 | 40.8 | 7.4 |
| 13 | DDQN | offline | 10 | 221.1 | 15.44 | 14.32 | 0.386 | 3091 | 58.2 | 48.1 |
| 14 | BC | offline | 10 | 222.1 | 15.74 | 14.11 | 0.391 | 3083 | 58.5 | 51.7 |
| 15 | PPO | online | 5 | 177.7 | 13.15 | 13.51 | 0.378 | 3197 | 68.6 | 8.9 |
| 16 | A2C | online | 5 | 120.3 | 21.33 | 5.64 | 0.421 | 2767 | 34.9 | 0.0 |
| 17 | DQN | online | 5 | 442.1 | 21.53 | 20.53 | 0.417 | 2759 | 33.2 | 73.2 |
