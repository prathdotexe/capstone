# SkyGuard AI — Honest Evaluation Report

- **Test span**: 8784.2 station-hours (year 2016, touched once)
- **Headline false-alert budget**: 0.5 incidents per 1,000 station-hours (calibrated on validation)
- **Fault Confidence Brier Score (Test)**: `0.0376`
- **Evaluation policy**: Strict event-level matching with **zero point adjustment**.

## 1. Ablation Comparison at Headline Budget (0.5 / 1,000h)

| System / Ablation | Event Recall | Median Delay | Localisation Acc | Control Retention | Test Clean FA/1000h (Confirmed) | Point PR-AUC (Ref) |
|---|---:|---:|---:|---:|---:|---:|
| Rules only | 90.7% (68/75) | 0 min | 95.6% | 96.0% | 0.68 | 0.603 |
| Rules + seasonal residual | 54.7% (41/75) | 0 min | 78.0% | 96.0% | 1.14 | 0.048 |
| + Isolation Forest | 54.7% (41/75) | 0 min | 78.0% | 100.0% | 0.34 | 0.048 |
| + LSTM (Full system) | 76.0% (57/75) | 0 min | 86.0% | 100.0% | 0.46 | 0.050 |
| Without cross-channel features | 56.0% (42/75) | 0 min | 73.8% | 98.7% | 0.68 | 0.046 |
| Without baseline freeze | 85.3% (64/75) | 0 min | 93.8% | 100.0% | 0.46 | 0.073 |
| Without provisional revision | 76.0% (57/75) | 0 min | 86.0% | 100.0% | 0.80 | 0.050 |

## 2. Per-Fault-Type Breakdown (Rules Only vs. Full System)

| Fault Type | Rules Recall | Rules Delay | Full System Recall | Full Delay | Full Localisation |
|---|---:|---:|---:|---:|---:|
| Replay | 100.0% | 0.0 steps | 100.0% | 0.0 steps | 46.7% |
| Drift | 66.7% | 51.0 steps | 60.0% | 54.0 steps | 100.0% |
| Spike | 100.0% | 0.0 steps | 86.7% | 0.0 steps | 100.0% |
| Frozen | 86.7% | 29.0 steps | 40.0% | 92.0 steps | 100.0% |
| Gap | 100.0% | 0.0 steps | 93.3% | 0.0 steps | 100.0% |

## 3. Budget Sweep (0.25, 0.5, 1.0 per 1,000 station-hours)

| Budget (/1000h) | Rules Recall | Rules Clean FA/1000h | Full System Recall | Full Clean FA/1000h (Confirmed) |
|---:|---:|---:|---:|---:|
| 0.25 | 88.0% | 0.46 | 73.3% | 0.46 |
| 0.5 | 90.7% | 0.68 | 76.0% | 0.46 |
| 1.0 | 92.0% | 0.68 | 57.3% | 0.34 |

## 4. Natural Episodes (Excluded from All Fits)

### Real 2011-06-06 pressure fault (p=913.6..918.5 mbar)
- **rules_only**: 1 incidents -> pressure:CLOSED(CONFIRMED_FAULT->CLOSED)
- **no_baseline_freeze**: 1 incidents -> pressure:CLOSED(OPEN_PROVISIONAL->CONFIRMED_FAULT->CLOSED)
- **full_system**: 1 incidents -> pressure:CONFIRMED_FAULT(OPEN_PROVISIONAL->CONFIRMED_FAULT)

### Genuine RH=100% saturation plateau (2013-11-22..24, 239 steps)
- **rules_only**: 0 incidents -> No incidents opened
- **no_baseline_freeze**: 0 incidents -> No incidents opened
- **full_system**: 0 incidents -> No incidents opened

### Genuine summer convective cooling drop (2015-07-05)
- **rules_only**: 0 incidents -> No incidents opened
- **no_baseline_freeze**: 0 incidents -> No incidents opened
- **full_system**: 0 incidents -> No incidents opened

