# Vibration Trend Classification and Onset Estimation

[![Bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/firehorse20/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/firehorse20/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate when its baseline changed: sustained rise, persistent step, spike with recovery, no change, or insufficient data (rules A/B/C). A single Python 3.13 standard-library file, `main.py`, reads `MAKEFUN_INPUT_DIR/*.in` and writes `MAKEFUN_OUTPUT_DIR/*.out`.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## Method

Log-amplitude space throughout. Low "floor" readings of inactive periods are separated from active ones (largest log-gap split, guarded against lone high glitches and genuine low pre-step baselines); insufficient-data rules A (fewer than 15 active readings) and B (active span under 14 days) apply first, and rule C (a compact 2–5 reading tail at the very end) is checked when no change is confirmed. Block medians are fit with step / rise / constant / linear models via prefix sums. A spike needs a peak and a recovery, confirmed by a reading-level run whose peak is not its first reading, so a restart transient is not mistaken for a spike. Onset is a local trigger scan from two blocks before the coarse split, with a continued-rise test for rises so pre-onset drift is not mistaken for the onset.

## Results

8/8 public dev cases pass the kit checker (label + onset within ±4 days); ~0.04 s per case; a 30,000-reading case runs in ~0.17 s (limit 1.2 s); two runs produce byte-identical output.

---

Optional: earn referral rewards, a second way to make money — [sign up with my referral link](https://make.fun/?ref=37p83wrx)
