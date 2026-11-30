# Feature Experiments

Walk-forward backtest window: **2022–2026** (train on all prior seasons, test on the target season). Metrics are out-of-fold on the holdout season unless noted.

| Date | Feature set | Accuracy | Log loss | Brier | AUC | Decision |
|---|---|---:|---:|---:|---:|---|
| 2026-11-24 | Base 21 pairwise features | 0.5986 | 0.6640 | 0.2358 | 0.6264 | baseline |
| 2026-11-24 | + Rest-day (B2B, 3-in-4, rest_diff) | 0.5978 | 0.6642 | 0.2359 | 0.6261 | ❌ Reject |
| 2026-11-24 | + Rolling team-stats (pass/rush EPA) | 0.6048 | 0.6615 | 0.2345 | 0.6356 | ✅ Accept |
| 2026-11-24 | + Snap-count aggregates | 0.6071 | 0.6632 | 0.2354 | 0.6299 | ❌ Reject |
| 2026-11-24 | + Next-gen stats (rolling) | 0.6379 | 0.6316 | 0.2204 | 0.6908 | ✅ Accept |
| 2026-11-24 | + PFR advanced stats | 0.6380 | 0.6370 | 0.2230 | 0.6840 | ❌ Reject |
| 2026-11-24 | + Roster continuity | 0.6379 | 0.6310 | 0.2200 | 0.6936 | ❌ Reject (neutral) |
| 2026-11-24 | + Participation | 0.6387 | 0.6403 | 0.2235 | 0.6899 | ❌ Reject |
| 2026-11-24 | + FTN charting | 0.6418 | 0.6314 | 0.2205 | 0.6915 | ❌ Reject |

## Hockeypicks (NHL) experiments

| Date | Model | Metric | Before | After | Decision |
|---|---|---|---:|---:|---|
| 2026-11-29 | Spread logistic (Brier) | Brier | 0.2198 (base) | **0.2127** | ✅ Accept — validated |
| 2026-11-29 | Spread log loss | LogLoss | 0.6315 (base) | **0.6152** | ✅ Accept (accuracy 67.47%) |
| 2026-11-29 | Total over-5.5 (Brier) | Brier | 0.2446 (base) | 0.2448 | ❌ Reject — experimental, no auto-stake |
| 2026-11-24 | Fatigue (3 features) | Brier | 0.2288 | 0.2299 | ❌ Reject (see `scripts/eval_fatigue_features.py`) |
| 2026-11-24 | Fatigue threshold/interaction | Brier | 0.2288 | 0.2299 | ❌ Reject |
| 2026-11-25 | Depth (Top-3 vs depth split) | Brier/ΔAUC | — | −0.00002 / +0.00005 | ❌ Reject |

## Rejected — do not re-open without a new gate

- **Fatigue** (continuous and threshold/interaction): rejected on the 2022–2026 walk-forward. Gate: ≥4/5 consistent season signs, latest season non-negative, CI > 0.
- **Depth**: rejected (points +0.00001 Brier / −0.00001 AUC; both −0.00002 / +0.00005). Stays out of the 21-feature schema.
- **Total goals model**: no validated edge over base rate. Ships as experimental with a visible warning and `stake_enabled: false`.

## Accepted

- **Spread logistic + margin regressor**: validated, normal +EV and Quarter-Kelly.
- **Rolling pre-game team form (Elo, xG%, Fenwick%, GSAx, save%)**: core schema.
- **Pre-game rolling features helper** (`src/features.py`): centralizes the NFL-style `(cumsum - current) / prior_n` pattern.
- **Calibration manifest** (`models/calibration.json`, 2026-11-29): `enabled` is derived from measured improvement, not assumed. Current: pairwise temperature ✅, spread ✅, total over-5.5 ❌.