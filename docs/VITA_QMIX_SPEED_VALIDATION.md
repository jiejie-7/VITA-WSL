# VITA-QMIX Clean speed validation (2026-10-01)

## Scope and provenance

All sources and experiments are from WSL, not the Mac checkout.

- Worktree: `/home/jiejie/VITA/.worktrees/vita-qmix-backbone`
- Branch: `vita/qmix-backbone`
- Baseline commit: `fea6c762830b3fa5ac1ccadfaeff5cc8c536b082`
- VITA source: `9c9aa27dc677328b2792bc957493fa13e0249ae0`
- Pinned PyMARL2: `8ccac7c5aa134422a2e3009be735d23cdf8ce2f8`
- Runtime: local WSL RTX 5060 (8 GiB physical VRAM), SC2 4.10.

The original VITA modules, joint-attack budget, topology, exploration,
replay capacity, update frequency and QMIX hyperparameters are unchanged.
The native PyMARL2 source remains locked and unmodified. Each run records
effective configuration, source hashes and import paths in its output.

## Changes

1. Explicit Clean transport bypasses zero-budget attack-direction generation
   and perturbation arithmetic. It still gathers the same sender messages,
   applies the original validity mask and produces the same zero labels.
   This shortcut depends on the public scenario, never on evaluation labels.
   Mixed and frozen attacked scenarios retain the original transport path.
2. TD/Q(lambda) targets use one batched reverse recursion instead of a
   separate reverse recursion for each episode-length group. Each row keeps
   its genuine final bootstrap; terminal and padded values retain the
   pinned official formula. No change to target cadence or optimizer steps.
3. SIGINT/SIGTERM now request a stop at a completed sampling/update boundary.
   The handler itself never saves. A controlled stop saves model, target and
   optimizer files plus `training_state.json`, writes `STOPPED`, and closes
   workers. This is not strict resume: replay, environments and process RNG
   states are not restored. SIGKILL, OOM and power loss cannot use this path.
4. Clean training evaluation is restored to pinned PyMARL2 defaults:
   `test_nepisode=32`, `test_interval=10000`. The earlier 64/100000 overrides
   are not retained. Final frozen tests may explicitly choose another count.

Activation checkpointing remains enabled. Turning it off is not safe or
faster on this machine with the full communication path.

## Regression and paired optimizer-step evidence

`tests/test_vita_qmix_backbone.py`: 26 tests passed. New coverage includes
Clean messages/labels/input gradients/RNG equivalence, batched targets
against pinned TD/Q(lambda) functions for varied lengths and termination,
complete Clean optimizer updates, and deferred signal handling. Existing
no-communication native-QMIX equivalence, label independence and attacked
transport checks remain in the suite.

`tools/benchmark_vita_qmix_speed.py` collects 128 genuine MMM2 episodes,
then restores identical models, optimizer states and RNG for each trial.
Both paired batches include 180-step episodes (cropped length 181).
The 100K/1.3M settings below are diagnostic warmup schedules, not trained
1.3M models or evidence of long-run convergence.

Clean paired results, median of three trials, seconds per learner update:

| Variant | 100K schedule | 1.3M full-module schedule |
| --- | ---: | ---: |
| Original transport and grouped targets | 4.986 | 6.913 |
| Clean shortcut only | 2.132 | 4.184 |
| Clean shortcut and batched targets | 2.089 | 4.195 |
| Both, activation checkpoint disabled | 2.608 | 72.299 |

All paired trials have maximum absolute parameter and gradient difference
zero, equal reputation state and equal losses. The main gain is the Clean
shortcut; target-only recursion drops from about 33 ms to 10-12 ms.

With checkpointing, full-module CUDA allocation peaks at about 1.38 GiB.
Without it, the full-module test reports about 18.79 GiB CUDA allocation
and severe slowdown. That allocation is not physical VRAM; WSL/WDDM can
spill beyond the physical 8 GiB. Do not disable checkpointing globally.
The benchmark now defaults to an 80% CUDA allocator cap and supports
`--variants` so unsafe variants need not be repeated.

Mixed paired results, one trial per diagnostic schedule:

| Variant | 100K schedule | 1.3M full-module schedule |
| --- | ---: | ---: |
| Original grouped targets | 5.413 | 7.764 |
| Batched targets | 5.370 | 7.536 |

Mixed parameter and gradient differences are zero; reputation is equal.
These single-trial timings do not establish a material Mixed speedup.
The Clean transport shortcut is deliberately not applied to Mixed.

Evidence directories under the worktree:

- `qmix-runs/smoke/speed_pair_clean_20261001`
- `qmix-runs/smoke/speed_pair_mixed_20261001`

## Controlled Clean integration and restart

Integration run: `qmix-runs/smoke/clean_speed_stop_100k_20261001`.
It is configured with a 200K ceiling and intentionally stopped after at
least 100K at a complete update boundary, to exercise real signal saving.
Core parameters are p8, batch 128, replay 5000, Adam lr 0.001,
TD(lambda) 0.6, checkpointing enabled, Clean shortcut enabled, seed 1,
32-episode evaluations every 10K steps. Actual result: 100,934 steps,
394 learner updates, 10 evaluations of 32 episodes, cumulative 147.08 FPS,
and peak CUDA allocation 751.68 MiB. All training/evaluation attack counts
are zero; recorded losses and gradients are finite. This is an early
integration test before the full Trust/Recovery warmup, not convergence.

`tools/check_vita_qmix_stop.py` sent SIGTERM to the explicitly identified
smoke PID only after 100K. It verified a normal exit, `STOPPED` without
`FAILED`/`COMPLETE`, five nonempty model/optimizer files, and matching step
and update metadata. The result is saved as `stop_validation.json`.
The saved 100,934-step checkpoint was then reloaded through the real frozen
entry, with evaluation seed 1101 and 32 Clean episodes, in
`frozen_reload_clean`. That run exited successfully with `COMPLETE` and
zero attack counts. Its early win rate of zero is not a performance claim.
The final source state passed all 26 regression tests again (exit 0).

The earlier `paper-runs/main/MMM2/VITA_QMIX/clean_10m/seed1` was
intentionally interrupted around 203K before its first 500K save point.
Its logs/configuration are preserved; it has no saved weights. Its
KeyboardInterrupt/FAILED marker is an intentional stop, not a learning
failure. Do not label the new run as resumed from that directory.

Restart launched successfully in a new
`/home/jiejie/VITA/paper-runs/main/MMM2/VITA_QMIX/clean_10m_speed_v2/seed1`
directory, using tmux `vita-qmix-mmm2-clean-v2-10m`. It is a fresh seed1
10M run, not a resume. A post-launch check confirmed 13,502 steps, 28
actual learner updates, finite loss/gradient, two 32-episode Clean
evaluations with zero attack counts, and the requested p8/batch128/replay5000,
lr0.001/TD(lambda)0.6 configuration. Its initial cumulative FPS was 147.15.
Periodic checkpoints remain every 500K, plus final/controlled-stop saving.
No other GPU experiment was started alongside it. Changes remain
uncommitted on `vita/qmix-backbone`; no commit or push was requested.

Do not overwrite old runs or run two GPU experiments together. Smoke and
initial-run FPS are early-stage measurements; paired learner-step speed
must not be presented as end-to-end or full-training FPS.
