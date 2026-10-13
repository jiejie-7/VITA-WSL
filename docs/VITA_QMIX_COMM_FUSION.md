# VITA-QMIX communication-input/fusion experiment

## Source and isolation

Branch: `vita/qmix-comm-fusion`.
The implementation starts from the verified WSL deployment at
`/root/autodl-tmp/vita-speed-20261003/optimized-code`, commit
`fea6c762830b3fa5ac1ccadfaeff5cc8c536b082`, including its captured speed patch.
The original deployment and completed MMM2/1o2r runs are not modified.
WSL was unreachable during implementation; this work is not yet a WSL update.
No Mac VITA implementation is used as source.

## Three independently selectable changes

- `comm_schedule=immediate`: communication strength is exactly one at step zero.
  Sender/edge supervision and defense-gate schedules remain unchanged.
- `comm_input=augmented`: encode the same local input assembled by the pinned
  PyMARL2 controller: observation, previous behavior action one-hot, and sender
  ID one-hot. The first action input is zero. Online and target unroll the same
  replay action history; neither uses a predicted or future action as input.
- `comm_fusion=concat`: project VITA's aggregated message to the local hidden
  dimension, concatenate it with the local RNN hidden state, and apply an MLP
  Q correction. The correction is centered at zero communication:
  `Q = Q_local + strength * (F(h, c) - F(h, 0))`.
  Both MLP evaluations are batched in one call. This preserves the native local
  Q output for zero communication and keeps the local Q head trained on every
  TD update. The old hidden-state residual gate is not used or optimized here.

This is inspired by PyMARL2 QMIX-att's concatenation fusion, not the native
`att_rnn` agent. The attention/Trust/Recovery path remains VITA's. In particular,
the communication encoder is still a step-local encoder with a zero GRU initial
state; adding a previous action is not claiming a new recurrent message memory.

The pinned QMIX mixer, Double-Q, TD-lambda 0.6, learning rate, batch/replay
settings, topology and attack protocol are unchanged. This does not silently
adopt native QMIX-att's four-head attention or TD-lambda 0.3.

## Comparisons and compatibility

All three defaults apply consistently to both supported maps. Existing MMM2
results remain the old architecture; results must not be pooled as one method
without a matching architecture/version description. Adopting this version
for a formal comparison requires new training, not continuing old weights.

The explicit legacy overrides are:

```json
{"comm_schedule":"reference","comm_input":"observation","comm_fusion":"residual"}
```

New checkpoints record `communication_architecture`. Incompatible checkpoints
are rejected before loading weights. Legacy checkpoints require explicit
observation/residual mode. Strict replay/environment-RNG resume remains
unsupported. Changing gates during frozen testing is an intervention, not a
retrained ablation.

## Validation boundary

Run the complete backbone regression suite plus independent Clean and Mixed
20K SMAC smoke runs. Confirm TD/auxiliary gradients are finite, communication
has TD gradients at step zero, attack events replay consistently, final
checkpoints load, and Clean/attacked evaluation counters match the scenario.
Also smoke MMM2 to exercise its ten-agent dimensions and message-input width.
Smoke is functional evidence only, not evidence of convergence or better win
rate. No formal 2M/10M training is authorized by this implementation task.

The initial implementation left the evaluation runner's worker-seed issue
unchanged. The follow-up audit below fixes it before a learning test. Short
smoke win rates are still not formal performance estimates.

## Recorded validation: 2026-10-04 (Asia/Shanghai)

- 36 deterministic backbone tests passed.
- 1o2r Clean: 20,317 steps, 37 replay updates, all attack counters zero.
- 1o2r Mixed: 20,279 steps, 37 replay updates, all three attack counters positive
  in both training and 32-episode evaluation.
- MMM2 Mixed: 20,001 steps, 53 replay updates, all three attack counters positive
  in both training and 32-episode evaluation.
- All three final checkpoints loaded in independent evaluation processes.
- A disposable full-module update on 128 genuine episodes passed on each map.
  The original defense schedule was evaluated at a diagnostic 1.3M step value;
  this is not a claim that either model was trained to 1.3M. Local Q, encoder,
  attention, Trust, Recovery, router, concat Q head and mixer all updated, while
  target parameters remained frozen. No diagnostic updated weights were saved.
- Message input widths were 62 for 1o2r and 204 for MMM2; messages remain 128-d.

The 1o2r smoke explicitly uses `comm_sight_range=999` and `max_neighbors=2`, as
in the already checked geometry retest. The map YAML's radius default is not
changed by this task. Future 1o2r experiments must explicitly record the chosen
radius rather than accidentally returning to the disconnected radius-9 setup.

For MMM2, stride2 full-module validation peaked at 11,071.1 MiB, so that setting
must not be copied to an 8GB GPU. A separate fresh-process stride1 full-module
update passed under a 7,372.8 MiB PyTorch allocation cap, with batch128, cached
directions, 128 genuine episodes, and a 181-step unroll. Peak allocation was
2,133.5 MiB. TD loss, auxiliary loss and gradient norm matched the stride2 check.
The cap does not emulate RTX 5060 computation, bandwidth, non-PyTorch allocations
or future long-run worst cases; use stride1 for the local 8GB setup.

One initial memory-harness invocation failed before any SC2 run because runpy
did not add the sibling-tool import directory. The harness was corrected and
rerun in a new directory; model code and the passed smoke results were unchanged.

Audit root on AutoDL:
`/root/autodl-tmp/vita-speed-20261003/comm-fusion-audit-20261004`.
The implementation remains uncommitted in the isolated worktree, with a separate
base-speed patch and a task-only patch. Nothing was pushed or formally trained.

## Follow-up audit and learning-test authorization

The user subsequently requested a second audit and testing if checks pass.
The audit confirmed that the original runner used identical SC2 seeds across
workers and shared SC2 instances between training and evaluation. Training and
evaluation now have separate runners sharing only the current online model.
Training worker seed settings remain unchanged; evaluation workers use
`(training_seed + 1000000000 + worker_index) % (2**32 - 1)`. Evaluation restores
the main process Python, NumPy, CPU Torch and current-device CUDA RNG streams.
This corrects evaluation sampling without altering QMIX update density,
communication architecture, defense warmup or attack budgets. It also means
old online-evaluation curves are not directly equivalent evidence; frozen
comparisons must use the same corrected evaluator for both architectures.

Effective configuration records both worker-seed domains and actual environment
dimensions. Evaluation logs record seeds and trajectory hashes; identical
trajectories can naturally occur even with different seeds and are not by
themselves proof of an implementation error.

All 39 deterministic regressions pass, including independent seeds, unchanged
training seed arguments, evaluation RNG isolation and current online-model use.
Before the authorized independent 2M Clean learning test, repeat separate 20K
Clean/Mixed smoke jobs and checkpoint reloads under this corrected evaluator.
The 2M test is from scratch, seed1, radius999/max-neighbors2, immediate
communication, augmented sender input and concat Q correction. All other
learning parameters are derived from the previous radius999 Clean effective
configuration. It is a single-training-seed diagnostic, not a final paper result.

Follow-up audit root:
`/root/autodl-tmp/vita-speed-20261003/comm-fusion-recheck-20261004`.
WSL remains unreachable and has not been updated.
