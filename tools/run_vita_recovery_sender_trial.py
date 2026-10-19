"""Serial sender-conditioning preflight and one from-scratch matched attack trial."""
from __future__ import annotations

import copy
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/home/jiejie/VITA/paper-runs')
BASELINE = RUNS / 'development/1o_10b_vs_1r/VITA_QMIX_ATT/full_aux_isolated_random_mixed_2m_20261018/seed1'
OUTPUT = RUNS / 'development/1o_10b_vs_1r/VITA_QMIX_ATT/sender_conditioned_aux_isolated_random_mixed_2m_r2_20261018/seed1'
PREFLIGHT = OUTPUT.with_name('seed1_preflight')
QUEUE = RUNS / 'queues/vita_sender_conditioned_mixed_2m_r2_20261018'
RUNTIME = {'device', 'n_agents', 'n_actions', 'state_shape', 'obs_shape', 'environment_info',
           'environment_worker_seeds', 'communication_architecture'}
STATE = {}
CHILD = None
STOP = False


def stamp():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def write(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def state(**values):
    STATE.update(values, supervisor_pid=os.getpid(), updated_beijing=stamp())
    write(QUEUE / 'state.json', STATE)


def recipe():
    values = {k: copy.deepcopy(v) for k, v in json.loads((BASELINE / 'effective_config.json').read_text()).items()
              if k not in RUNTIME}
    values['recovery_sender_conditioning'] = True
    assert values['auxiliary_gradient_route'] == 'full_vita_auxiliary_q_gradient_isolation_v1'
    assert values['t_max'] == 2000000 and values['seed'] == 1
    assert values['attack_scenario'] == 'mixed' and values['eval_scenario'] == 'seen_random_joint'
    assert values['key_risk_policy'] == 'node_odds_cap' and values['module_ablation'] == 'none'
    assert values['checkpoint_path'] == '' and not values['evaluate']
    return values


def hashes():
    paths = list((ROOT / 'src/vita_qmix').glob('*.py'))
    paths += list((ROOT / 'src/vita').rglob('*.py'))
    paths += list((ROOT / 'src/robust_comm_attack').glob('*.py'))
    paths += list((ROOT / 'configs/vita_qmix').glob('*'))
    paths += list((ROOT / 'tools').glob('*.py'))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.is_file()}


def idle():
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = (p / 'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        if args and Path(args[0].decode(errors='replace')).name == 'SC2_x64':
            raise RuntimeError('Another experiment is active; no parallel launch: ' + p.name)


def stop(signum, frame):
    global STOP
    STOP = True
    if CHILD is not None and CHILD.poll() is None:
        CHILD.send_signal(signal.SIGTERM)
        # The native entry saves only at a complete collection/update boundary.


def run(command, name, source_hashes, cpu=False):
    global CHILD
    if STOP:
        raise InterruptedError('User requested stopping this queue')
    if hashes() != source_hashes:
        raise RuntimeError('Source changed since preflight began')
    idle()
    env = os.environ.copy()
    env.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    if cpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    write(QUEUE / (name + '_command.json'), command)
    with (QUEUE / (name + '.log')).open('x') as stream:
        CHILD = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        state(status='RUNNING', stage=name, child_pid=CHILD.pid)
        code = CHILD.wait()
    CHILD = None
    if STOP:
        raise InterruptedError('User requested stopping this queue')
    if code:
        raise RuntimeError(name + ' exited with ' + str(code))
    if hashes() != source_hashes:
        raise RuntimeError('Source changed during ' + name)
    state(child_pid=None)


def entry(config, output, name, source_hashes):
    if output.exists():
        raise FileExistsError('No overwrite: ' + str(output))
    run([sys.executable, '-B', '-W', 'ignore::UserWarning', '-u',
         str(ROOT / 'tools/recovery_sender_entry.py'), '--method', 'vita_qmix',
         '--map', '1o_10b_vs_1r', '--output', str(output), '--overrides', json.dumps(config)],
        name, source_hashes)


def validate(output, config, require_active=False):
    import torch
    assert (output / 'COMPLETE').is_file() and not (output / 'FAILED').exists()
    effective = json.loads((output / 'effective_config.json').read_text())
    expected = {k: v for k, v in effective.items() if k not in RUNTIME}
    assert expected == {**config, 'device': effective['device']} or expected == config
    info = effective['environment_info']
    assert (info['n_agents'], info['n_actions'], info['episode_limit']) == (11, 7, 50)
    rows = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines() if line]
    collect = [r for r in rows if r['type'] == 'collection']
    evaluations = [r for r in rows if r['type'] == 'evaluation']
    assert config['t_max'] <= collect[-1]['t_env'] <= config['t_max'] + 400
    assert collect[-1]['update'] > 0
    for row in rows:
        assert all(math.isfinite(v) for v in row.values() if isinstance(v, (int, float)))
    assert any(r['clean_episodes'] > 0 for r in collect)
    assert any(r['epsilon_min'] < r['epsilon_max'] for r in collect)
    for key in ('node_edges', 'drop_edges', 'corrupt_edges'):
        assert sum(r[key] for r in collect) > 0
        assert all(r[key] > 0 for r in evaluations)
    for row in evaluations:
        assert row['episodes'] == row['unique_trajectories'] == 32
        assert row['scenario'] == 'seen_random_joint' and row['epsilon'] == .8 and row['scale'] == 1.
        assert row['isolated_evaluation_environment']
    if require_active:
        assert any(r.get('gate') == 1. and r.get('trust', 0) > 0 for r in collect)
    ck = Path((output / 'FINAL_CHECKPOINT').read_text().strip())
    assert int(ck.name) == collect[-1]['t_env']
    for name in ('agent.th', 'target_agent.th', 'mixer.th', 'target_mixer.th', 'opt.th', 'training_state.json'):
        assert (ck / name).is_file()
    values = torch.load(ck / 'agent.th', map_location='cpu', weights_only=True)
    assert all(torch.isfinite(v).all() for v in values.values())
    added = values['communication.message_recovery.recovery_net.0.weight'][:, -11:]
    if require_active:
        assert bool((added != 0).any()), 'The added sender conditioning columns did not learn'
    state_file = json.loads((ck / 'training_state.json').read_text())
    architecture = state_file['communication_architecture']
    assert architecture['recovery_sender_conditioning'] == 'receiver_known_sender_onehot_v1'
    assert architecture['auxiliary_gradient_route'] == config['auxiliary_gradient_route']
    return dict(status='PASS', final_step=int(ck.name), final_checkpoint=str(ck),
                final_win_rate=evaluations[-1]['win_rate'], fps=collect[-1]['fps'],
                peak_cuda_mb=max(r['peak_cuda_mb'] for r in collect),
                sender_conditioning_weight_norm=float(added.norm()))


def reload(config, checkpoint, output, name, source_hashes):
    entry(dict(config, evaluate=True, checkpoint_path=str(checkpoint)), output, name, source_hashes)
    assert (output / 'COMPLETE').is_file()
    row = json.loads((output / 'evaluation.json').read_text())
    assert row['episodes'] == row['unique_trajectories'] == 32 and row['isolated_evaluation_environment']
    assert row['scenario'] == 'seen_random_joint' and row['epsilon'] == .8 and row['scale'] == 1.
    assert all(row[k] > 0 for k in ('node_edges', 'drop_edges', 'corrupt_edges'))
    return row


def curve(path, budget=2000000):
    import numpy as np
    rows = [json.loads(line) for line in (path / 'metrics.jsonl').read_text().splitlines() if line]
    ev = [r for r in rows if r.get('type') == 'evaluation']
    x = np.asarray([0] + [r['t_env'] for r in ev], dtype=float)
    y = np.asarray([0] + [r['win_rate'] for r in ev], dtype=float)
    assert x[-1] >= budget
    keep = x < budget
    a, b = np.r_[x[keep], budget], np.r_[y[keep], np.interp(budget, x, y)]
    tail = [r['win_rate'] for r in ev if .8 * budget <= r['t_env'] <= budget]
    return dict(auc=float(np.trapz(b, a) / budget), tail20=float(np.mean(tail)),
                final_actual_win=ev[-1]['win_rate'], tail20_points=len(tail))


def main():
    config = recipe()
    idle()
    for p in (QUEUE, OUTPUT, PREFLIGHT):
        if p.exists():
            raise FileExistsError('No overwrite or automatic retry: ' + str(p))
    QUEUE.mkdir(parents=True)
    lock = (QUEUE / 'run.lock').open('x')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_hashes = hashes()
    write(QUEUE / 'source_hashes.json', source_hashes)
    write(QUEUE / 'intended_config.json', config)
    write(QUEUE / 'plan.json', dict(output=str(OUTPUT), comparator=str(BASELINE),
        fresh_training=True, seed=1, budget=2000000, only_method_change='Recovery sender-onehot conditioning',
        preserve_auxiliary_gradient_isolation=True, preserve_attack_protocol=True,
        preserve_trust_and_key=True, preserve_warmup=True, no_parallel_training=True,
        no_automatic_retry=True, no_checkpoint_selection=True,
        cuda_memory_fraction=.90,
        prior_attempt='Original 85-percent CUDA-cap full-defense smoke OOM; formal training never started',
        evaluation='32 independent episodes every 10K; full 0-2M AUC and strict final-20-percent mean',
        branch=subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip(),
        commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        created_beijing=stamp()))
    (QUEUE / 'dirty.patch').write_bytes(subprocess.check_output(['git', '-C', str(ROOT), 'diff', '--binary', 'HEAD']))
    with tarfile.open(QUEUE / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for name in source_hashes:
            archive.add(ROOT / name, arcname=name)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        run([sys.executable, '-B', '-W', 'ignore::UserWarning', '-u',
             str(ROOT / 'tools/run_recovery_sender_cpu_tests.py')], 'cpu_tests', source_hashes, cpu=True)
        PREFLIGHT.mkdir(parents=True)
        smoke_config = dict(config, t_max=20000, save_model_interval=10000)
        entry(smoke_config, PREFLIGHT / 'smoke', 'smoke20k', source_hashes)
        smoke = validate(PREFLIGHT / 'smoke', smoke_config)
        reload(config, smoke['final_checkpoint'], PREFLIGHT / 'reload', 'smoke_reload32', source_hashes)
        reference = copy.deepcopy(config['reference'])
        for key in ('vita_trust_loss_delay_updates', 'vita_trust_loss_warmup_updates',
                    'vita_trust_gate_delay_updates', 'vita_trust_gate_warmup_updates'):
            reference[key] = 0
        stress_config = dict(smoke_config, reference=reference)
        entry(stress_config, PREFLIGHT / 'full_defense', 'full_defense20k', source_hashes)
        stress = validate(PREFLIGHT / 'full_defense', stress_config, require_active=True)
        reload(stress_config, stress['final_checkpoint'], PREFLIGHT / 'full_reload', 'full_reload32', source_hashes)
        write(PREFLIGHT / 'validation.json', dict(status='PASS', checkpoint_reload='PASS', smoke=smoke, stress=stress))
        (PREFLIGHT / 'PREFLIGHT_PASSED').write_text(stamp() + '\n')
        entry(config, OUTPUT, 'formal2m', source_hashes)
        final = validate(OUTPUT, config, require_active=True)
        row = reload(config, final['final_checkpoint'], PREFLIGHT / 'final_reload', 'final_reload32', source_hashes)
        final.update(checkpoint_reload='PASS', independent_reload_win_rate=row['win_rate'])
        write(OUTPUT / 'validation.json', final)
        write(QUEUE / 'summary.json', dict(status='COMPLETE', validation=final, current=curve(OUTPUT),
            comparator=curve(BASELINE), single_training_seed=True, completed_beijing=stamp(),
            no_automatic_method_retuning=True))
        (QUEUE / 'COMPLETE').write_text(stamp() + '\n')
        state(status='COMPLETE', stage='complete', child_pid=None)
    except BaseException as error:
        traceback.print_exc()
        state(status='STOPPED' if STOP else 'FAILED', error=repr(error), child_pid=None)
        (QUEUE / ('STOPPED' if STOP else 'FAILED')).write_text(repr(error) + '\n')
        raise


if __name__ == '__main__':
    main()
