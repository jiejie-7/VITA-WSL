"""Two serial, whole-module, from-scratch 1M ablations of the trained Key candidate."""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import time
import traceback

import run_trainable_key_risk_wsl as common

ROOT = common.ROOT
FULL = common.TRIAL / 'seed1'
OUTPUT = Path('/home/jiejie/VITA/paper-runs/ablations/1o_2r_vs_4r/VITA_QMIX_ATT/whole_module_key_1m_20261015')
BEFORE = Path(str(OUTPUT) + '.before_source.tar.gz')
ORDER = ('wo_recovery', 'wo_trust')
CPU_TESTS = common.CPU_TESTS + ('tools/test_frozen_trained_key.py', 'tools/test_vita_core_ablations.py')
write, stamp, fingerprints = common.write, common.stamp, common.hashes


def paired_configs():
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'vita/source-conditioned-recovery':
        raise AssertionError('Wrong authoritative WSL branch')
    if not BEFORE.is_file() or not (FULL / 'COMPLETE').is_file():
        raise AssertionError('Missing preserved source or completed Full')
    validation = json.loads((FULL / 'validation.json').read_text())
    if validation['status'] != 'PASS' or validation['checkpoint_reload'] != 'PASS' or validation['final_step'] < 1000000:
        raise AssertionError('Unvalidated Full checkpoint')
    full = json.loads((FULL / 'effective_config.json').read_text())
    for key, expected in dict(seed=1, t_max=1000000, key_risk_policy='node_odds_cap', recovery_interface='separated_v1',
                              source_recovery=False, decision_quality=False, residual_trust=False,
                              comm_backbone='native_qmix_att', comm_input='augmented', comm_fusion='native_concat',
                              comm_schedule='immediate', comm_sight_range=999., max_neighbors=2,
                              batch_size_run=8, batch_size=128, buffer_size=5000, lr=.001, td_lambda=.3,
                              grad_norm_clip=20., epsilon_anneal_time=100000, test_nepisode=32, test_interval=10000,
                              attack_scenario='mixed', eval_scenario='seen_random_joint', eval_epsilon=.8, eval_scale=1.,
                              activation_checkpoint=False, activation_checkpoint_stride=1, checkpoint_path='').items():
        if full[key] != expected: raise AssertionError('Changed Full setting: ' + key)
    for key, expected in dict(vita_attack_adaptive_fraction=0., vita_attack_clean_episode_prob=.2,
                              vita_node_attack_budget=.3, vita_edge_attack_drop_budget=.15,
                              vita_edge_attack_perturb_budget=.15, vita_edge_attack_stale_budget=0.,
                              vita_attack_epsilon_min=.4, vita_attack_epsilon_max=.8,
                              vita_attack_scale_min=.5, vita_attack_scale_max=1.5,
                              vita_trust_loss_delay_updates=8, vita_trust_loss_warmup_updates=8,
                              vita_trust_gate_delay_updates=40, vita_trust_gate_warmup_updates=80,
                              vita_joint_attack_protocol='shared_relative_random_v1',
                              vita_shared_attack_operator='norm_bounded_random').items():
        if full['reference'][key] != expected: raise AssertionError('Changed attack/warmup: ' + key)
    if full.get('module_ablation', 'none') != 'none': raise AssertionError('Wrong Full reference')
    base = {key: copy.deepcopy(value) for key, value in full.items() if key not in common.RUNTIME}
    values = {}
    for arm in ORDER:
        config = dict(copy.deepcopy(base), module_ablation=arm, evaluate=False, checkpoint_path='')
        if arm == 'wo_trust': config['key_risk_policy'] = 'none'
        diff = {key for key in set(base) | set(config) if base.get(key) != config.get(key)}
        expected = {'module_ablation', 'key_risk_policy'} if arm == 'wo_trust' else {'module_ablation'}
        if diff != expected: raise AssertionError('Uncontrolled ablation changes: ' + str(diff))
        values[arm] = config
    return values


def curve_statistics(run):
    rows = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    evaluation = [row for row in rows if row['type'] == 'evaluation']
    points = [(0, 0.)] + [(row['t_env'], row['win_rate']) for row in evaluation]
    area, limit = 0., 1000000
    for (x, y), (xx, yy) in zip(points, points[1:]):
        if x >= limit: break
        end = min(xx, limit); end_y = y + (yy - y) * (end - x) / (xx - x)
        area += (end - x) * (y + end_y) * .5
    return dict(auc=area / limit,
                tail10=statistics.mean(row['win_rate'] for row in evaluation if row['t_env'] >= 900000),
                tail20=statistics.mean(row['win_rate'] for row in evaluation if row['t_env'] >= 800000),
                final_eval_win_rate=evaluation[-1]['win_rate'])


def validate(run, steps, expected):
    result = common.checks.validate(run, steps, expected)
    config = json.loads((run / 'effective_config.json').read_text())
    arch = config['communication_architecture']; arm = expected['module_ablation']
    active = dict(trust=arm != 'wo_trust', recovery=arm != 'wo_recovery', key_cap=arm != 'wo_trust')
    if arch['version'] != 6 or arch['module_ablation'] != arm or arch['active_modules'] != active:
        raise AssertionError('Wrong executed module architecture')
    rows = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    final = [row for row in rows if row['type'] == 'collection'][-1]
    import torch
    weights = torch.load(Path(result['checkpoint']) / 'agent.th', map_location='cpu', weights_only=True)
    removed = ('communication.message_recovery.',) if arm == 'wo_recovery' else (
        'communication.risk_adapter.', 'communication.trust_predictor.',
        'communication.temporal_sender_reputation.', 'communication.receiver_threshold_router.')
    if any(name.startswith(removed) for name in weights): raise AssertionError('Removed module has checkpoint parameters')
    retained = 'communication.trust_predictor.' if arm == 'wo_recovery' else 'communication.message_recovery.'
    if not any(name.startswith(retained) for name in weights): raise AssertionError('Retained module is missing')
    result.update(module_ablation=arm, final_gate_strength=final['gate'], final_supervision_weight=final['trust'],
                  retained_module=retained, removed_module_parameters_absent=True)
    return result


def main(options):
    values = paired_configs()
    if options.mode == 'inspect':
        print(json.dumps(dict(full=str(FULL), output=str(OUTPUT), order=ORDER, configurations=values), indent=2)); return
    if OUTPUT.exists(): raise FileExistsError('Refusing to repeat, resume or overwrite this queue')
    if subprocess.run(['pgrep', '-x', 'SC2_x64'], stdout=subprocess.DEVNULL).returncode == 0:
        raise AssertionError('Another SC2 run is active')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    lock = (OUTPUT / 'run.lock').open('a'); fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    audit = OUTPUT / 'provenance'; audit.mkdir()
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                      VITA_ABLATION_BEFORE_SOURCE='/home/jiejie/VITA/paper-runs/ablations/1o_2r_vs_4r/VITA_QMIX_ATT/remaining_three_random_gate40_80_1m_20261012/before_source')
    source = fingerprints()
    checkpoint = Path((FULL / 'FINAL_CHECKPOINT').read_text().strip())
    weights = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()}
    write(audit / 'source_hashes.json', source); write(audit / 'full_checkpoint_hashes.json', weights)
    write(audit / 'configurations.json', values)
    write(audit / 'plan.json', dict(order=list(ORDER), full=str(FULL), reference_checkpoint=str(checkpoint),
                                   from_scratch=True, steps_per_arm=1000000, training_seed=1,
                                   existing_w_o_key_reference=str(common.INTERFACE),
                                   supervision_preserved_for_retained_modules=True, full_source_before=str(BEFORE),
                                   meanings=dict(wo_trust='Remove all risk inference, temporal reputation, risk router, Key cap and their losses. Keep recovery quality/decoder; neutral risks remove observed corruption triggers.',
                                                 wo_recovery='Remove decoder and quality/confidence heads, reconstruction losses and missing-edge reopening. Keep Trust, raw-risk gating and Key cap.'),
                                   stopping='Always run both arms serially after validation, regardless of win rate. Stop on any failure; no retries or extra runs.',
                                   single_training_seed=True, frozen_tests_complete=False))
    for name, args in (('head.txt', ['rev-parse', 'HEAD']), ('status.txt', ['status', '--short', '--branch']),
                       ('dirty.patch', ['diff', '--binary', 'HEAD'])):
        (audit / name).write_bytes(subprocess.check_output(['git', '-C', str(ROOT), *args]))
    with tarfile.open(audit / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for name in source: archive.add(ROOT / name, arcname=name)
        archive.add(ROOT / 'external/pymarl2', arcname='external/pymarl2',
                    filter=lambda member: None if '__pycache__' in member.name else member)
    completed = []

    def state(status, **extra):
        write(OUTPUT / 'state.json', dict(status=status, utc=stamp(), completed_arms=completed, **extra))

    def unchanged():
        if fingerprints() != source: raise AssertionError('Source changed during controlled ablations')
        if any(hashlib.sha256(Path(name).read_bytes()).hexdigest() != value for name, value in weights.items()):
            raise AssertionError('Preserved Full weights changed')

    def run(phase, command, destination, arm):
        unchanged(); state('RUNNING', phase=phase, current_arm=arm, current_output=str(destination))
        write(audit / (phase + '.command.json'), command)
        print(stamp(), 'START', phase, flush=True)
        with (audit / (phase + '.stdout')).open('x') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        unchanged(); print(stamp(), 'PASS', phase, flush=True)

    def entry(phase, destination, config, arm):
        run(phase, [sys.executable, '-u', '-W', 'ignore::UserWarning', str(ROOT / 'tools/run_vita_qmix.py'),
                    '--method', 'vita_qmix', '--map', '1o_2r_vs_4r', '--output', str(destination),
                    '--overrides', json.dumps(config)], destination, arm)

    def reload(phase, destination, checkpoint, config, arm):
        entry(phase, destination, dict(config, evaluate=True, seed=1101, checkpoint_path=checkpoint), arm)
        report = json.loads((destination / 'evaluation.json').read_text())
        if not (destination / 'COMPLETE').is_file() or report['episodes'] != 32 or report['scenario'] != 'seen_random_joint':
            raise AssertionError('Checkpoint reload failed')
        if not report['isolated_evaluation_environment'] or any(report[key] <= 0 for key in ('node_edges', 'drop_edges', 'corrupt_edges')):
            raise AssertionError('Reload evaluation protocol failure')
        write(destination / 'validation.json', dict(checkpoint_reload='PASS', **report))
        return report

    try:
        for name in CPU_TESTS:
            run('cpu_' + Path(name).stem, ['env', 'CUDA_VISIBLE_DEVICES=', sys.executable, '-W', 'ignore::UserWarning', str(ROOT / name)], audit, 'shared')
        (audit / 'CPU_TESTS_PASSED').write_text(stamp() + '\n')
        for arm in ORDER:
            config = values[arm]; arm_root = OUTPUT / arm
            preflight = arm_root / 'preflight'; preflight.mkdir(parents=True, exist_ok=False)
            smoke = dict(copy.deepcopy(config), t_max=20000, save_model_interval=10000)
            scheduled = preflight / 'scheduled_20k'
            entry(arm + '_scheduled_20k', scheduled, smoke, arm)
            result = validate(scheduled, 20000, smoke)
            if result['final_gate_strength'] != 0 or result['final_supervision_weight'] != 0:
                raise AssertionError('Original scheduled warmup changed')
            write(preflight / 'scheduled_validation.json', result)
            strong = copy.deepcopy(smoke)
            for key in ('vita_trust_loss_delay_updates', 'vita_trust_loss_warmup_updates',
                        'vita_trust_gate_delay_updates', 'vita_trust_gate_warmup_updates'):
                strong['reference'][key] = 0
            diagnostic = preflight / 'full_strength_20k'
            entry(arm + '_full_strength_20k', diagnostic, strong, arm)
            result = validate(diagnostic, 20000, strong)
            if result['final_gate_strength'] != 1 or result['final_supervision_weight'] <= 0:
                raise AssertionError('Full-strength retained module did not activate')
            write(preflight / 'full_strength_validation.json', result)
            reload(arm + '_smoke_reload_32', preflight / 'smoke_reload_32', result['checkpoint'], strong, arm)
            (preflight / 'PREFLIGHT_PASSED').write_text(stamp() + '\n')
            print(stamp(), arm, 'PREFLIGHT_PASSED; START 1M FROM SCRATCH', flush=True)
            started = time.monotonic(); destination = arm_root / 'seed1'
            entry(arm + '_formal_1m', destination, config, arm)
            elapsed = time.monotonic() - started
            result = validate(destination, 1000000, config)
            reloaded = reload(arm + '_final_reload_32', preflight / 'final_reload_32', result['checkpoint'], config, arm)
            result.update(checkpoint_reload='PASS', reload_eval_win_rate=reloaded['win_rate'],
                          formal_process_seconds=elapsed, effective_wall_fps=result['final_step'] / elapsed,
                          **curve_statistics(destination))
            write(destination / 'validation.json', result); write(arm_root / 'summary.json', result)
            (arm_root / 'COMPLETE').write_text(stamp() + '\n'); completed.append(result)
            print(stamp(), arm, 'COMPLETE', json.dumps(result), flush=True)
        unchanged()
        write(OUTPUT / 'summary.json', dict(status='COMPLETE', full_reference=dict(path=str(FULL), **curve_statistics(FULL)),
                                           arms=completed, single_training_seed=True, frozen_tests_complete=False,
                                           next_action='Review ablations before any further experiment.'))
        state('COMPLETE', phase='complete'); (OUTPUT / 'COMPLETE').write_text(stamp() + '\n')
        print(stamp(), 'COMPLETE; NO FURTHER RUNS', flush=True)
    except BaseException as error:
        traceback.print_exc(); state('FAILED', error=repr(error)); (OUTPUT / 'FAILED').write_text(repr(error) + '\n')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('inspect', 'train'), default='inspect')
    main(parser.parse_args())
