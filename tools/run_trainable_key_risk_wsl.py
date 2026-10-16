"""Reviewed Key-only revision: two preflights, then one from-scratch 1M run."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
INTERFACE = Path('/home/jiejie/VITA/paper-runs/development/1o_2r_vs_4r/VITA_QMIX_ATT/recovery_interface_v2_20261014/interface_only/seed1')
FROZEN = Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/strong_pgd20_r3_newseeds_20261014')
TRIAL = Path('/home/jiejie/VITA/paper-runs/development/1o_2r_vs_4r/VITA_QMIX_ATT/key_node_odds_cap_1m_20261015')
RUNTIME = {'environment_info', 'environment_worker_seeds', 'communication_architecture',
           'n_agents', 'n_actions', 'state_shape', 'obs_shape', 'device'}
CPU_TESTS = (
    'tests/test_vita_qmix_backbone.py', 'tests/test_vita_qmix_6h.py',
    'tools/test_vita_qmix_native_attention.py', 'tools/test_vita_qmix_module_ablations.py',
    'tools/test_vita_qmix_mechanism_collector.py', 'tools/test_frozen_pgd_diagnostics.py',
    'tools/test_frozen_causal_interventions.py', 'tools/test_source_conditioned_recovery.py',
    'tools/test_recovery_interface_revision.py', 'tools/test_frozen_interface_pgd.py',
    'tools/test_frozen_key_risk.py', 'tools/test_frozen_strong_pgd.py',
    'tools/test_trainable_key_risk.py',
)
spec = importlib.util.spec_from_file_location('key_trial_checks', ROOT / 'tools/run_vita_1o2r_recovery_ablation_wsl.py')
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


def stamp(): return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def hashes():
    paths = set()
    for directory in ('src/vita_qmix', 'src/vita', 'src/robust_comm_attack', 'configs/vita_qmix', 'tools', 'tests'):
        paths.update(path for path in (ROOT / directory).rglob('*')
                     if path.is_file() and path.suffix in ('.py', '.json', '.yaml')
                     and '__pycache__' not in path.parts and not path.name.startswith('._'))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def paired_configuration():
    branch = subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip()
    if branch != 'vita/source-conditioned-recovery': raise AssertionError('Wrong isolated WSL branch')
    if not (INTERFACE / 'COMPLETE').is_file(): raise AssertionError('Interface training is incomplete')
    validation = json.loads((INTERFACE / 'validation.json').read_text())
    if validation['status'] != 'PASS' or validation['checkpoint_reload'] != 'PASS':
        raise AssertionError('Interface reference is not validated')
    baseline = json.loads((INTERFACE / 'effective_config.json').read_text())
    required = dict(t_max=1000000, seed=1, test_interval=10000, test_nepisode=32,
                    recovery_interface='separated_v1', source_recovery=False,
                    source_reference_revision=1, decision_quality=False, residual_trust=False,
                    comm_backbone='native_qmix_att', comm_fusion='native_concat', comm_input='augmented',
                    comm_sight_range=999., max_neighbors=2, comm_schedule='immediate',
                    attack_scenario='mixed', eval_scenario='seen_random_joint', eval_epsilon=.8,
                    eval_scale=1., batch_size_run=8, batch_size=128, buffer_size=5000,
                    lr=.001, td_lambda=.3, grad_norm_clip=20., epsilon_anneal_time=100000,
                    activation_checkpoint=False, activation_checkpoint_stride=1)
    reference = dict(vita_attack_adaptive_fraction=0., vita_attack_clean_episode_prob=.2,
                     vita_attack_epsilon_min=.4, vita_attack_epsilon_max=.8,
                     vita_attack_scale_min=.5, vita_attack_scale_max=1.5,
                     vita_node_attack_budget=.30, vita_edge_attack_drop_budget=.15,
                     vita_edge_attack_perturb_budget=.15, vita_edge_attack_stale_budget=0.,
                     vita_joint_attack_protocol='shared_relative_random_v1',
                     vita_shared_attack_operator='norm_bounded_random',
                     vita_trust_loss_delay_updates=8, vita_trust_loss_warmup_updates=8,
                     vita_trust_gate_delay_updates=40, vita_trust_gate_warmup_updates=80)
    for key, value in required.items():
        if baseline[key] != value: raise AssertionError(f'Changed interface reference: {key}')
    for key, value in reference.items():
        if baseline['reference'][key] != value: raise AssertionError(f'Changed reference attack/warmup: {key}')
    if baseline.get('key_risk_policy', 'none') != 'none': raise AssertionError('Wrong control policy')
    if not (FROZEN / 'COMPLETE').is_file(): raise AssertionError('Strong frozen evaluation is incomplete')
    frozen = json.loads((FROZEN / 'summary.json').read_text())
    if (frozen['status'] != 'COMPLETE' or len(frozen['jobs']) != 9 or frozen['steps'] != 20 or
            frozen['restarts'] != 3 or frozen['epsilon'] != .8 or not frozen['no_training']):
        raise AssertionError('Wrong reviewed frozen results')
    for job in frozen['jobs']:
        if json.loads((Path(job['output']) / 'validation.json').read_text())['status'] != 'PASS':
            raise AssertionError('Frozen result validation failed')
    values = {key: copy.deepcopy(value) for key, value in baseline.items() if key not in RUNTIME}
    values.update(key_risk_policy='node_odds_cap', evaluate=False, checkpoint_path='')
    changed = {key for key in set(values) | set(baseline)
               if key not in RUNTIME and values.get(key) != baseline.get(key)}
    if changed != {'key_risk_policy'}: raise AssertionError(f'Not a Key-only configuration change: {changed}')
    return values


def validate(destination, budget, expected):
    result = checks.validate(destination, budget, expected)
    config = json.loads((destination / 'effective_config.json').read_text())
    architecture = config['communication_architecture']
    if (architecture['version'] != 5 or architecture['key_risk_policy'] != 'node_odds_cap' or
            architecture['key_risk_schedule'] != 'shared_gate_strength_v1' or
            architecture['key_risk_warmup'] != 'linear_logit_interpolation_v1'):
        raise AssertionError('The scheduled Key cap did not execute')
    rows = [json.loads(line) for line in (destination / 'metrics.jsonl').read_text().splitlines()]
    final = [row for row in rows if row['type'] == 'collection'][-1]
    result.update(final_gate_strength=final['gate'], final_supervision_weight=final['trust'])
    return result


def main(options):
    values = paired_configuration()
    if options.mode == 'inspect':
        print(json.dumps(dict(trial=str(TRIAL), control=str(INTERFACE), frozen=str(FROZEN),
                              changed_parameters=['key_risk_policy'], configuration=values), indent=2), flush=True)
        return
    if subprocess.run(['pgrep', '-x', 'SC2_x64'], stdout=subprocess.DEVNULL).returncode == 0:
        raise AssertionError('Another SC2 experiment is running')
    TRIAL.mkdir(parents=True, exist_ok=True)
    lock = (TRIAL / 'run.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output, audit = TRIAL / 'seed1', TRIAL / 'preflight'
    if any(path.exists() for path in (TRIAL / 'state.json', output, audit)):
        raise FileExistsError('Refusing to repeat or overwrite this trial')
    audit.mkdir(exist_ok=False)
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                      VITA_ABLATION_BEFORE_SOURCE='/home/jiejie/VITA/paper-runs/ablations/1o_2r_vs_4r/VITA_QMIX_ATT/remaining_three_random_gate40_80_1m_20261012/before_source')
    expected_hashes = hashes()
    write(audit / 'source_hashes.json', expected_hashes)
    write(audit / 'overrides.json', values)
    write(audit / 'plan.json', dict(stage='trainable_key_node_odds_cap', control=str(INTERFACE),
                                  frozen_review=str(FROZEN), changed_parameters=['key_risk_policy'],
                                  from_scratch=True, checkpoint_path='', output=str(output),
                                  steps=1000000, seed=1, single_training_seed=True,
                                  session=options.session, frozen_tests_complete=False,
                                  after_completion='Stop for review; no further training or protocol changes.'))
    for name, arguments in (('head.txt', ['rev-parse', 'HEAD']), ('status.txt', ['status', '--short', '--branch']),
                            ('dirty.patch', ['diff', '--binary', 'HEAD'])):
        (audit / name).write_bytes(subprocess.check_output(['git', '-C', str(ROOT), *arguments]))
    with tarfile.open(audit / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for name in expected_hashes: archive.add(ROOT / name, arcname=name)
        archive.add(ROOT / 'external/pymarl2', arcname='external/pymarl2',
                    filter=lambda item: None if '__pycache__' in item.name else item)

    def state(phase, status, **extra):
        write(TRIAL / 'state.json', dict(phase=phase, status=status, utc=stamp(), output=str(output), **extra))

    def unchanged():
        if expected_hashes != hashes(): raise AssertionError('Source changed during the controlled trial')

    def run(phase, command):
        unchanged(); state(phase, 'RUNNING'); write(audit / f'{phase}.command.json', command)
        print(stamp(), 'START', phase, flush=True)
        with (audit / f'{phase}.stdout').open('x') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        unchanged(); print(stamp(), 'PASS', phase, flush=True)

    def entry(phase, destination, config):
        run(phase, [sys.executable, '-u', '-W', 'ignore::UserWarning', str(ROOT / 'tools/run_vita_qmix.py'),
                    '--method', 'vita_qmix', '--map', '1o_2r_vs_4r', '--output', str(destination),
                    '--overrides', json.dumps(config)])

    def reload(phase, checkpoint, config):
        destination = audit / phase
        entry(phase, destination, dict(config, evaluate=True, seed=1101, checkpoint_path=checkpoint))
        report = json.loads((destination / 'evaluation.json').read_text())
        if not (destination / 'COMPLETE').is_file() or report['episodes'] != 32:
            raise AssertionError('Checkpoint reload incomplete')
        if not report['isolated_evaluation_environment'] or report['scenario'] != 'seen_random_joint':
            raise AssertionError('Wrong reload evaluation protocol')
        if any(report[key] <= 0 for key in ('node_edges', 'drop_edges', 'corrupt_edges')):
            raise AssertionError('Checkpoint reload attacks missing')
        write(audit / f'{phase}.validation.json', dict(checkpoint_reload='PASS', **report))
        return report

    try:
        cpu = ['env', 'CUDA_VISIBLE_DEVICES=', sys.executable, '-W', 'ignore::UserWarning']
        for script in CPU_TESTS: run(Path(script).stem, cpu + [script])
        smoke = dict(values, t_max=20000, save_model_interval=10000)
        scheduled = audit / 'scheduled_20k'
        entry('scheduled_20k', scheduled, smoke)
        scheduled_result = validate(scheduled, 20000, smoke)
        if scheduled_result['final_gate_strength'] != 0 or scheduled_result['final_supervision_weight'] != 0:
            raise AssertionError('Scheduled smoke must retain the original delayed defense')
        write(audit / 'scheduled_validation.json', scheduled_result)
        strong = copy.deepcopy(smoke)
        for key in ('vita_trust_loss_delay_updates', 'vita_trust_loss_warmup_updates',
                    'vita_trust_gate_delay_updates', 'vita_trust_gate_warmup_updates'):
            strong['reference'][key] = 0
        diagnostic = audit / 'full_strength_20k'
        entry('full_strength_20k', diagnostic, strong)
        strong_result = validate(diagnostic, 20000, strong)
        if strong_result['final_gate_strength'] != 1 or strong_result['final_supervision_weight'] <= 0:
            raise AssertionError('Full-defense smoke did not activate defense and supervision')
        write(audit / 'full_strength_validation.json', strong_result)
        reload('smoke_reload_32', strong_result['checkpoint'], strong)
        unchanged(); (audit / 'PREFLIGHT_PASSED').write_text(stamp() + '\n')
        if options.mode == 'preflight':
            state('preflight', 'PASS'); return
        print(stamp(), 'PREFLIGHT_PASSED; START KEY-ONLY 1M FROM SCRATCH', flush=True)
        started = time.monotonic()
        entry('formal_1m', output, values)
        duration = time.monotonic() - started
        result = validate(output, 1000000, values)
        reload_result = reload('final_reload_32', result['checkpoint'], values)
        result.update(checkpoint_reload='PASS', reload_eval_win_rate=reload_result['win_rate'],
                      formal_process_seconds=duration, effective_wall_fps=result['final_step'] / duration)
        write(output / 'validation.json', result)
        write(TRIAL / 'summary.json', dict(stage='trainable_key_node_odds_cap', **result,
                                         single_training_seed=True, frozen_tests_complete=False))
        state('formal_1m', 'COMPLETE', validation='PASS')
        (TRIAL / 'COMPLETE').write_text(stamp() + '\n')
        print(stamp(), 'COMPLETE; STOP FOR REVIEW', json.dumps(result), flush=True)
    except BaseException as error:
        traceback.print_exc(); state('failure', 'FAILED', error=repr(error))
        (TRIAL / 'FAILED').write_text(repr(error) + '\n')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('inspect', 'preflight', 'train'), default='inspect')
    parser.add_argument('--session', default='vita-key-risk-1m-20261015')
    main(parser.parse_args())
