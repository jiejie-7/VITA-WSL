"""Fail-closed, one-stage development trial derived from the completed Full run."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
FULL = Path('/home/jiejie/VITA/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_random_only_mixed_gate40_80_1m_20261009/seed1')
PARENT = Path('/home/jiejie/VITA/paper-runs/development/1o_2r_vs_4r/VITA_QMIX_ATT/source_recovery_20261013')
FLAGS = {
    'information': dict(source_recovery=True, decision_quality=False, residual_trust=False),
    'decision': dict(source_recovery=True, decision_quality=True, residual_trust=False),
    'trust': dict(source_recovery=True, decision_quality=True, residual_trust=True),
}
RUNTIME = {'environment_info', 'environment_worker_seeds', 'communication_architecture',
           'n_agents', 'n_actions', 'state_shape', 'obs_shape', 'device'}
spec = importlib.util.spec_from_file_location('matched_trial_checks', ROOT / 'tools/run_vita_1o2r_recovery_ablation_wsl.py')
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def hashes():
    result = {}
    for directory in ('src/vita_qmix', 'src/vita', 'src/robust_comm_attack', 'configs/vita_qmix'):
        for path in sorted((ROOT / directory).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.json', '.yaml') and not path.name.startswith('._'):
                result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ('tools/run_vita_qmix.py', 'tools/run_source_recovery_stage_wsl.py',
                 'tools/test_source_conditioned_recovery.py', 'tools/frozen_pgd_diagnostics.py',
                 'tools/evaluate_frozen_pgd_diagnostics.py', 'tools/evaluate_vita_qmix_mechanisms.py'):
        result[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return result


def paired_configuration(stage):
    if not (FULL / 'COMPLETE').is_file():
        raise AssertionError('Completed Full reference missing')
    full = json.loads((FULL / 'effective_config.json').read_text())
    required = dict(t_max=1000000, seed=1, test_interval=10000, test_nepisode=32,
                    comm_backbone='native_qmix_att', comm_fusion='native_concat', comm_input='augmented',
                    comm_sight_range=999., max_neighbors=2, attack_scenario='mixed',
                    eval_scenario='seen_random_joint', eval_epsilon=.8, eval_scale=1.,
                    batch_size_run=8, batch_size=128, buffer_size=5000, lr=.001,
                    td_lambda=.3, grad_norm_clip=20.)
    reference = dict(vita_attack_adaptive_fraction=0., vita_attack_clean_episode_prob=.2,
                     vita_attack_epsilon_min=.4, vita_attack_epsilon_max=.8,
                     vita_attack_scale_min=.5, vita_attack_scale_max=1.5,
                     vita_node_attack_budget=.30, vita_edge_attack_drop_budget=.15,
                     vita_edge_attack_perturb_budget=.15, vita_edge_attack_stale_budget=0.,
                     vita_joint_attack_protocol='shared_relative_random_v1',
                     vita_shared_attack_operator='norm_bounded_random',
                     vita_trust_loss_delay_updates=8, vita_trust_loss_warmup_updates=8,
                     vita_trust_gate_delay_updates=40, vita_trust_gate_warmup_updates=80)
    for key, expected in required.items():
        if full[key] != expected:
            raise AssertionError(f'Full configuration differs: {key}')
    for key, expected in reference.items():
        if full['reference'][key] != expected:
            raise AssertionError(f'Full attack/warmup differs: {key}')
    values = {key: copy.deepcopy(value) for key, value in full.items() if key not in RUNTIME}
    values.update(FLAGS[stage], evaluate=False, checkpoint_path='',
                  history_rate=.1, history_max_age=50., decision_sample_stride=8,
                  decision_kv_weight=.05, decision_margin_weight=.05, decision_quality_weight=.05)
    return values


def archived_main(options):
    trial = PARENT / options.stage
    trial.mkdir(parents=True, exist_ok=True)
    lock = (trial / 'run.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (trial / 'state.json').exists() or (trial / 'seed1').exists():
        raise FileExistsError('Refusing to repeat/overwrite a development stage')
    output = trial / 'seed1'
    audit = trial / 'preflight'
    audit.mkdir(exist_ok=False)
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                      VITA_ABLATION_BEFORE_SOURCE='/home/jiejie/VITA/paper-runs/ablations/1o_2r_vs_4r/VITA_QMIX_ATT/remaining_three_random_gate40_80_1m_20261012/before_source')
    if subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip() != 'vita/source-conditioned-recovery':
        raise AssertionError('Wrong WSL worktree branch')
    if subprocess.run(['pgrep', '-x', 'SC2_x64'], stdout=subprocess.DEVNULL).returncode == 0:
        raise AssertionError('Another SC2 experiment is already running')
    expected_hashes = hashes()
    write(audit / 'source_hashes.json', expected_hashes)
    write(audit / 'plan.json', dict(stage=options.stage, flags=FLAGS[options.stage],
                                   full_reference=str(FULL), output=str(output), from_scratch=True,
                                   steps=1000000, seed=1, single_training_seed=True,
                                   after_completion='Stop for result review; do not start the next stage automatically.',
                                   session=options.session,
                                   frozen_tests='Not run by this training launcher; evaluate before accepting the revision.'))
    for name, arguments in (('head.txt', ['rev-parse', 'HEAD']), ('status.txt', ['status', '--short', '--branch']),
                            ('dirty.patch', ['diff', '--binary', 'HEAD'])):
        (audit / name).write_bytes(subprocess.check_output(['git', '-C', str(ROOT), *arguments]))
    with tarfile.open(audit / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for name in expected_hashes:
            archive.add(ROOT / name, arcname=name)
        archive.add(ROOT / 'external/pymarl2', arcname='external/pymarl2',
                    filter=lambda item: None if '__pycache__' in item.name else item)
    values = paired_configuration(options.stage)
    write(audit / 'overrides.json', values)

    def state(phase, status, **extra):
        write(trial / 'state.json', dict(phase=phase, status=status, utc=stamp(), output=str(output), **extra))

    def unchanged():
        if expected_hashes != hashes():
            raise AssertionError('Source changed during the staged experiment')

    def run(phase, command):
        unchanged()
        state(phase, 'RUNNING')
        write(audit / f'{phase}.command.json', command)
        print(stamp(), 'START', phase, flush=True)
        with (audit / f'{phase}.stdout').open('x') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        unchanged()
        print(stamp(), 'PASS', phase, flush=True)

    def entry(phase, destination, config):
        run(phase, [sys.executable, '-u', '-W', 'ignore::UserWarning',
                    str(ROOT / 'tools/run_vita_qmix.py'), '--method', 'vita_qmix',
                    '--map', '1o_2r_vs_4r', '--output', str(destination), '--overrides', json.dumps(config)])

    def reload(phase, checkpoint, config):
        destination = audit / phase
        entry(phase, destination, dict(config, evaluate=True, seed=1101, checkpoint_path=checkpoint))
        report = json.loads((destination / 'evaluation.json').read_text())
        if not (destination / 'COMPLETE').is_file() or report['episodes'] != 32:
            raise AssertionError('Checkpoint reload incomplete')
        if not report['isolated_evaluation_environment'] or report['scenario'] != 'seen_random_joint':
            raise AssertionError('Wrong reload evaluation protocol')
        if any(report[key] <= 0 for key in ('node_edges', 'drop_edges', 'corrupt_edges')):
            raise AssertionError('Reload evaluation attacks missing')
        write(audit / f'{phase}.validation.json', dict(checkpoint_reload='PASS', **report))
        return report

    try:
        cpu = ['env', 'CUDA_VISIBLE_DEVICES=', sys.executable, '-W', 'ignore::UserWarning']
        for name, script in (
            ('backbone_tests', 'tests/test_vita_qmix_backbone.py'),
            ('native_tests', 'tools/test_vita_qmix_native_attention.py'),
            ('module_tests', 'tools/test_vita_qmix_module_ablations.py'),
            ('mechanism_tests', 'tools/test_vita_qmix_mechanism_collector.py'),
            ('pgd_tests', 'tools/test_frozen_pgd_diagnostics.py'),
            ('causal_tests', 'tools/test_frozen_causal_interventions.py'),
            ('source_tests', 'tools/test_source_conditioned_recovery.py'),
        ):
            run(name, cpu + [script])
        smoke = dict(values, t_max=20000, save_model_interval=10000)
        scheduled = audit / 'scheduled_20k'
        entry('scheduled_20k', scheduled, smoke)
        scheduled_validation = checks.validate(scheduled, 20000, smoke)
        write(audit / 'scheduled_validation.json', scheduled_validation)
        strong = copy.deepcopy(smoke)
        for key in ('vita_trust_loss_delay_updates', 'vita_trust_loss_warmup_updates',
                    'vita_trust_gate_delay_updates', 'vita_trust_gate_warmup_updates'):
            strong['reference'][key] = 0
        diagnostic = audit / 'full_strength_20k'
        entry('full_strength_20k', diagnostic, strong)
        strong_validation = checks.validate(diagnostic, 20000, strong)
        rows = [json.loads(line) for line in (diagnostic / 'metrics.jsonl').read_text().splitlines()]
        if options.stage != 'information':
            samples = [row.get('decision_samples', 0) for row in rows if row['type'] == 'collection']
            if sum(samples) <= 0 or not all(math.isfinite(value) for value in samples):
                raise AssertionError('Decision supervision did not actually run')
        write(audit / 'full_strength_validation.json', strong_validation)
        reload('smoke_reload_32', strong_validation['checkpoint'], strong)
        (audit / 'PREFLIGHT_PASSED').write_text(stamp() + '\n')
        if options.mode == 'preflight':
            state('preflight', 'PASS')
            return
        unchanged()
        print(stamp(), 'PREFLIGHT_PASSED; START', options.stage, '1M FROM SCRATCH', flush=True)
        started = time.monotonic()
        entry('formal_1m', output, values)
        duration = time.monotonic() - started
        result = checks.validate(output, 1000000, values)
        reload_result = reload('final_reload_32', result['checkpoint'], values)
        result.update(checkpoint_reload='PASS', reload_eval_win_rate=reload_result['win_rate'],
                      formal_process_seconds=duration, effective_wall_fps=result['final_step'] / duration)
        write(output / 'validation.json', result)
        write(trial / 'summary.json', dict(stage=options.stage, flags=FLAGS[options.stage], **result,
                                           single_training_seed=True, frozen_tests_complete=False))
        state('formal_1m', 'COMPLETE', validation='PASS')
        (trial / 'COMPLETE').write_text(stamp() + '\n')
        print(stamp(), 'COMPLETE; NEXT STAGE REQUIRES RESULT REVIEW', json.dumps(result), flush=True)
    except BaseException as error:
        traceback.print_exc()
        state('failure', 'FAILED', error=repr(error))
        (trial / 'FAILED').write_text(repr(error) + '\n')
        raise


def main(options):
    raise RuntimeError('The V1 long-run launcher is frozen after the negative source-only result. '
                       'Review and approve revision-specific preflight and experiment configuration first.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=tuple(FLAGS), required=True)
    parser.add_argument('--mode', choices=('train', 'preflight'), default='train')
    parser.add_argument('--session', default='vita-source-information-1m-20261013')
    main(parser.parse_args())
