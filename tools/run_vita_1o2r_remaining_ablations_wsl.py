"""Fail-closed serial queue of three from-scratch, config-matched ablations."""
import copy
import difflib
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
spec = importlib.util.spec_from_file_location('recovery_ablation_helpers', ROOT / 'tools/run_vita_1o2r_recovery_ablation_wsl.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
PARENT = base.OUTPUT.parents[1]
QUEUE = PARENT / 'remaining_three_random_gate40_80_1m_20261012'
SESSION = 'vita-1o2r-remaining-ablations-20261012'
BEFORE = QUEUE / 'before_source'
ORDER = [
    ('wo_sender_reputation', {'vita_sender_reputation_mode': 'off', 'vita_enable_temporal_sender_reputation': False},
     'Remove node posterior conditioning/routing and dedicated node BCE/Brier; retain edge, recovery and gate supervision.'),
    ('wo_temporal_reputation', {'vita_sender_reputation_mode': 'instant', 'vita_enable_temporal_sender_reputation': False},
     'Use current evidence with a fixed base rate, not historical posterior; retain node/edge, recovery and gate supervision.'),
    ('wo_edge_trust', {'vita_disable_edge_trust': True},
     'Remove pre-edge/final-edge prediction from sender updates, recovery and routing, plus dedicated edge losses. Retain observed availability, recovery quality, node and gate supervision.'),
]
old_hashes = base.source_hashes


def hashes():
    result = old_hashes()
    for name in ('tools/test_vita_qmix_module_ablations.py',
                 'tools/test_vita_qmix_native_attention.py',
                 'tests/test_vita_qmix_backbone.py',
                 'tools/run_vita_1o2r_remaining_ablations_wsl.py'):
        result[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return result


base.source_hashes = hashes


def write(path, value):
    # Queue state remains valid JSON even when a reader catches an update.
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def queue_state(status, index=None, stage=None, **extra):
    write(QUEUE / 'state.json', dict(status=status, utc=base.stamp(), session=SESSION,
                                    current_index=index, stage=stage, order=[item[0] for item in ORDER],
                                    completed=completed, **extra))


def output_for(name):
    return PARENT / f'{name}_random_gate40_80_1m_20261012' / 'seed1'


def config_from_full():
    if not (base.FULL / 'COMPLETE').is_file():
        raise AssertionError('Full reference incomplete')
    full = json.loads((base.FULL / 'effective_config.json').read_text())
    fields = dict(vita_enable_message_recovery=True, vita_disable_edge_trust=False,
                  vita_sender_reputation_mode='temporal', vita_enable_temporal_sender_reputation=True,
                  vita_attack_adaptive_fraction=0, vita_attack_clean_episode_prob=.2,
                  vita_attack_epsilon_min=.4, vita_attack_epsilon_max=.8,
                  vita_attack_scale_min=.5, vita_attack_scale_max=1.5,
                  vita_node_attack_budget=.30, vita_edge_attack_drop_budget=.15,
                  vita_edge_attack_perturb_budget=.15, vita_edge_attack_stale_budget=0,
                  vita_trust_loss_delay_updates=8, vita_trust_loss_warmup_updates=8,
                  vita_trust_gate_delay_updates=40, vita_trust_gate_warmup_updates=80)
    for key, expected in fields.items():
        if full['reference'][key] != expected:
            raise AssertionError(f'Unexpected Full reference: {key}')
    top = dict(t_max=1000000, seed=1, test_interval=10000, test_nepisode=32,
               comm_backbone='native_qmix_att', comm_fusion='native_concat', comm_input='augmented',
               comm_sight_range=999., max_neighbors=2, attack_scenario='mixed', eval_scenario='seen_random_joint',
               eval_epsilon=.8, eval_scale=1., batch_size_run=8, batch_size=128,
               buffer_size=5000, lr=.001, td_lambda=.3, grad_norm_clip=20.)
    for key, expected in top.items():
        if full[key] != expected:
            raise AssertionError(f'Unexpected Full reference: {key}')
    return {k: copy.deepcopy(v) for k, v in full.items() if k not in base.RUNTIME}


def audit_sources():
    prior = json.loads((base.FULL / 'provenance.json').read_text())
    previous = dict(prior['source_hashes'], **prior['implementation_hashes'])
    current = hashes()
    allowed = {
        'src/vita_qmix/config.py': 'e3b78fc2089a96e872ac41d6ee1a778c67b7fad0abc6abf410f1ff5c0020b23b',
        'src/vita_qmix/main.py': 'a40b199ece12a8d0b7b689321df8d742a1240b819f31e79970f8ca55216e4b83',
        'src/vita_qmix/runner.py': 'e84d0d869e86a15609a8477004066a9a67e2c0b9b83d0c39cb364568dce0a075',
    }
    patched = {'src/vita_qmix/communication.py', 'src/vita_qmix/native_attention.py'}
    changes = {}
    for name, old in previous.items():
        if current.get(name) == old:
            continue
        if name in patched:
            if hashlib.sha256((BEFORE / Path(name).name).read_bytes()).hexdigest() != old:
                raise AssertionError(f'Pre-edit backup is not the Full source: {name}')
        elif allowed.get(name) != current.get(name):
            raise AssertionError(f'Unaudited Full source change: {name}')
        changes[name] = dict(full=old, current=current.get(name))
    write(QUEUE / 'full_source_comparison.json', changes)
    patch = []
    for name in sorted(patched):
        patch.extend(difflib.unified_diff((BEFORE / Path(name).name).read_text().splitlines(True),
                                         (ROOT / name).read_text().splitlines(True),
                                         fromfile='before/' + name, tofile='after/' + name))
    (QUEUE / 'ablation_fix.diff').write_text(''.join(patch))
    write(QUEUE / 'source_hashes.json', current)
    for name, command in (('source_status.txt', ['status', '--short', '--branch']),
                          ('source_head.txt', ['rev-parse', 'HEAD']),
                          ('source.patch', ['diff', '--binary', 'HEAD'])):
        (QUEUE / name).write_bytes(subprocess.check_output(['git', '-C', str(ROOT), *command]))
    with tarfile.open(QUEUE / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for directory in ('src/vita_qmix', 'src/vita', 'src/robust_comm_attack', 'configs/vita_qmix', 'external/pymarl2', 'tools'):
            archive.add(ROOT / directory, arcname=directory,
                        filter=lambda member: None if '__pycache__' in member.name or '/.git/' in member.name else member)
        archive.add(ROOT / 'tests/test_vita_qmix_backbone.py', arcname='tests/test_vita_qmix_backbone.py')


def metric_summary(path):
    rows = [json.loads(line) for line in (path / 'metrics.jsonl').read_text().splitlines()]
    evaluations = [r for r in rows if r['type'] == 'evaluation']
    points = [(0, 0.)] + [(r['t_env'], r['win_rate']) for r in evaluations]
    area = 0.
    for (x, y), (end, z) in zip(points, points[1:]):
        if x >= 1000000:
            break
        right = min(end, 1000000)
        interpolated = y + (z - y) * (right - x) / (end - x)
        area += (right - x) * (y + interpolated) / 2
    if points[-1][0] < 1000000:
        raise AssertionError('AUC requires the complete shared budget')
    tail = lambda boundary: sum(r['win_rate'] for r in evaluations if r['t_env'] >= boundary) / sum(r['t_env'] >= boundary for r in evaluations)
    validation = json.loads((path / 'validation.json').read_text()) if (path / 'validation.json').exists() else {}
    return dict(output=str(path), auc_0_to_1m=area / 1000000,
                tail_10=tail(900000), tail_20=tail(800000),
                final_eval_win_rate=evaluations[-1]['win_rate'], validation=validation,
                tail_definition='Mean scheduled evaluation points at >=90% or >=80% budget, including final overshoot.')


def main():
    global completed
    if (QUEUE / 'state.json').exists():
        raise FileExistsError('Refusing to restart or repeat an existing queue')
    if not BEFORE.is_dir():
        raise AssertionError('Pre-edit source backup missing')
    for name, _, _ in ORDER:
        output = output_for(name)
        if output.exists() or (output.parent / 'preflight').exists():
            raise FileExistsError(f'Refusing to overwrite: {output}')
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                      VITA_ABLATION_BEFORE_SOURCE=str(BEFORE))
    if subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip() != 'vita/qmix-backbone':
        raise AssertionError('Wrong WSL branch')
    if subprocess.run(['pgrep', '-f', 'SC2_x64'], stdout=subprocess.DEVNULL).returncode == 0:
        raise AssertionError('Another SC2 run exists; refuse parallel training')
    config = config_from_full()
    audit_sources()
    write(QUEUE / 'plan.json', dict(full_reference=str(base.FULL), seed=1, steps=1000000,
                                   from_scratch=True, session=SESSION, overwrite=False,
                                   launcher_command=[sys.executable, '-u', str(Path(__file__).resolve())],
                                   environment={key: os.environ[key] for key in ('SC2PATH', 'OMP_NUM_THREADS',
                                                 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE')},
                                   stages=[dict(name=name, output=str(output_for(name)),
                                                changed_reference_fields=changes, definition=definition)
                                           for name, changes, definition in ORDER],
                                   failure_policy='Stop immediately; no automatic retry or next-stage start.',
                                   single_training_seed=True))
    base.AUDIT = QUEUE
    queue_state('preflight', stage='cpu_regressions')
    cpu = ['env', 'CUDA_VISIBLE_DEVICES=', sys.executable, '-W', 'ignore::UserWarning']
    for stage, script, extra in (
        ('backbone_regression', 'tests/test_vita_qmix_backbone.py', []),
        ('native_regression', 'tools/test_vita_qmix_native_attention.py', []),
        ('recovery_ablation_regression', 'tools/run_vita_1o2r_recovery_ablation_wsl.py', ['--cpu-test']),
        ('module_ablation_regression', 'tools/test_vita_qmix_module_ablations.py', []),
    ):
        base.run(stage, cpu + [script] + extra)
    base.unchanged()
    for index, (name, changes, definition) in enumerate(ORDER):
        base.OUTPUT = output_for(name)
        base.AUDIT = base.OUTPUT.parent / 'preflight'
        base.AUDIT.mkdir(parents=True)
        write(base.AUDIT / 'source_hashes.json', hashes())
        overrides = copy.deepcopy(config)
        overrides['reference'].update(changes)
        overrides.update(evaluate=False, checkpoint_path='')
        write(base.AUDIT / 'overrides.json', overrides)
        write(base.AUDIT / 'ablation_definition.json', dict(
            full_reference=str(base.FULL), changes={key: [config['reference'][key], value] for key, value in changes.items()},
            semantics=definition, seed=1, steps=1000000, from_scratch=True))
        queue_state('preflight', index, name, output=str(base.OUTPUT))
        smoke = copy.deepcopy(overrides)
        smoke.update(t_max=20000, save_model_interval=10000)
        scheduled = base.AUDIT / 'scheduled_20k'
        base.entry('scheduled_20k', scheduled, smoke)
        write(base.AUDIT / 'scheduled_validation.json', base.validate(scheduled, 20000, smoke))
        strong = copy.deepcopy(smoke)
        for key in ('vita_trust_loss_delay_updates', 'vita_trust_loss_warmup_updates',
                    'vita_trust_gate_delay_updates', 'vita_trust_gate_warmup_updates'):
            strong['reference'][key] = 0
        diagnostic = base.AUDIT / 'full_strength_20k'
        base.entry('full_strength_20k', diagnostic, strong)
        report = base.validate(diagnostic, 20000, strong)
        write(base.AUDIT / 'full_strength_validation.json', report)
        write(base.AUDIT / 'smoke_reload_validation.json', base.reload_checkpoint('smoke_reload_32', report['checkpoint'], strong))
        base.unchanged()
        (base.AUDIT / 'PREFLIGHT_PASSED').write_text(base.stamp() + '\n')
        queue_state('training', index, name, output=str(base.OUTPUT), preflight='PASS')
        print(base.stamp(), 'PREFLIGHT_PASSED; START', name, '1M FROM SCRATCH', flush=True)
        started = time.monotonic()
        base.entry('formal_1m', base.OUTPUT, overrides)
        duration = time.monotonic() - started
        final = base.validate(base.OUTPUT, 1000000, overrides)
        reload_result = base.reload_checkpoint('final_reload_32', final['checkpoint'], overrides)
        final.update(checkpoint_reload='PASS', reload_eval_win_rate=reload_result['win_rate'],
                     formal_process_seconds=duration, effective_wall_fps=final['final_step'] / duration)
        write(base.OUTPUT / 'validation.json', final)
        summary = metric_summary(base.OUTPUT)
        write(base.OUTPUT / 'ablation_summary.json', summary)
        (base.AUDIT / 'COMPLETE').write_text(base.stamp() + '\n')
        completed.append(dict(name=name, **summary))
        queue_state('stage_complete', index, name)
        print(base.stamp(), 'STAGE COMPLETE', json.dumps(completed[-1]), flush=True)
    summary = dict(status='COMPLETE', seed=1, single_training_seed=True,
                   reference=metric_summary(base.FULL),
                   no_recovery=metric_summary(PARENT / 'wo_message_recovery_random_gate40_80_1m_20261011' / 'seed1'),
                   remaining_ablations=completed)
    write(QUEUE / 'summary.json', summary)
    (QUEUE / 'COMPLETE').write_text(base.stamp() + '\n')
    queue_state('COMPLETE')
    print(base.stamp(), 'ALL THREE ABLATIONS COMPLETE', flush=True)


completed = []
if __name__ == '__main__':
    with (QUEUE / 'queue.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except BaseException as error:
            traceback.print_exc()
            (QUEUE / 'FAILED').write_text(repr(error) + '\n')
            if base.AUDIT != QUEUE and base.AUDIT.is_dir():
                (base.AUDIT / 'FAILED').write_text(repr(error) + '\n')
            queue_state('FAILED', error=repr(error))
            raise
