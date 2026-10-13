"""Preserve the completed VITA Clean model/config; change only attack scenarios."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

import run_vita_native_att_1o2r_clean_1m as checks

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / 'tests/1o2r_vita_native_att_random_1m_20261005'
OUTPUT = Path('/root/autodl-tmp/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_random_only_mixed_1m_20261005/seed1')
CLEAN = Path('/root/autodl-tmp/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_clean_1m_20261005/seed1')
BASELINE = Path('/root/autodl-tmp/paper-runs/main/1o_2r_vs_4r/QMIX_ATT/native_random_only_mixed_1m_20261005/seed1')
checks.AUDIT, checks.OUTPUT, checks.NATIVE = AUDIT, OUTPUT, CLEAN


def stamp():
    return datetime.now(timezone.utc).isoformat()


def config_overrides():
    original = json.loads((CLEAN / 'effective_config.json').read_text())
    baseline = json.loads((BASELINE / 'effective_config.json').read_text())
    if not (CLEAN / 'COMPLETE').is_file() or not (BASELINE / 'COMPLETE').is_file():
        raise AssertionError('Paired Clean and attack baseline results must be complete')
    if original['reference'] != baseline['reference']:
        raise AssertionError('The shared attack reference differs from QMIX-att')
    for key in ('env_args', 'seed', 'batch_size_run', 'batch_size', 'buffer_size', 'lr',
                'td_lambda', 'optimizer', 'grad_norm_clip', 'gamma', 'epsilon_start',
                'epsilon_finish', 'epsilon_anneal_time', 'target_update_interval',
                'test_nepisode', 'test_interval', 'att_heads', 'att_embed_dim', 'rnn_hidden_dim'):
        if original[key] != baseline[key]:
            raise AssertionError(f'QMIX-att learning/evaluation mismatch: {key}')
    provenance = json.loads((CLEAN / 'provenance.json').read_text())
    for name, digest in dict(provenance['implementation_hashes'], **provenance['source_hashes']).items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f'Source changed from the completed VITA Clean trial: {name}')
    p = original['reference']
    expected = dict(vita_attack_training_mode='mixed_adaptive', vita_attack_adaptive_fraction=0,
                    vita_attack_clean_episode_prob=.2, vita_attack_scale_min=.5, vita_attack_scale_max=1.5,
                    vita_attack_epsilon_min=.4, vita_attack_epsilon_max=.8,
                    vita_node_attack_budget=.30, vita_edge_attack_drop_budget=.15,
                    vita_edge_attack_perturb_budget=.15, vita_edge_attack_stale_budget=0,
                    vita_shared_attack_epsilon=.8, vita_joint_attack_protocol='shared_relative_random_v1',
                    vita_shared_attack_operator='norm_bounded_random',
                    vita_trust_loss_delay_updates=80, vita_trust_loss_warmup_updates=80,
                    vita_trust_gate_delay_updates=240, vita_trust_gate_warmup_updates=120)
    for key, value in expected.items():
        if p[key] != value:
            raise AssertionError(f'Protocol/warmup changed: {key}')
    runtime = {'environment_info', 'environment_worker_seeds', 'communication_architecture',
               'n_agents', 'n_actions', 'state_shape', 'obs_shape', 'device'}
    overrides = {key: value for key, value in original.items() if key not in runtime}
    overrides.update(attack_scenario='mixed', eval_scenario='seen_random_joint',
                     checkpoint_path='', evaluate=False, t_max=1000000)
    checks.write(AUDIT / 'overrides.json', overrides)
    checks.write(AUDIT / 'paired_reference_paths.json', dict(vita_clean=str(CLEAN), qmix_att_attack=str(BASELINE)))
    return overrides


def validate(destination, budget):
    summary = checks.validate(destination, budget, 'seen_random_joint')
    current = json.loads((destination / 'effective_config.json').read_text())
    original = json.loads((CLEAN / 'effective_config.json').read_text())
    phase_keys = {'attack_scenario', 'eval_scenario', 't_max', 'save_model_interval'}
    differences = {key: [value, current.get(key)] for key, value in original.items()
                   if key not in phase_keys and value != current.get(key)}
    if differences:
        raise AssertionError(f'Unexpected changes from VITA Clean: {differences}')
    rows = [json.loads(line) for line in (destination / 'metrics.jsonl').read_text().splitlines()]
    collections = [r for r in rows if r.get('type') == 'collection']
    evaluations = [r for r in rows if r.get('type') == 'evaluation']
    if any(r['epsilon'] != .8 or r['scale'] != 1 or r['pgd_steps'] != 0 for r in evaluations):
        raise AssertionError('Training-time evaluation must use fixed seen random attacks')
    clean_count = sum(r['clean_episodes'] for r in collections)
    if not 0 < clean_count < len(collections) * current['batch_size_run']:
        raise AssertionError('Mixed training must include clean and attacked episodes')
    if any(r['epsilon_min'] < 0 or r['epsilon_max'] > .800001 for r in collections):
        raise AssertionError('Training epsilon lies outside the episode sampling bounds')
    summary['training_clean_episode_fraction'] = clean_count / (len(collections) * current['batch_size_run'])
    summary['paired_clean_config_differences'] = {key: [original[key], current[key]]
                                               for key in ('attack_scenario', 'eval_scenario')}
    return summary


def main():
    if OUTPUT.exists() or (AUDIT / 'state.json').exists():
        raise FileExistsError('Refusing to overwrite or restart this trial')
    os.environ.update(SC2PATH='/root/autodl-tmp/StarCraftII',
                      PYTHONPATH='/root/autodl-tmp/vita-speed-20261003/source-runtime',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    branch = subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip()
    if branch != 'vita/qmix-att-defense':
        raise AssertionError('Wrong native VITA deployment branch')
    for name, command in (('source_status.txt', ['status', '--short', '--branch']),
                          ('source_head.txt', ['rev-parse', 'HEAD']),
                          ('source.patch', ['diff', '--binary', 'HEAD'])):
        (AUDIT / name).write_bytes(subprocess.check_output(['git', '-C', str(ROOT), *command]))
    overrides = config_overrides()
    with tarfile.open(AUDIT / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for name in ('src/vita_qmix', 'src/vita', 'src/robust_comm_attack', 'configs/vita_qmix',
                     'external/pymarl2', 'tools/run_vita_qmix.py',
                     'tools/run_vita_native_att_1o2r_clean_1m.py',
                     'tools/run_vita_native_att_1o2r_random_1m.py',
                     'tools/test_vita_qmix_native_attention.py'):
            archive.add(ROOT / name, arcname=name,
                        filter=lambda member: None if '__pycache__' in member.name else member)
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (ROOT / 'src/vita_qmix').glob('*.py')}
    checks.write(AUDIT / 'implementation_hashes.json', hashes)
    checks.run('legacy_regression', [sys.executable, '-W', 'ignore::UserWarning', 'tests/test_vita_qmix_backbone.py'])
    checks.run('native_attention_regression', [sys.executable, '-W', 'ignore::UserWarning',
                                             'tools/test_vita_qmix_native_attention.py'])
    smoke = AUDIT / 'mixed_20k'
    checks.entry('mixed_20k', smoke, dict(overrides, t_max=20000, save_model_interval=10000))
    smoke_report = validate(smoke, 20000)
    checks.write(AUDIT / 'mixed_smoke_summary.json', smoke_report)
    reload = AUDIT / 'mixed_20k_reload'
    checks.entry('mixed_20k_reload', reload, dict(overrides, evaluate=True,
                                                checkpoint_path=smoke_report['checkpoint']))
    report = json.loads((reload / 'evaluation.json').read_text())
    if not (reload / 'COMPLETE').is_file() or report['episodes'] != 32 or report['scenario'] != 'seen_random_joint':
        raise AssertionError('Checkpoint reload/evaluation failed')
    if not report['isolated_evaluation_environment'] or any(report[k] <= 0 for k in ('node_edges', 'drop_edges', 'corrupt_edges')):
        raise AssertionError('Reload evaluation must be independent and attacked')
    checks.write(AUDIT / 'reload_summary.json', report)
    for name, digest in hashes.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f'Source changed during preflight: {name}')
    (AUDIT / 'PREFLIGHT_PASSED').write_text(stamp() + '\n')
    print(f'{stamp()} PREFLIGHT PASSED; START VITA RANDOM 1M FROM SCRATCH', flush=True)
    checks.entry('random_1m', OUTPUT, overrides)
    checks.write(AUDIT / 'final_summary.json', validate(OUTPUT, 1000000))
    checks.state('random_1m', 'complete')
    (AUDIT / 'COMPLETE').write_text(stamp() + '\n')
    print(f'{stamp()} VITA RANDOM 1M COMPLETE', flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        stage = json.loads((AUDIT / 'state.json').read_text()).get('stage', 'preflight') if (AUDIT / 'state.json').exists() else 'preflight'
        checks.state(stage, 'failed')
        (AUDIT / 'FAILED').write_text('See stage stdout and supervisor.log\n')
        raise
