#!/usr/bin/env python3
"""Prepare the current native-attention VITA for 6h_vs_8z; never launch by default."""
import argparse
import copy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/home/jiejie/VITA/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_random_only_mixed_gate40_80_1m_20261009/seed1')
RUNTIME = {'environment_info', 'environment_worker_seeds', 'communication_architecture',
           'n_agents', 'n_actions', 'state_shape', 'obs_shape', 'device'}
SIXH_DEFENSE_WARMUP = {
    'vita_trust_loss_delay_updates': 80,
    'vita_trust_loss_warmup_updates': 80,
    'vita_trust_gate_delay_updates': 240,
    'vita_trust_gate_warmup_updates': 120,
}


def bootstrap():
    for path in (ROOT / 'external/on-policy', ROOT, ROOT / 'src', ROOT / 'external/pymarl2/src'):
        sys.path.insert(0, str(path))
    from vita_qmix.bootstrap import pin_namespaces
    pin_namespaces(ROOT)


def prepare(scenario='mixed', budget=10000000, seed=1, test_interval=10000):
    if test_interval <= 0:
        raise ValueError('test_interval must be positive')
    bootstrap()
    from vita_qmix.config import load_config, schedule, verify_upstream
    verify_upstream()
    original = json.loads((SOURCE / 'effective_config.json').read_text())
    assert (SOURCE / 'COMPLETE').is_file(), 'Source experiment is incomplete'
    assert original['comm_backbone'] == 'native_qmix_att'
    overrides = {k: copy.deepcopy(v) for k, v in original.items() if k not in RUNTIME}
    overrides['env_args']['map_name'] = '6h_vs_8z'
    overrides.update(seed=seed, t_max=budget, epsilon_anneal_time=500000,
                     max_neighbors=5, comm_sight_range=999.,
                     attack_scenario=scenario,
                     eval_scenario='clean' if scenario == 'clean' else 'seen_random_joint',
                     checkpoint_path='', evaluate=False, test_nepisode=32, test_interval=test_interval,
                     activation_checkpoint=True, activation_checkpoint_stride=2)
    expected = {'vita_attack_training_mode': 'mixed_adaptive', 'vita_attack_adaptive_fraction': 0.,
                'vita_attack_clean_episode_prob': .2, 'vita_attack_scale_min': .5,
                'vita_attack_scale_max': 1.5, 'vita_attack_epsilon_min': .4,
                'vita_attack_epsilon_max': .8, 'vita_node_attack_budget': .3,
                'vita_edge_attack_drop_budget': .15, 'vita_edge_attack_perturb_budget': .15,
                'vita_edge_attack_stale_budget': 0., 'vita_shared_attack_epsilon': .8,
                'vita_joint_attack_protocol': 'shared_relative_random_v1',
                'vita_shared_attack_operator': 'norm_bounded_random',
                'vita_trust_loss_delay_updates': 8, 'vita_trust_loss_warmup_updates': 8,
                'vita_trust_gate_delay_updates': 40, 'vita_trust_gate_warmup_updates': 80}
    for key, value in expected.items():
        assert overrides['reference'][key] == value, key
    # Retain the current backbone, but restore the prior 6h/MMM2 defense timing.
    # These are fixed 3200-step units, not actual QMIX optimizer update counts.
    overrides['reference'].update(SIXH_DEFENSE_WARMUP)
    reference_changes = {k for k in original['reference']
                         if original['reference'][k] != overrides['reference'][k]}
    assert reference_changes == set(SIXH_DEFENSE_WARMUP)
    cfg = load_config('vita_qmix', '6h_vs_8z', overrides)
    assert (cfg.lr, cfg.td_lambda, cfg.grad_norm_clip, cfg.batch_size_run, cfg.batch_size,
            cfg.buffer_size) == (.001, .3, 20., 8, 128, 5000)
    assert cfg.comm_schedule == 'immediate' and cfg.comm_fusion == 'native_concat'
    changes = {k: [v, vars(cfg).get(k)] for k, v in original.items()
               if k not in RUNTIME and v != vars(cfg).get(k)}
    allowed = {'env_args', 't_max', 'seed', 'epsilon_anneal_time', 'max_neighbors',
               'activation_checkpoint', 'activation_checkpoint_stride', 'attack_scenario', 'eval_scenario',
               'reference', 'test_interval'}
    assert set(changes) <= allowed, changes
    from envs.starcraft import StarCraft2Env
    env = StarCraft2Env(**cfg.env_args)
    info = env.get_env_info()
    assert env.n_agents == 6 and env.n_enemies == 8 and info['episode_limit'] == 150
    env.close()
    map_file = Path(os.environ.get('SC2PATH', '/home/jiejie/StarCraftII')).expanduser() / 'Maps/SMAC_Maps/6h_vs_8z.SC2Map'
    assert map_file.is_file(), str(map_file)
    return overrides, {'map': '6h_vs_8z', 'scenario': scenario, 'budget': budget,
                       'source_run': str(SOURCE), 'source_config_diff': changes,
                       'environment_info': info, 'map_file': str(map_file),
                       'defense_warmup_overrides': SIXH_DEFENSE_WARMUP.copy(),
                       'schedule': {str(t): schedule(cfg, t) for t in (0, 256000, 384000, 512000, 768000, 960000, 1152000)},
                       'gpu_sc2_smoke': 'NOT_RUN', 'formal_training': 'NOT_STARTED',
                       'hardware_note': 'Stride2 checkpointing preserves math; actual 8GB peak/FPS requires SC2 smoke.'}


def assert_idle():
    result = subprocess.check_output(['ps', '-eo', 'pid,args'], text=True)
    keywords = ('SC2_x64', 'run_tmc_mixed_', 'run_tmc_clean_', 'tools/run_vita_qmix.py',
                'train_smac.py', 'tmc/src/main.py')
    busy = [line for line in result.splitlines() if any(key in line for key in keywords)]
    if busy:
        raise RuntimeError('Refusing GPU/SC2 overlap with another experiment:\n' + '\n'.join(busy))


def entry(destination, overrides):
    env = os.environ.copy()
    env.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, str(ROOT / 'tools/run_vita_qmix.py'), '--method', 'vita_qmix',
                    '--map', '6h_vs_8z', '--output', str(destination),
                    '--overrides', json.dumps(overrides)], cwd=ROOT, env=env, check=True)


def validate(destination, budget, scenario):
    assert (destination / 'COMPLETE').is_file() and not (destination / 'FAILED').exists()
    rows = [json.loads(line) for line in (destination / 'metrics.jsonl').read_text().splitlines()]
    collections = [r for r in rows if r['type'] == 'collection']
    evals = [r for r in rows if r['type'] == 'evaluation']
    assert collections[-1]['t_env'] >= budget
    assert any(r['update'] > 0 for r in collections)
    for r in collections:
        assert all(math.isfinite(v) for v in r.values() if isinstance(v, (float, int)))
    for r in evals:
        assert r['episodes'] == 32 and r['isolated_evaluation_environment']
        assert r['scenario'] == ('clean' if scenario == 'clean' else 'seen_random_joint')
        assert r['pgd_steps'] == 0
        if scenario == 'clean':
            assert all(r[key] == 0 for key in ('node_edges', 'drop_edges', 'corrupt_edges'))
        else:
            assert r['epsilon'] == .8 and r['scale'] == 1.
            assert all(r[key] > 0 for key in ('node_edges', 'drop_edges', 'corrupt_edges'))
    if scenario == 'mixed':
        clean = sum(r['clean_episodes'] for r in collections)
        assert 0 < clean < len(collections) * 8
    path = Path((destination / 'FINAL_CHECKPOINT').read_text().strip())
    assert int(path.name) >= budget and (path / 'training_state.json').is_file()
    return {'checkpoint': str(path), 'last_eval': evals[-1], 'last_collection': collections[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('inspect', 'smoke', 'train'), default='inspect')
    parser.add_argument('--scenario', choices=('mixed', 'clean'), default='mixed')
    parser.add_argument('--steps', type=int, default=10000000)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--test-interval', type=int, default=10000,
                        help='Training environment steps between 32-episode evaluations')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--report', type=Path, help='Save an inspection report as pure JSON')
    options = parser.parse_args()
    assert options.steps > 0
    overrides, report = prepare(options.scenario, options.steps, options.seed, options.test_interval)
    if options.report is not None:
        if options.report.exists():
            raise FileExistsError(str(options.report))
        options.report.write_text(json.dumps(report, indent=2) + '\n')
    if options.mode == 'inspect':
        print(json.dumps(report, indent=2))
        return
    if options.output is None:
        parser.error('--output is required for smoke or train')
    assert_idle()
    output = options.output.resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite ' + str(output))
    preflight = output.parent / (output.name + '_preflight')
    preflight.mkdir(parents=True, exist_ok=False)
    (preflight / 'plan.json').write_text(json.dumps(report, indent=2))
    (preflight / 'source.patch').write_bytes(subprocess.check_output(['git', '-C', str(ROOT), 'diff', '--binary', 'HEAD']))
    paths = list((ROOT / 'src/vita_qmix').glob('*.py')) + list((ROOT / 'src/vita').rglob('*.py'))
    paths += list((ROOT / 'src/robust_comm_attack').glob('*.py')) + list((ROOT / 'configs/vita_qmix').glob('*'))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    (preflight / 'source_hashes.json').write_text(json.dumps(hashes, indent=2))
    entry(preflight / 'smoke', dict(overrides, t_max=20000, save_model_interval=10000))
    summary = validate(preflight / 'smoke', 20000, options.scenario)
    entry(preflight / 'reload', dict(overrides, evaluate=True, checkpoint_path=summary['checkpoint']))
    reload = json.loads((preflight / 'reload/evaluation.json').read_text())
    assert (preflight / 'reload/COMPLETE').is_file() and reload['episodes'] == 32
    assert reload['scenario'] == overrides['eval_scenario'] and reload['isolated_evaluation_environment']
    if options.scenario == 'mixed':
        assert all(reload[k] > 0 for k in ('node_edges', 'drop_edges', 'corrupt_edges'))
    for name, digest in hashes.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    # The real 20K schedule precedes defense activation. Stress full defenses
    # separately so GPU memory problems are caught before a multi-hour trial.
    stress_reference = copy.deepcopy(overrides['reference'])
    for key in ('vita_trust_loss_delay_updates', 'vita_trust_loss_warmup_updates',
                'vita_trust_gate_delay_updates', 'vita_trust_gate_warmup_updates'):
        stress_reference[key] = 0
    stress_overrides = dict(overrides, reference=stress_reference,
                            t_max=20000, save_model_interval=10000)
    entry(preflight / 'full_defense_diagnostic', stress_overrides)
    stress = validate(preflight / 'full_defense_diagnostic', 20000, options.scenario)
    (preflight / 'full_defense_diagnostic.json').write_text(json.dumps(stress, indent=2))
    for name, digest in hashes.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    (preflight / 'validation.json').write_text(json.dumps(summary, indent=2))
    (preflight / 'PREFLIGHT_PASSED').write_text(datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    if options.mode == 'smoke':
        return
    assert_idle()
    entry(output, overrides)
    (preflight / 'formal_summary.json').write_text(json.dumps(validate(output, options.steps, options.scenario), indent=2))


if __name__ == '__main__':
    main()
