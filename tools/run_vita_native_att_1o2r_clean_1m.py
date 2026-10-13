"""Serial preflight and the authorized, independent Clean 1M trial."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / 'tests/1o2r_vita_native_att_clean_1m_20261005'
OUTPUT = Path('/root/autodl-tmp/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_clean_1m_20261005/seed1')
NATIVE = Path('/root/autodl-tmp/paper-runs/main/1o_2r_vs_4r/QMIX_ATT/native_clean_1m_indep_eval_20261005/seed1')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def state(stage, status):
    write(AUDIT / 'state.json', dict(stage=stage, status=status, utc=stamp(), output=str(OUTPUT)))


def run(name, command):
    write(AUDIT / f'{name}.command.json', command)
    state(name, 'running')
    print(f'START {name}', flush=True)
    with (AUDIT / f'{name}.stdout').open('x') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'PASS {name}', flush=True)


def entry(name, destination, overrides):
    run(name, [sys.executable, '-u', '-W', 'ignore::UserWarning',
               str(ROOT / 'tools/run_vita_qmix.py'), '--method', 'vita_qmix',
               '--map', '1o_2r_vs_4r', '--output', str(destination),
               '--overrides', json.dumps(overrides)])


def validate(destination, minimum_steps, scenario):
    if not (destination / 'COMPLETE').is_file() or (destination / 'FAILED').exists():
        raise AssertionError(f'Run not complete: {destination}')
    cfg = json.loads((destination / 'effective_config.json').read_text())
    reference = json.loads((NATIVE / 'effective_config.json').read_text())
    for key in ('env_args', 'seed', 'batch_size_run', 'batch_size', 'buffer_size',
                'lr', 'td_lambda', 'grad_norm_clip', 'optimizer', 'gamma',
                'epsilon_start', 'epsilon_finish', 'epsilon_anneal_time',
                'target_update_interval', 'obs_last_action', 'obs_agent_id',
                'att_heads', 'att_embed_dim', 'rnn_hidden_dim', 'test_nepisode', 'test_interval'):
        if cfg[key] != reference[key]:
            raise AssertionError(f'Learning/evaluation mismatch from native: {key}')
    if cfg['reference'] != reference['reference']:
        raise AssertionError('VITA mechanism, attack or warmup reference changed')
    if cfg['communication_architecture']['wire_space'] != 'augmented_input_v1':
        raise AssertionError('Wrong wire representation')
    if cfg['comm_backbone'] != 'native_qmix_att' or cfg['comm_fusion'] != 'native_concat':
        raise AssertionError('Wrong backbone')
    if cfg['comm_sight_range'] != 999.0 or cfg['max_neighbors'] != 2:
        raise AssertionError('Topology changed unexpectedly')
    if cfg['communication_architecture']['message_input_dim'] != 62:
        raise AssertionError('Wire is not 49 obs + 10 previous actions + 3 IDs')
    info = cfg['environment_info']
    if (info['n_agents'], info['n_actions'], info['episode_limit']) != (3, 10, 50):
        raise AssertionError('Wrong map')
    provenance = json.loads((destination / 'provenance.json').read_text())
    if provenance['actual_agent'] != 'vita_qmix.native_attention.NativeAttentionVITAQAgent':
        raise AssertionError('Wrong runtime class')
    rows = [json.loads(line) for line in (destination / 'metrics.jsonl').read_text().splitlines()]
    collection = [row for row in rows if row['type'] == 'collection']
    evaluation = [row for row in rows if row['type'] == 'evaluation']
    if collection[-1]['t_env'] < minimum_steps or collection[-1]['update'] <= 0:
        raise AssertionError('Budget or replay update missing')
    for row in collection:
        for key in ('loss', 'loss_td', 'loss_auxiliary', 'grad_norm'):
            if key in row and not math.isfinite(row[key]):
                raise AssertionError(f'Nonfinite {key}')
    expected_seeds = [1000000001 + i for i in range(8)]
    for row in evaluation:
        if row['scenario'] != scenario or row['episodes'] != 32:
            raise AssertionError('Evaluation scenario or episode count differs')
        if not row['isolated_evaluation_environment'] or row['worker_environment_seeds'] != expected_seeds:
            raise AssertionError('Evaluation is not independent')
        if len(row['trajectory_hashes']) != 32:
            raise AssertionError('Evaluation trajectories missing')
    attack_totals = {key: sum(row[key] for row in collection + evaluation)
                     for key in ('node_edges', 'drop_edges', 'corrupt_edges')}
    if scenario == 'clean' and any(attack_totals.values()):
        raise AssertionError('Clean run contained injected attacks')
    if scenario != 'clean':
        for group in (collection, evaluation):
            if any(sum(row[key] for row in group) <= 0 for key in attack_totals):
                raise AssertionError('Mixed training/evaluation attack events missing')
    checkpoint = Path((destination / 'FINAL_CHECKPOINT').read_text().strip())
    for name in ('agent.th', 'mixer.th', 'opt.th', 'target_agent.th', 'target_mixer.th', 'training_state.json'):
        if not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size:
            raise AssertionError(f'Checkpoint missing {name}')
    saved = json.loads((checkpoint / 'training_state.json').read_text())
    if saved['t_env'] != collection[-1]['t_env'] or saved['updates'] != collection[-1]['update']:
        raise AssertionError('Checkpoint step/update mismatch')
    if saved['communication_architecture'] != cfg['communication_architecture']:
        raise AssertionError('Checkpoint architecture mismatch')
    return dict(status='PASS', t_env=saved['t_env'], updates=saved['updates'], checkpoint=str(checkpoint),
                attack_totals=attack_totals, last_eval_win_rate=evaluation[-1]['win_rate'],
                cumulative_fps=collection[-1]['fps'], peak_cuda_mb=collection[-1]['peak_cuda_mb'],
                evaluation_unique_trajectories=[row['unique_trajectories'] for row in evaluation],
                strict_resume=False)


def main():
    if OUTPUT.exists() or (AUDIT / 'state.json').exists():
        raise FileExistsError('Refusing to overwrite/restart trial')
    os.environ.update(SC2PATH='/root/autodl-tmp/StarCraftII',
                      PYTHONPATH='/root/autodl-tmp/vita-speed-20261003/source-runtime',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    branch = subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip()
    if branch != 'vita/qmix-att-defense':
        raise AssertionError('Wrong isolated branch')
    for name, command in (('source_status.txt', ['status', '--short', '--branch']),
                          ('source_head.txt', ['rev-parse', 'HEAD']),
                          ('source.patch', ['diff', '--binary', 'HEAD'])):
        (AUDIT / name).write_bytes(subprocess.check_output(['git', '-C', str(ROOT), *command]))
    with tarfile.open(AUDIT / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for name in ('src/vita_qmix', 'src/vita', 'src/robust_comm_attack', 'configs/vita_qmix',
                     'tools/test_vita_qmix_native_attention.py', 'tools/run_vita_native_att_1o2r_clean_1m.py',
                     'tools/run_vita_qmix.py', 'external/pymarl2', 'docs/VITA_QMIX_NATIVE_ATTENTION.md'):
            archive.add(ROOT / name, arcname=name,
                        filter=lambda member: None if '__pycache__' in member.name else member)
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (ROOT / 'src/vita_qmix').glob('*.py')}
    write(AUDIT / 'implementation_hashes.json', hashes)
    overrides = dict(
        comm_backbone='native_qmix_att', comm_input='augmented', comm_fusion='native_concat',
        comm_schedule='immediate', comm_sight_range=999.0, max_neighbors=2,
        attack_scenario='clean', eval_scenario='clean', seed=1, t_max=1000000,
        activation_checkpoint=False, cache_transport_directions=True,
        use_cuda=True, buffer_cpu_only=True, use_tensorboard=False, checkpoint_path='', evaluate=False,
        test_nepisode=32, test_interval=10000, log_interval=10000,
        runner_log_interval=10000, learner_log_interval=10000,
        save_model=True, save_model_interval=100000)
    write(AUDIT / 'overrides.json', overrides)
    run('legacy_regression', [sys.executable, '-W', 'ignore::UserWarning', 'tests/test_vita_qmix_backbone.py'])
    run('native_attention_regression', [sys.executable, '-W', 'ignore::UserWarning',
                                       'tools/test_vita_qmix_native_attention.py'])
    smoke = AUDIT / 'clean_20k'
    entry('clean_20k', smoke, dict(overrides, t_max=20000, save_model_interval=10000))
    clean_report = validate(smoke, 20000, 'clean')
    write(AUDIT / 'clean_smoke_summary.json', clean_report)
    # Bounded adapter validation only; not an authorized formal attack experiment.
    mixed = AUDIT / 'mixed_adapter_20k'
    entry('mixed_adapter_20k', mixed, dict(overrides, t_max=20000, save_model_interval=10000,
                                         attack_scenario='mixed', eval_scenario='seen_random_joint'))
    write(AUDIT / 'mixed_smoke_summary.json', validate(mixed, 20000, 'seen_random_joint'))
    reload = AUDIT / 'clean_20k_reload'
    entry('clean_20k_reload', reload, dict(overrides, evaluate=True, seed=1101,
                                          checkpoint_path=clean_report['checkpoint']))
    report = json.loads((reload / 'evaluation.json').read_text())
    if not (reload / 'COMPLETE').is_file() or report['episodes'] != 32:
        raise AssertionError('Checkpoint reload/evaluation failed')
    if not report['isolated_evaluation_environment'] or any(report[key] for key in ('node_edges', 'drop_edges', 'corrupt_edges')):
        raise AssertionError('Reload evaluation was attacked or non-independent')
    write(AUDIT / 'reload_summary.json', report)
    for name, digest in hashes.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f'Source changed during preflight: {name}')
    (AUDIT / 'PREFLIGHT_PASSED').write_text(stamp() + '\n')
    print('PREFLIGHT PASSED; START CLEAN 1M FROM SCRATCH', flush=True)
    entry('clean_1m', OUTPUT, overrides)
    final = validate(OUTPUT, 1000000, 'clean')
    write(AUDIT / 'final_summary.json', final)
    state('clean_1m', 'complete')
    (AUDIT / 'COMPLETE').write_text(stamp() + '\n')
    print('CLEAN 1M COMPLETE ' + json.dumps(final), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        state(json.loads((AUDIT / 'state.json').read_text()).get('stage', 'preflight')
              if (AUDIT / 'state.json').exists() else 'preflight', 'failed')
        (AUDIT / 'FAILED').write_text('See stage stdout and supervisor log\n')
        raise
