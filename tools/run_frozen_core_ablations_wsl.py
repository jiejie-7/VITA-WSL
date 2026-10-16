"""Serial matched frozen tests of completed whole-module ablation checkpoints."""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

import run_vita_core_ablations_wsl as ablations
import run_frozen_trained_key_wsl as reference

ROOT = ablations.ROOT
TRAINING = ablations.OUTPUT
PREVIOUS = reference.OUTPUT
OUTPUT = Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/whole_module_key_clean_random_pgd20_r3_3x64_20261015_collectorfix')
RUNS = dict(trained_key_cap=ablations.FULL, interface=ablations.common.INTERFACE,
            wo_recovery=TRAINING / 'wo_recovery/seed1', wo_trust=TRAINING / 'wo_trust/seed1')
SEEDS, SCENARIOS, EPISODES = reference.SEEDS, reference.SCENARIOS, reference.EPISODES
write, stamp, fingerprints = ablations.write, ablations.stamp, ablations.fingerprints


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configurations():
    ablations.paired_configs()
    if not (TRAINING / 'COMPLETE').is_file() or not (PREVIOUS / 'COMPLETE').is_file():
        raise AssertionError('Training or reference frozen evaluation is incomplete')
    summary = json.loads((PREVIOUS / 'summary.json').read_text())
    if (summary['status'], summary['pgd_steps'], summary['restarts'], summary['epsilon'],
            summary['scale'], summary['gradient_mode']) != ('COMPLETE', 20, 3, .8, 1., 'complete'):
        raise AssertionError('Wrong frozen reference protocol')
    for name, expected in json.loads((TRAINING / 'provenance/source_hashes.json').read_text()).items():
        if sha(ROOT / name) != expected:
            raise AssertionError('Training implementation changed: ' + name)
    configs, checkpoints, hashes = {}, {}, {}
    for variant, run in RUNS.items():
        if not (run / 'COMPLETE').is_file():
            raise AssertionError('Incomplete run: ' + str(run))
        validation = json.loads((run / 'validation.json').read_text())
        if validation['status'] != 'PASS' or validation['checkpoint_reload'] != 'PASS':
            raise AssertionError('Unvalidated final checkpoint: ' + variant)
        config = json.loads((run / 'effective_config.json').read_text())
        config.setdefault('module_ablation', 'none')
        config.setdefault('key_risk_policy', 'none')
        checkpoint = Path((run / 'FINAL_CHECKPOINT').read_text().strip())
        state = json.loads((checkpoint / 'training_state.json').read_text())
        if state['t_env'] < 1000000 or checkpoint != Path(validation['checkpoint']):
            raise AssertionError('Not the validated final 1M checkpoint')
        if variant in ('wo_trust', 'wo_recovery'):
            arch = state['communication_architecture']
            if config['module_ablation'] != variant or arch['version'] != 6 or arch['module_ablation'] != variant:
                raise AssertionError('Wrong whole-module checkpoint')
        checkpoints[variant] = str(checkpoint)
        hashes[variant] = {str(checkpoint / name): sha(checkpoint / name) for name in (
            'agent.th', 'target_agent.th', 'mixer.th', 'target_mixer.th', 'opt.th', 'training_state.json')}
        configs[variant] = {key: copy.deepcopy(value) for key, value in config.items() if key not in reference.training.RUNTIME}
    full = configs['trained_key_cap']
    for variant, config in configs.items():
        allowed = {'key_risk_policy', 'module_ablation'}
        changed = {key for key in set(full) | set(config) if full.get(key) != config.get(key)}
        if changed - allowed:
            raise AssertionError('Unmatched training configuration: ' + repr((variant, changed)))
        expected_module = variant if variant in ('wo_trust', 'wo_recovery') else 'none'
        expected_key = 'node_odds_cap' if variant in ('trained_key_cap', 'wo_recovery') else 'none'
        if (config['module_ablation'], config['key_risk_policy']) != (expected_module, expected_key):
            raise AssertionError('Wrong module/Key combination')
    previous_hashes = json.loads((PREVIOUS / 'provenance/checkpoint_hashes.json').read_text())
    for variant in ('trained_key_cap', 'interface'):
        if hashes[variant] != previous_hashes[variant]:
            raise AssertionError('Reused result checkpoint differs: ' + variant)
    return configs, checkpoints, hashes, summary


def validate(destination, job):
    item = reference.validate_output(destination, job)
    mechanisms = json.loads((destination / 'mechanisms.json').read_text())
    config = json.loads((destination / 'effective_config.json').read_text())
    if mechanisms['variant'] != job['variant'] or mechanisms.get('frozen_posthoc_adapter', False):
        raise AssertionError('Wrong policy variant or post-hoc modification')
    if job['variant'] in ('wo_trust', 'wo_recovery') and mechanisms.get('frozen_posthoc_adapter') is not False:
        raise AssertionError('Missing explicit native-policy audit')
    if config['seed'] != job['seed'] or config['eval_scenario'] != job['scenario']:
        raise AssertionError('Wrong evaluation configuration')
    if job['variant'] == 'wo_trust' and mechanisms['confusions']:
        raise AssertionError('Removed Trust reported a prediction F1')
    return item


def main(options):
    configs, checkpoints, checkpoint_hashes, previous = configurations()
    if options.mode == 'inspect':
        print(json.dumps(dict(output=str(OUTPUT), checkpoints=checkpoints, seeds=list(SEEDS),
                              episodes=EPISODES, scenarios=list(SCENARIOS), new_jobs=18, reused_jobs=18,
                              pgd_steps=20, restarts=3, epsilon=.8, scale=1., no_training=True), indent=2))
        return
    if OUTPUT.exists():
        raise FileExistsError('Refusing to overwrite, restart, or repeat this queue')
    if subprocess.run(['pgrep', '-x', 'SC2_x64'], stdout=subprocess.DEVNULL).returncode == 0:
        raise AssertionError('Another SC2 experiment is running')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    lock = (OUTPUT / 'run.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', VITA_DIAG_GRADIENT='complete',
                      VITA_DIAG_RESTARTS='3', VITA_STRONG_VARIANT='interface')
    source = fingerprints()
    audit = OUTPUT / 'provenance'
    audit.mkdir()
    write(audit / 'source_hashes.json', source)
    write(audit / 'checkpoint_hashes.json', checkpoint_hashes)
    for name, args in (('head.txt', ['rev-parse', 'HEAD']), ('status.txt', ['status', '--short', '--branch']),
                       ('dirty.patch', ['diff', '--binary', 'HEAD'])):
        (audit / name).write_bytes(subprocess.check_output(['git', '-C', str(ROOT), *args]))
    with tarfile.open(audit / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for name in source:
            archive.add(ROOT / name, arcname=name)
    jobs = [dict(variant=variant, scenario=scenario, seed=seed) for scenario in SCENARIOS
            for seed in SEEDS for variant in ('wo_recovery', 'wo_trust')]
    write(audit / 'plan.json', dict(jobs=jobs, reused_reference=str(PREVIOUS),
                                   reference_variants=['trained_key_cap', 'interface'],
                                   episodes=EPISODES, seeds=list(SEEDS), no_training=True,
                                   node=.30, drop=.15, content=.15, epsilon=.8, scale=1.,
                                   pgd_steps=20, restarts=3, step_size=.5, gradient_mode='complete',
                                   budget='Relative spherical chord per node/link stage; not one combined bound.',
                                   seed_scope='Matched worker initial seeds; policy trajectories may differ.',
                                   termination='Stop on failure or completion. No retries, tuning, training or further runs.'))
    completed = []

    def state(status, **extra):
        write(OUTPUT / 'state.json', dict(status=status, utc=stamp(), completed_jobs=completed, **extra))

    def unchanged():
        if fingerprints() != source:
            raise AssertionError('Source changed during frozen evaluation')
        for group in checkpoint_hashes.values():
            if any(sha(Path(name)) != expected for name, expected in group.items()):
                raise AssertionError('Frozen checkpoint changed')

    try:
        state('RUNNING', phase='cpu_tests')
        for name in ('test_frozen_trained_key.py', 'test_vita_core_ablations.py', 'test_frozen_core_ablations.py'):
            with (audit / (name + '.stdout')).open('x') as stream:
                subprocess.run(['env', 'CUDA_VISIBLE_DEVICES=', sys.executable, '-W', 'ignore::UserWarning',
                                str(ROOT / 'tools' / name)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        unchanged()
        for variant in ('trained_key_cap', 'interface'):
            for scenario in SCENARIOS:
                for seed in SEEDS:
                    matches = [row for row in previous['jobs'] if
                               (row['variant'], row['scenario'], row['seed']) == (variant, scenario, seed)]
                    if len(matches) != 1:
                        raise AssertionError('Missing or duplicate reference result')
                    destination = Path(matches[0]['output'])
                    if json.loads((destination / 'validation.json').read_text())['status'] != 'PASS':
                        raise AssertionError('Reference validation failed')
                    job = dict(variant=variant, scenario=scenario, seed=seed)
                    completed.append(dict(validate(destination, job), reused_reference=True))
        write(audit / 'reference_results.json', completed)
        for index, job in enumerate(jobs):
            unchanged()
            destination = OUTPUT / job['variant'] / job['scenario'] / ('seed' + str(job['seed']))
            values = dict(configs[job['variant']], evaluate=True, seed=job['seed'], test_nepisode=EPISODES,
                          checkpoint_path=checkpoints[job['variant']], eval_scenario=job['scenario'],
                          pgd_steps=20, pgd_step_size=.5)
            command = [sys.executable, '-u', '-W', 'ignore::UserWarning',
                       str(ROOT / 'tools/evaluate_frozen_core_ablations.py'), '--method', 'vita_qmix',
                       '--map', '1o_2r_vs_4r', '--output', str(destination), '--overrides', json.dumps(values)]
            write(audit / ('job' + str(index) + '.json'), dict(job=job, command=command,
                                                            environment=dict(VITA_EVAL_MODEL=job['variant'])))
            state('RUNNING', phase='evaluation', current_job=job, new_job_index=index, new_total_jobs=len(jobs))
            print(stamp(), 'START', json.dumps(job), flush=True)
            with (audit / ('job' + str(index) + '.stdout')).open('x') as stream:
                subprocess.run(command, cwd=ROOT, env=dict(os.environ, VITA_EVAL_MODEL=job['variant']),
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            unchanged()
            item = validate(destination, job)
            write(destination / 'validation.json', dict(status='PASS', checkpoint=checkpoints[job['variant']], **job))
            completed.append(dict(item, reused_reference=False))
            print(stamp(), 'PASS', json.dumps(item), flush=True)
        reference.RUNS = RUNS
        methods = reference.summarize(completed)
        differences = {}
        for variant in ('interface', 'wo_recovery', 'wo_trust'):
            differences[variant] = {scenario: dict(
                full_minus_ablation=methods['trained_key_cap'][scenario]['mean'] - methods[variant][scenario]['mean'],
                per_eval_seed={str(seed): methods['trained_key_cap'][scenario]['per_seed'][str(seed)] -
                              methods[variant][scenario]['per_seed'][str(seed)] for seed in SEEDS}) for scenario in SCENARIOS}
        unchanged()
        write(OUTPUT / 'summary.json', dict(status='COMPLETE', methods=methods, jobs=completed,
                                           differences=differences, new_jobs=len(jobs), reused_jobs=18,
                                           single_training_seed=True, eval_seed_sd_ddof=1, no_training=True,
                                           pgd_steps=20, restarts=3, epsilon=.8, scale=1., gradient_mode='complete',
                                           metric_applicability=dict(wo_trust='Risk F1 unavailable: module removed.',
                                                                     wo_recovery='Candidate errors are bypass inputs, not recovery quality.'),
                                           interpretation='No statistical significance or independent module-interaction attribution claimed.'))
        state('COMPLETE', phase='complete')
        (OUTPUT / 'COMPLETE').write_text(stamp() + '\n')
        print(stamp(), 'COMPLETE; NO FURTHER RUNS', flush=True)
    except BaseException as error:
        traceback.print_exc()
        state('FAILED', error=repr(error))
        (OUTPUT / 'FAILED').write_text(repr(error) + '\n')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('inspect', 'run'), default='inspect')
    main(parser.parse_args())
