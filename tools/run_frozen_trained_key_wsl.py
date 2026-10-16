"""Serial matched frozen evaluation; no training, retry, or checkpoint selection."""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import traceback

import run_trainable_key_risk_wsl as training

ROOT = training.ROOT
RUNS = {
    'trained_key_cap': training.TRIAL / 'seed1',
    'full': Path('/home/jiejie/VITA/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_random_only_mixed_gate40_80_1m_20261009/seed1'),
    'interface': training.INTERFACE,
}
OUTPUT = Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/trained_key_cap_clean_random_pgd20_r3_3x64_20261015')
REFERENCE = training.FROZEN
SEEDS = (4101, 5101, 6101)
SCENARIOS = ('clean', 'seen_random_joint', 'pgd_joint')
EPISODES = 64
write, stamp, fingerprints = training.write, training.stamp, training.hashes


def validate_output(destination, job):
    if not (destination / 'COMPLETE').is_file() or (destination / 'FAILED').exists():
        raise AssertionError('Incomplete evaluation: ' + str(destination))
    result = json.loads((destination / 'evaluation.json').read_text())
    mechanisms = json.loads((destination / 'mechanisms.json').read_text())
    scenario = job['scenario']
    clean = scenario == 'clean'
    if (result['scenario'], result['episodes'], result['epsilon'], result['scale'], result['pgd_steps']) != (
            scenario, EPISODES, 0 if clean else .8, 0 if clean else 1., 20 if scenario == 'pgd_joint' else 0):
        raise AssertionError('Wrong scenario or budget')
    if not result['isolated_evaluation_environment'] or result['unique_trajectories'] != EPISODES:
        raise AssertionError('Missing independent trajectories')
    if result['worker_environment_seeds'] != [1000000000 + job['seed'] + i for i in range(8)]:
        raise AssertionError('Wrong worker seeds')
    counts = [result[key] for key in ('node_edges', 'drop_edges', 'corrupt_edges')]
    if (clean and any(counts)) or (not clean and any(value <= 0 for value in counts)):
        raise AssertionError('Attack activation mismatch')
    if not mechanisms['weights_unchanged'] or mechanisms['labels_used_by_execution']:
        raise AssertionError('Frozen/label boundary violation')
    if any(not math.isfinite(row['mean']) for row in mechanisms['means'].values()):
        raise AssertionError('Nonfinite mechanism value')
    if scenario == 'pgd_joint':
        audit = json.loads((destination / 'strong_pgd_audit.json').read_text())
        if (audit['steps'], audit['restarts'], audit['gradient_mode']) != (20, 3, 'complete'):
            raise AssertionError('Weakened PGD search')
        proof = audit['five_step_comparison']
        if proof['environment_states'] <= 0 or proof['minimum_margin_gain'] < -1e-6:
            raise AssertionError('Failed stronger-search check')
        if not audit['no_oracle_policy'] or not audit['weights_unchanged']:
            raise AssertionError('PGD policy boundary violation')
        for name in ('budget.node_chord', 'budget.link_chord'):
            if abs(mechanisms['means'][name]['mean'] - .8) > 2e-4:
                raise AssertionError('Relative chord budget mismatch')
        if result['agents'] <= 0:
            raise AssertionError('PGD never evaluated active decisions')
    return dict(**job, win_rate=result['win_rate'], wins=round(result['win_rate'] * EPISODES),
                episodes=EPISODES, elapsed=result['elapsed'], output=str(destination))


def summarize(completed):
    methods = {}
    for variant in RUNS:
        item = {}
        for scenario in SCENARIOS:
            group = [row for row in completed if row['variant'] == variant and row['scenario'] == scenario]
            if len(group) != len(SEEDS):
                raise AssertionError('Missing paired results')
            means, confusions = {}, {}
            flips, agents, kl_sum = 0, 0, 0.
            for row in group:
                destination = Path(row['output'])
                evaluation = json.loads((destination / 'evaluation.json').read_text())
                diag = json.loads((destination / 'mechanisms.json').read_text())
                flips += evaluation['action_flips']; agents += evaluation['agents']; kl_sum += evaluation['q_softmax_kl_sum']
                for name, metric in diag['means'].items():
                    accumulator = means.setdefault(name, dict(sum=0., count=0))
                    accumulator['sum'] += metric['sum']; accumulator['count'] += metric['count']
                for name, metric in diag['confusions'].items():
                    accumulator = confusions.setdefault(name, {key: 0 for key in ('tp', 'fp', 'fn', 'tn')})
                    for key in accumulator: accumulator[key] += metric[key]
            for counts in confusions.values():
                tp, fp, fn, tn = (counts[key] for key in ('tp', 'fp', 'fn', 'tn'))
                counts.update(f1=None if tp + fn == 0 else 2 * tp / max(2 * tp + fp + fn, 1),
                              precision=None if tp + fp == 0 else tp / (tp + fp),
                              recall=None if tp + fn == 0 else tp / (tp + fn), count=tp + fp + fn + tn)
            item[scenario] = dict(mean=statistics.mean(row['win_rate'] for row in group),
                                  eval_seed_sd=statistics.stdev(row['win_rate'] for row in group),
                                  wins=sum(row['wins'] for row in group), episodes=EPISODES * len(group),
                                  per_seed={str(row['seed']): row['win_rate'] for row in group},
                                  action_flip_rate=None if not agents else flips / agents,
                                  q_softmax_kl=None if not agents else kl_sum / agents,
                                  means={name: dict(row, mean=row['sum'] / row['count']) for name, row in means.items()},
                                  confusions=confusions)
        for scenario in ('seen_random_joint', 'pgd_joint'):
            difference = [item[scenario]['per_seed'][str(seed)] - item['clean']['per_seed'][str(seed)] for seed in SEEDS]
            item[scenario]['change_vs_clean'] = dict(mean=statistics.mean(difference), eval_seed_sd=statistics.stdev(difference))
        methods[variant] = item
    return methods


def main():
    if OUTPUT.exists():
        raise FileExistsError('Refusing to overwrite, restart, or resume this evaluation')
    if subprocess.run(['pgrep', '-x', 'SC2_x64'], stdout=subprocess.DEVNULL).returncode == 0:
        raise AssertionError('SC2 is busy')
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'vita/source-conditioned-recovery':
        raise AssertionError('Wrong authoritative WSL checkout')
    if not (training.TRIAL / 'COMPLETE').is_file() or not (REFERENCE / 'COMPLETE').is_file():
        raise AssertionError('Training or reference PGD is incomplete')
    for name, expected in json.loads((training.TRIAL / 'preflight/source_hashes.json').read_text()).items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise AssertionError('Training source changed: ' + name)
    source = fingerprints()
    configs, checkpoints, checkpoint_hashes = {}, {}, {}
    for variant, run in RUNS.items():
        if not (run / 'COMPLETE').is_file(): raise AssertionError('Training incomplete: ' + variant)
        if variant != 'full':
            validation = json.loads((run / 'validation.json').read_text())
            if validation['status'] != 'PASS' or validation.get('checkpoint_reload') != 'PASS':
                raise AssertionError('Final checkpoint not validated: ' + variant)
        config = json.loads((run / 'effective_config.json').read_text())
        # Old Full predates these flags; make only their existing loader defaults explicit.
        for key, value in dict(source_recovery=False, decision_quality=False, residual_trust=False,
                               recovery_interface='legacy', source_reference_revision=1,
                               history_rate=.1, history_max_age=50., decision_sample_stride=8,
                               decision_kv_weight=.05, decision_margin_weight=.05,
                               decision_quality_weight=.05, key_risk_policy='none').items():
            config.setdefault(key, value)
        if any(config.get(key, False) for key in ('source_recovery', 'decision_quality', 'residual_trust')):
            raise AssertionError('Wrong recovery flags')
        if config.get('key_risk_policy', 'none') != ('node_odds_cap' if variant == 'trained_key_cap' else 'none'):
            raise AssertionError('Wrong trained model')
        if config['recovery_interface'] != ('legacy' if variant == 'full' else 'separated_v1'):
            raise AssertionError('Wrong interface')
        checkpoint = Path((run / 'FINAL_CHECKPOINT').read_text().strip())
        if json.loads((checkpoint / 'training_state.json').read_text())['t_env'] < 1000000:
            raise AssertionError('Not the final 1M checkpoint')
        checkpoint_hashes[variant] = {str(checkpoint / name): hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
                                    for name in ('agent.th', 'target_agent.th', 'mixer.th', 'target_mixer.th', 'opt.th', 'training_state.json')}
        configs[variant] = {key: copy.deepcopy(value) for key, value in config.items() if key not in training.RUNTIME}
        checkpoints[variant] = str(checkpoint)
    for variant in ('interface', 'trained_key_cap'):
        for key in set(configs['full']) | set(configs[variant]):
            if key not in ('recovery_interface', 'key_risk_policy') and configs['full'].get(key) != configs[variant].get(key):
                raise AssertionError('Unmatched training setting: ' + key)
    previous_hashes = json.loads((REFERENCE / 'provenance/checkpoint_hashes.json').read_text())
    for variant in ('full', 'interface'):
        if checkpoint_hashes[variant] != previous_hashes[variant]:
            raise AssertionError('Reference PGD used different weights')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    lock = (OUTPUT / 'run.lock').open('a'); fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                      VITA_DIAG_GRADIENT='complete', VITA_DIAG_RESTARTS='3', VITA_STRONG_VARIANT='interface')
    audit = OUTPUT / 'provenance'; audit.mkdir()
    write(audit / 'source_hashes.json', source); write(audit / 'checkpoint_hashes.json', checkpoint_hashes)
    (audit / 'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short', '--branch'], cwd=ROOT))
    (audit / 'dirty.patch').write_bytes(subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=ROOT))
    with tarfile.open(audit / 'evaluation_source.tar.gz', 'x:gz') as archive:
        for name in source: archive.add(ROOT / name, arcname=name)
    jobs = []
    for seed in SEEDS:
        for scenario in ('clean', 'seen_random_joint'):
            for variant in RUNS: jobs.append(dict(variant=variant, scenario=scenario, seed=seed))
        jobs.append(dict(variant='trained_key_cap', scenario='pgd_joint', seed=seed))
    write(audit / 'plan.json', dict(jobs=jobs, reference_pgd=str(REFERENCE),
                                   reference_reused_only_after_weight_and_default_off_parity_checks=True,
                                   episodes=EPISODES, no_training=True, single_training_seed=True,
                                   seeds=list(SEEDS), node=.30, drop=.15, content=.15, epsilon=.8, scale=1.,
                                   pgd_steps=20, pgd_restarts=3, pgd_step_size=.5, gradient_mode='complete',
                                   trained_model_uses_native_cap=True, no_second_posthoc_cap=True,
                                   budget='Relative spherical chord per node/link stage, not one combined L2 bound.',
                                   seed_scope='Matched initial worker seeds; trajectories and subsequent events may diverge.',
                                   termination='Stop after summary; no further runs, retries, tuning or training.'))
    completed = []

    def state(status, **extra):
        write(OUTPUT / 'state.json', dict(status=status, utc=stamp(), completed_jobs=completed, **extra))

    def unchanged():
        if source != fingerprints(): raise AssertionError('Source changed during evaluation')
        for group in checkpoint_hashes.values():
            for name, expected in group.items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                    raise AssertionError('Frozen checkpoint changed')

    try:
        state('RUNNING', phase='cpu_tests')
        for name in ('test_trainable_key_risk.py', 'test_frozen_trained_key.py'):
            with (audit / (name + '.stdout')).open('x') as stream:
                subprocess.run(['env', 'CUDA_VISIBLE_DEVICES=', sys.executable, '-W', 'ignore::UserWarning',
                                str(ROOT / 'tools' / name)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        unchanged()
        for variant in ('full', 'interface'):
            for seed in SEEDS:
                job = dict(variant=variant, scenario='pgd_joint', seed=seed)
                destination = REFERENCE / variant / ('seed' + str(seed))
                if json.loads((destination / 'validation.json').read_text())['status'] != 'PASS':
                    raise AssertionError('Invalid reference validation')
                completed.append(dict(validate_output(destination, job), reused_reference=True))
        write(audit / 'reference_results.json', completed)
        for index, job in enumerate(jobs):
            unchanged()
            destination = OUTPUT / job['variant'] / job['scenario'] / ('seed' + str(job['seed']))
            values = dict(configs[job['variant']], evaluate=True, seed=job['seed'], test_nepisode=EPISODES,
                          checkpoint_path=checkpoints[job['variant']], eval_scenario=job['scenario'],
                          pgd_steps=20, pgd_step_size=.5)
            command = [sys.executable, '-u', '-W', 'ignore::UserWarning', str(ROOT / 'tools/evaluate_frozen_trained_key.py'),
                       '--method', 'vita_qmix', '--map', '1o_2r_vs_4r', '--output', str(destination), '--overrides', json.dumps(values)]
            write(audit / ('job' + str(index) + '.json'), dict(job=job, command=command, environment=dict(VITA_EVAL_MODEL=job['variant'])))
            state('RUNNING', phase='evaluation', current_job=job, new_job_index=index, new_total_jobs=len(jobs))
            print(stamp(), 'START', json.dumps(job), flush=True)
            with (audit / ('job' + str(index) + '.stdout')).open('x') as stream:
                subprocess.run(command, cwd=ROOT, env=dict(os.environ, VITA_EVAL_MODEL=job['variant']),
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            unchanged()
            item = validate_output(destination, job)
            write(destination / 'validation.json', dict(status='PASS', checkpoint=checkpoints[job['variant']], **job))
            completed.append(dict(item, reused_reference=False))
            print(stamp(), 'PASS', json.dumps(item), flush=True)
        unchanged()
        write(OUTPUT / 'summary.json', dict(status='COMPLETE', methods=summarize(completed), jobs=completed,
                                           single_training_seed=True, eval_seed_sd_ddof=1,
                                           no_training=True, pgd_steps=20, restarts=3, epsilon=.8, scale=1.,
                                           gradient_mode='complete', old_pgd_reference=str(REFERENCE),
                                           new_jobs=len(jobs), reused_pgd_jobs=6))
        state('COMPLETE', phase='complete'); (OUTPUT / 'COMPLETE').write_text(stamp() + '\n')
        print(stamp(), 'COMPLETE; NO FURTHER RUNS', flush=True)
    except BaseException as error:
        traceback.print_exc(); state('FAILED', error=repr(error)); (OUTPUT / 'FAILED').write_text(repr(error) + '\n')
        raise


if __name__ == '__main__': main()
