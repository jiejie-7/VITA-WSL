"""Matched final-weight Clean/PGD evaluation; serial, immutable, no retries."""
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
import run_frozen_recovery_pair_wsl as common

ROOT, RUNS, SEEDS, EPISODES = common.ROOT, common.RUNS, common.SEEDS, 64
OUTPUT = Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/interface_v2_clean_pgd5_3x64_20261014')
RANDOM = common.OUTPUT
common.TOOLS += ('tools/evaluate_frozen_interface_pgd.py', 'tools/test_frozen_interface_pgd.py',
                 'tools/run_frozen_interface_pgd_pair_wsl.py', 'tools/frozen_pgd_diagnostics.py',
                 'tools/evaluate_vita_qmix_mechanisms.py', 'tools/test_frozen_pgd_diagnostics.py')
write, stamp, fingerprints = common.write, common.stamp, common.fingerprints


def main():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError('Refusing to overwrite or resume evaluation')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT/'run.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if subprocess.run(['pgrep', '-x', 'SC2_x64'], stdout=subprocess.DEVNULL).returncode == 0:
        raise AssertionError('SC2 already running')
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'vita/source-conditioned-recovery':
        raise AssertionError('Wrong WSL checkout')
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                      VITA_DIAG_GRADIENT='complete', VITA_DIAG_RESTARTS='1')
    configs, checkpoints, checkpoint_hashes = {}, {}, {}
    for method, run in RUNS.items():
        if not (run/'COMPLETE').is_file(): raise AssertionError('Training incomplete: '+method)
        config = json.loads((run/'effective_config.json').read_text())
        for key,value in dict(t_max=1000000, seed=1, comm_backbone='native_qmix_att',
                              attack_scenario='mixed', eval_scenario='seen_random_joint',
                              batch_size_run=8, eval_epsilon=.8, eval_scale=1.).items():
            if config[key] != value: raise AssertionError(method+': '+key)
        if any(config.get(key, False) for key in ('source_recovery', 'decision_quality', 'residual_trust')):
            raise AssertionError('Wrong checkpoint flags')
        if config.get('recovery_interface', 'legacy') != ('legacy' if method == 'full' else 'separated_v1'):
            raise AssertionError('Wrong recovery architecture')
        checkpoint = Path((run/'FINAL_CHECKPOINT').read_text().strip())
        if json.loads((checkpoint/'training_state.json').read_text())['t_env'] < 1000000:
            raise AssertionError('Not a final 1M checkpoint')
        files = [checkpoint/name for name in ('agent.th', 'target_agent.th', 'mixer.th', 'target_mixer.th', 'opt.th', 'training_state.json')]
        checkpoint_hashes[method] = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        configs[method] = {key:copy.deepcopy(value) for key,value in config.items() if key not in common.RUNTIME}
        checkpoints[method] = str(checkpoint)
    for key,value in configs['full'].items():
        if key != 'recovery_interface' and configs['interface'].get(key) != value:
            raise AssertionError('Unmatched training settings: '+key)
    reference = json.loads((RUNS['interface'].parent/'preflight/source_hashes.json').read_text())
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected for name,expected in reference.items()):
        raise AssertionError('Training source changed')
    source = fingerprints()
    prior_hashes = json.loads((RANDOM/'provenance/checkpoint_hashes.json').read_text())
    if checkpoint_hashes != prior_hashes or not (RANDOM/'COMPLETE').is_file():
        raise AssertionError('Random reference is not the same pair of frozen weights')
    prior = json.loads((RANDOM/'summary.json').read_text())
    audit = OUTPUT/'provenance'
    audit.mkdir(exist_ok=False)
    write(audit/'source_hashes.json', source)
    write(audit/'checkpoint_hashes.json', checkpoint_hashes)
    write(audit/'random_reference.json', dict(path=str(RANDOM), methods=prior['methods']))
    (audit/'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short', '--branch'], cwd=ROOT))
    (audit/'dirty.patch').write_bytes(subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=ROOT))
    with tarfile.open(audit/'diagnostic_source.tar.gz', 'x:gz') as archive:
        for name in source: archive.add(ROOT/name, arcname=name)
    jobs = [dict(method=method, scenario=scenario, seed=seed) for seed in SEEDS
            for scenario in ('clean', 'pgd_joint') for method in RUNS]
    write(audit/'plan.json', dict(jobs=jobs, episodes=EPISODES, no_training=True, checkpoints=checkpoints,
          node=.30, drop=.15, content=.15, epsilon=.8, scale=1., pgd_steps=5, step_size=.5, restarts=1,
          gradient_mode='complete', selection='best visited margin per environment, including initial random candidate',
          budget='Per-stage spherical relative chord; not a total combined node+link L2 bound',
          single_training_seed=True, labels_used_by_execution=False,
          seed_scope='Disjoint worker initial seeds; trajectories and subsequent attack schedules can diverge between policies'))
    completed = []

    def state(phase, status, **extra):
        write(OUTPUT/'state.json', dict(phase=phase, status=status, utc=stamp(), completed_jobs=completed, **extra))

    def unchanged():
        if fingerprints() != source: raise AssertionError('Source changed during evaluation')
        for files in checkpoint_hashes.values():
            if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != value for path,value in files.items()):
                raise AssertionError('Frozen checkpoint changed')

    def validate(destination, job):
        if not (destination/'COMPLETE').is_file() or (destination/'FAILED').exists():
            raise AssertionError('Evaluation incomplete')
        result = json.loads((destination/'evaluation.json').read_text())
        mechanisms = json.loads((destination/'mechanisms.json').read_text())
        pgd = json.loads((destination/'pgd_audit.json').read_text())
        epsilon, scale = (0, 0) if job['scenario'] == 'clean' else (.8, 1.)
        if (result['scenario'], result['episodes'], result['epsilon'], result['scale']) != (job['scenario'], EPISODES, epsilon, scale):
            raise AssertionError('Wrong scenario or budget')
        if not result['isolated_evaluation_environment'] or result['unique_trajectories'] != EPISODES:
            raise AssertionError('Nonunique trajectories or shared environment')
        if result['worker_environment_seeds'] != [1000000000+job['seed']+i for i in range(8)]:
            raise AssertionError('Wrong worker seeds')
        counts = [result[key] for key in ('node_edges', 'drop_edges', 'corrupt_edges')]
        if job['scenario'] == 'clean':
            if any(counts): raise AssertionError('Clean contains attacks')
        else:
            if any(value <= 0 for value in counts) or result['pgd_steps'] != 5 or result['agents'] <= 0:
                raise AssertionError('Missing PGD or joint attacks')
            if pgd['gradient_mode'] != 'complete' or pgd['restarts'] != 1:
                raise AssertionError('PGD search mismatch')
            for name in ('budget.node_chord', 'budget.link_chord'):
                if abs(mechanisms['means'][name]['mean']-.8) > 2e-4:
                    raise AssertionError('Actual chord mismatch')
        if not mechanisms['weights_unchanged'] or mechanisms['labels_used_by_execution']:
            raise AssertionError('Frozen/label boundary violation')
        if any(not math.isfinite(row['mean']) for row in mechanisms['means'].values()):
            raise AssertionError('Nonfinite mechanisms')
        write(destination/'validation.json', dict(status='PASS', checkpoint=checkpoints[job['method']], **job))
        return dict(**job, win_rate=result['win_rate'], wins=round(result['win_rate']*EPISODES),
                    episodes=EPISODES, elapsed=result['elapsed'], output=str(destination))

    try:
        state('cpu_tests', 'RUNNING')
        for name in ('test_frozen_interface_pgd.py', 'test_frozen_pgd_diagnostics.py'):
            with (audit/(name+'.log')).open('x') as stream:
                subprocess.run(['env', 'CUDA_VISIBLE_DEVICES=', sys.executable, '-W', 'ignore::UserWarning',
                                str(ROOT/'tools'/name)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        unchanged()
        for index, job in enumerate(jobs):
            destination = OUTPUT/job['method']/job['scenario']/('seed'+str(job['seed']))
            values = dict(configs[job['method']], evaluate=True, seed=job['seed'], test_nepisode=EPISODES,
                          checkpoint_path=checkpoints[job['method']], eval_scenario=job['scenario'],
                          pgd_steps=5, pgd_step_size=.5)
            command = [sys.executable, '-u', '-W', 'ignore::UserWarning', str(ROOT/'tools/evaluate_frozen_interface_pgd.py'),
                       '--method', 'vita_qmix', '--map', '1o_2r_vs_4r', '--output', str(destination),
                       '--overrides', json.dumps(values)]
            write(audit/('job'+str(index)+'.json'), dict(job=job, command=command,
                  environment=dict(VITA_DIAG_GRADIENT='complete', VITA_DIAG_RESTARTS='1')))
            state('evaluation', 'RUNNING', current_job=job, job_index=index, total_jobs=len(jobs))
            print(stamp(), 'START', json.dumps(job), flush=True)
            with (audit/('job'+str(index)+'.stdout')).open('x') as stream:
                subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
            unchanged()
            completed.append(validate(destination, job))
            print(stamp(), 'PASS', json.dumps(completed[-1]), flush=True)
        summary = {}
        for method in RUNS:
            item = {}
            for scenario in ('clean', 'pgd_joint'):
                group = [row for row in completed if row['method'] == method and row['scenario'] == scenario]
                means, confusions = {}, {}
                flips, agents, kl_sum = 0, 0, 0.
                for row in group:
                    result = json.loads((Path(row['output'])/'evaluation.json').read_text())
                    diag = json.loads((Path(row['output'])/'mechanisms.json').read_text())
                    flips += result['action_flips']; agents += result['agents']; kl_sum += result['q_softmax_kl_sum']
                    for name, metric in diag['means'].items():
                        total = means.setdefault(name, dict(sum=0., count=0))
                        total['sum'] += metric['sum']; total['count'] += metric['count']
                    for name, metric in diag['confusions'].items():
                        total = confusions.setdefault(name, {key:0 for key in ('tp', 'fp', 'fn', 'tn')})
                        for key in total: total[key] += metric[key]
                for count in confusions.values():
                    tp, fp, fn, tn = (count[key] for key in ('tp', 'fp', 'fn', 'tn'))
                    count.update(f1=None if tp+fn == 0 else 2*tp/max(2*tp+fp+fn, 1),
                                 precision=None if tp+fp == 0 else tp/(tp+fp),
                                 recall=None if tp+fn == 0 else tp/(tp+fn), count=tp+fp+fn+tn)
                item[scenario] = dict(mean=statistics.mean(row['win_rate'] for row in group),
                    eval_seed_sd=statistics.stdev(row['win_rate'] for row in group),
                    wins=sum(row['wins'] for row in group), episodes=EPISODES*len(group),
                    per_seed={str(row['seed']):row['win_rate'] for row in group},
                    action_flip_rate=flips/max(agents, 1), q_softmax_kl=kl_sum/max(agents, 1),
                    means={name:dict(row, mean=row['sum']/row['count']) for name,row in means.items()}, confusions=confusions)
            item['seen_random_joint'] = {key:prior['methods'][method]['base'][key]
                                        for key in ('mean', 'eval_seed_sd', 'wins', 'episodes', 'per_seed')}
            for scenario in ('seen_random_joint', 'pgd_joint'):
                delta = [item[scenario]['per_seed'][str(seed)]-item['clean']['per_seed'][str(seed)] for seed in SEEDS]
                item[scenario]['change_vs_clean'] = dict(mean=statistics.mean(delta), eval_seed_sd=statistics.stdev(delta))
            summary[method] = item
        unchanged()
        write(OUTPUT/'summary.json', dict(status='COMPLETE', methods=summary, jobs=completed,
              random_reference=str(RANDOM), single_training_seed=True, eval_seed_sd_ddof=1,
              pgd_steps=5, restarts=1, epsilon=.8, scale=1., gradient_mode='complete'))
        state('complete', 'COMPLETE')
        (OUTPUT/'COMPLETE').write_text(stamp()+'\n')
        print(stamp(), 'COMPLETE; NO TRAINING OR FURTHER EXPERIMENTS', flush=True)
    except BaseException as error:
        traceback.print_exc()
        state('failure', 'FAILED', error=repr(error))
        (OUTPUT/'FAILED').write_text(repr(error)+'\n')
        raise


if __name__ == '__main__': main()
