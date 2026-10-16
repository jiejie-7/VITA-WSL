"""Six serial PGD runs with post-action probes and strict trajectory parity."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback
import run_frozen_interface_pgd_pair_wsl as common

ROOT, SEEDS = common.ROOT, common.SEEDS
REFERENCE = common.OUTPUT
OUTPUT = Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/interface_v2_pgd5_kv_probes_3x64_20261014')
common.common.TOOLS += ('tools/frozen_kv_probes.py', 'tools/evaluate_frozen_kv_probes.py',
                       'tools/test_frozen_kv_probes.py', 'tools/run_frozen_kv_probes_wsl.py')
write, stamp, fingerprints = common.write, common.stamp, common.fingerprints


def main():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):raise FileExistsError('Refusing restart or overwrite')
    if not (REFERENCE/'COMPLETE').is_file():raise AssertionError('PGD reference incomplete')
    if subprocess.run(['pgrep', '-x', 'SC2_x64'], stdout=subprocess.DEVNULL).returncode == 0:raise AssertionError('SC2 busy')
    if subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip() != 'vita/source-conditioned-recovery':raise AssertionError('Wrong branch')
    source = fingerprints()
    ref_source = json.loads((REFERENCE/'provenance/source_hashes.json').read_text())
    for name,value in ref_source.items():
        if source[name] != value:raise AssertionError('Reference source changed: '+name)
    hashes = json.loads((REFERENCE/'provenance/checkpoint_hashes.json').read_text())
    OUTPUT.mkdir(parents=True, exist_ok=False)
    lock = (OUTPUT/'run.lock').open('a');fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1', VITA_DIAG_GRADIENT='complete', VITA_DIAG_RESTARTS='1')
    audit = OUTPUT/'provenance';audit.mkdir()
    write(audit/'source_hashes.json', source);write(audit/'checkpoint_hashes.json', hashes)
    (audit/'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short', '--branch'], cwd=ROOT))
    (audit/'dirty.patch').write_bytes(subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=ROOT))
    with tarfile.open(audit/'diagnostic_source.tar.gz', 'x:gz') as archive:
        for name in source:archive.add(ROOT/name, arcname=name)
    jobs = [dict(method=method, seed=seed) for seed in SEEDS for method in common.RUNS]
    write(audit/'plan.json', dict(jobs=jobs, episodes=64, scenario='pgd_joint', epsilon=.8, scale=1., steps=5,
          restarts=1, gradient_mode='complete', step_size=.5, no_training=True, oracle_policy=False,
          probes='Single-edge node/drop/content K, V, KV and simultaneous damaged-edge K/V/KV',
          exact_executed_trajectory_reference=str(REFERENCE)))
    completed=[]

    def unchanged():
        if source != fingerprints():raise AssertionError('Source changed')
        for items in hashes.values():
            for name,value in items.items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest() != value:raise AssertionError('Checkpoint changed')

    def state(status, **kwargs):
        write(OUTPUT/'state.json', dict(status=status, utc=stamp(), completed_jobs=completed, **kwargs))

    try:
        unchanged();state('RUNNING', phase='cpu_tests')
        with (audit/'cpu_tests.log').open('x') as stream:
            subprocess.run(['env', 'CUDA_VISIBLE_DEVICES=', sys.executable, '-W', 'ignore::UserWarning',
                            str(ROOT/'tools/test_frozen_kv_probes.py')], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        for index, job in enumerate(jobs):
            reference=REFERENCE/job['method']/'pgd_joint'/('seed'+str(job['seed']))
            values=json.loads((reference/'effective_config.json').read_text())
            values={key:value for key,value in values.items() if key not in common.common.RUNTIME}
            destination=OUTPUT/job['method']/('seed'+str(job['seed']))
            command=[sys.executable, '-u', '-W', 'ignore::UserWarning', str(ROOT/'tools/evaluate_frozen_kv_probes.py'),
                     '--method', 'vita_qmix', '--map', '1o_2r_vs_4r', '--output', str(destination), '--overrides', json.dumps(values)]
            write(audit/('job'+str(index)+'.json'), dict(job=job, command=command))
            state('RUNNING', phase='evaluation', current_job=job, job_index=index, total_jobs=len(jobs))
            print(stamp(), 'START', json.dumps(job), flush=True)
            with (audit/('job'+str(index)+'.stdout')).open('x') as stream:
                subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
            unchanged()
            result=json.loads((destination/'evaluation.json').read_text())
            expected=json.loads((reference/'evaluation.json').read_text())
            probes=json.loads((destination/'kv_probes.json').read_text())
            if not (destination/'COMPLETE').exists() or (destination/'FAILED').exists():raise AssertionError('Evaluation incomplete')
            for key in ('win_rate', 'episodes', 'epsilon', 'scale', 'pgd_steps', 'trajectory_hashes', 'valid_edges',
                        'node_edges', 'drop_edges', 'corrupt_edges', 'action_flips', 'agents', 'q_softmax_kl_sum', 'worker_environment_seeds'):
                if result[key] != expected[key]:raise AssertionError('Executed PGD trajectory changed: '+key)
            if not probes['weights_unchanged'] or not probes['probes_did_not_mutate_history_or_rng'] or probes['oracle_used_by_episode_policy']:
                raise AssertionError('Side-probe isolation failed')
            if any(row['count']<=0 for row in probes['action_probes'].values()):raise AssertionError('Empty probe cohort')
            write(destination/'validation.json', dict(status='PASS', exact_base_trajectory_parity=True, reference=str(reference), **job))
            completed.append(dict(**job, win_rate=result['win_rate'], episodes=result['episodes'], output=str(destination)))
            print(stamp(), 'PASS', json.dumps(completed[-1]), flush=True)
        summary={}
        for method in common.RUNS:
            rows, means={},{}
            for job in completed:
                if job['method']!=method:continue
                report=json.loads((Path(job['output'])/'kv_probes.json').read_text())
                for name,value in report['action_probes'].items():
                    total=rows.setdefault(name, {key:0 for key in ('count', 'flips', 'reference_q_gap_sum', 'kl_sum', 'corrected_base', 'newly_wrong_vs_base')})
                    for key in total:total[key]+=value[key]
                for name,value in report['means'].items():
                    total=means.setdefault(name, dict(sum=0., count=0));total['sum']+=value['sum'];total['count']+=value['count']
            summary[method]=dict(action_probes={name:dict(row, flip_rate=row['flips']/row['count'],
                net_correction_rate=(row['corrected_base']-row['newly_wrong_vs_base'])/row['count'],
                reference_q_gap=row['reference_q_gap_sum']/row['count'], q_softmax_kl=row['kl_sum']/row['count']) for name,row in rows.items()},
                means={name:dict(row, mean=row['sum']/row['count']) for name,row in means.items()})
        unchanged()
        write(OUTPUT/'summary.json', dict(status='COMPLETE', methods=summary, jobs=completed, single_training_seed=True,
              all_jobs_exact_base_trajectory_parity=True, reference=str(REFERENCE), oracle_policy=False,
              action_probes_are_not_episode_win_rates=True))
        state('COMPLETE', phase='complete');(OUTPUT/'COMPLETE').write_text(stamp()+'\n')
        print(stamp(), 'COMPLETE; NO NEW TRAINING', flush=True)
    except BaseException as error:
        traceback.print_exc();state('FAILED', error=repr(error));(OUTPUT/'FAILED').write_text(repr(error)+'\n');raise


if __name__=='__main__':main()
