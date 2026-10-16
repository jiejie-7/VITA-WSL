"""New-seed pilot, then conditional extension; never launches training."""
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
import run_frozen_key_risk_wsl as common

ROOT=common.ROOT
OUTPUT=Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/strong_pgd20_r3_newseeds_20261014')
REFERENCE=common.OUTPUT
common.common.common.TOOLS+=('tools/evaluate_frozen_strong_pgd.py','tools/test_frozen_strong_pgd.py','tools/run_frozen_strong_pgd_wsl.py')
write,stamp,fingerprints=common.write,common.stamp,common.fingerprints
SEEDS=(4101,5101,6101)
VARIANTS=('full','interface','key_cap')


def main():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):raise FileExistsError('Refusing overwrite or retry')
    if not (REFERENCE/'COMPLETE').exists():raise AssertionError('Reference incomplete')
    if subprocess.run(['pgrep','-x','SC2_x64'],stdout=subprocess.DEVNULL).returncode==0:raise AssertionError('SC2 busy')
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()!='vita/source-conditioned-recovery':raise AssertionError('Wrong WSL branch')
    source=fingerprints()
    for name,value in json.loads((REFERENCE/'provenance/source_hashes.json').read_text()).items():
        if source[name]!=value:raise AssertionError('Source changed: '+name)
    hashes=json.loads((REFERENCE/'provenance/checkpoint_hashes.json').read_text())
    OUTPUT.mkdir(parents=True,exist_ok=False)
    lock=(OUTPUT/'run.lock').open('a');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1',VITA_DIAG_GRADIENT='complete',VITA_DIAG_RESTARTS='3')
    audit=OUTPUT/'provenance';audit.mkdir()
    write(audit/'source_hashes.json',source);write(audit/'checkpoint_hashes.json',hashes)
    (audit/'git_status.txt').write_bytes(subprocess.check_output(['git','status','--short','--branch'],cwd=ROOT))
    (audit/'dirty.patch').write_bytes(subprocess.check_output(['git','diff','--binary','HEAD'],cwd=ROOT))
    with tarfile.open(audit/'frozen_source.tar.gz','x:gz') as archive:
        for name in source:archive.add(ROOT/name,arcname=name)
    plan=dict(pilot_seed=4101,conditional_extension_seeds=[5101,6101],variants=list(VARIANTS),episodes_per_job=64,
              steps=20,restarts=3,step_size=.5,epsilon=.8,scale=1.,node=.3,drop=.15,content=.15,
              gradient='complete',no_training=True,
              gate='Exploratory triage only: extend when pilot key_cap wins exceed interface AND are not below old Full. A pilot is not significance or rejection proof.',
              search='Every state separately verifies extended best margin is not below five-step complete-gradient best margin.',
              budget='Per-stage norm-preserving spherical chord; not combined node+link L2 radius',
              stopping='No protocol tuning, no new module, no checkpoint selection, no automatic training')
    write(audit/'plan.json',plan)
    completed=[]

    def state(status,**extra):write(OUTPUT/'state.json',dict(status=status,utc=stamp(),completed_jobs=completed,**extra))

    def unchanged():
        if source!=fingerprints():raise AssertionError('Source changed')
        for group in hashes.values():
            for name,value in group.items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=value:raise AssertionError('Weight changed')

    def run_job(variant,seed):
        method='full' if variant=='full' else 'interface'
        previous=common.BASELINE/method/'pgd_joint/seed1101'
        values=json.loads((previous/'effective_config.json').read_text())
        values={key:value for key,value in values.items() if key not in common.common.common.RUNTIME}
        values.update(seed=seed,evaluate=True,test_nepisode=64,eval_scenario='pgd_joint',pgd_steps=20,pgd_step_size=.5)
        destination=OUTPUT/variant/('seed'+str(seed))
        job=dict(variant=variant,seed=seed)
        command=[sys.executable,'-u','-W','ignore::UserWarning',str(ROOT/'tools/evaluate_frozen_strong_pgd.py'),
                 '--method','vita_qmix','--map','1o_2r_vs_4r','--output',str(destination),'--overrides',json.dumps(values)]
        index=len(completed)
        write(audit/('job'+str(index)+'.json'),dict(job=job,command=command,environment=dict(VITA_STRONG_VARIANT=variant)))
        state('RUNNING',phase='pilot' if seed==SEEDS[0] else 'extension',current_job=job,job_index=index)
        print(stamp(),'START',json.dumps(job),flush=True)
        with (audit/('job'+str(index)+'.stdout')).open('x') as stream:
            subprocess.run(command,cwd=ROOT,env=dict(os.environ,VITA_STRONG_VARIANT=variant),stdout=stream,stderr=subprocess.STDOUT,check=True)
        unchanged()
        if not (destination/'COMPLETE').exists() or (destination/'FAILED').exists():raise AssertionError('Evaluation incomplete')
        result=json.loads((destination/'evaluation.json').read_text())
        diag=json.loads((destination/'mechanisms.json').read_text());attack=json.loads((destination/'strong_pgd_audit.json').read_text())
        if (result['scenario'],result['episodes'],result['epsilon'],result['scale'],result['pgd_steps'])!=('pgd_joint',64,.8,1.,20):raise AssertionError('Budget mismatch')
        if not result['isolated_evaluation_environment'] or result['unique_trajectories']!=64:raise AssertionError('Independent evaluation missing')
        if result['worker_environment_seeds']!=[1000000000+seed+i for i in range(8)]:raise AssertionError('Worker seed mismatch')
        if any(result[key]<=0 for key in ('node_edges','drop_edges','corrupt_edges','agents')):raise AssertionError('Attack inactive')
        if not diag['weights_unchanged'] or diag['labels_used_by_execution'] or not attack['no_oracle_policy']:raise AssertionError('Weight/label violation')
        if (attack['steps'],attack['restarts'],attack['gradient_mode'])!=(20,3,'complete'):raise AssertionError('Weakened attack')
        for name in ('budget.node_chord','budget.link_chord'):
            if abs(diag['means'][name]['mean']-.8)>2e-4:raise AssertionError('Actual chord mismatch')
        proof=attack['five_step_comparison']
        if proof['environment_states']<=0 or proof['minimum_margin_gain'] < -1e-6:raise AssertionError('Search proof failed')
        if any(not math.isfinite(row['mean']) for row in diag['means'].values()):raise AssertionError('Nonfinite mechanism')
        write(destination/'validation.json',dict(status='PASS',**job))
        item=dict(**job,win_rate=result['win_rate'],wins=round(result['win_rate']*64),episodes=64,elapsed=result['elapsed'],
                  action_flip_rate=result['action_flip_rate'],q_softmax_kl=result['q_softmax_kl'],output=str(destination))
        completed.append(item);print(stamp(),'PASS',json.dumps(item),flush=True)

    def summarize():
        methods={}
        for variant in VARIANTS:
            group=[row for row in completed if row['variant']==variant]
            methods[variant]=dict(mean=statistics.mean(row['win_rate'] for row in group),
                eval_seed_sd=statistics.stdev(row['win_rate'] for row in group) if len(group)>1 else None,
                episodes=sum(row['episodes'] for row in group),wins=sum(row['wins'] for row in group),
                per_seed={str(row['seed']):row['win_rate'] for row in group})
        return methods

    try:
        unchanged();state('RUNNING',phase='cpu_tests')
        with (audit/'cpu_tests.log').open('x') as stream:
            subprocess.run(['env','CUDA_VISIBLE_DEVICES=',sys.executable,'-W','ignore::UserWarning',str(ROOT/'tools/test_frozen_strong_pgd.py')],
                           cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        for variant in VARIANTS:run_job(variant,SEEDS[0])
        pilot=summarize()
        extend=pilot['key_cap']['wins']>pilot['interface']['wins'] and pilot['key_cap']['wins']>=pilot['full']['wins']
        write(OUTPUT/'pilot_summary.json',dict(methods=pilot,exploratory_extension_gate_passed=extend,
              single_training_seed=True,one_eval_seed=True,not_significance_test=True,no_training=True))
        state('RUNNING' if extend else 'COMPLETE',phase='pilot_complete',pilot_extension_gate_passed=extend)
        print(stamp(),'PILOT',json.dumps(dict(methods=pilot,extend=extend)),flush=True)
        if extend:
            for seed in SEEDS[1:]:
                for variant in VARIANTS:run_job(variant,seed)
        unchanged()
        write(OUTPUT/'summary.json',dict(status='COMPLETE',methods=summarize(),jobs=completed,
              pilot_extension_gate_passed=extend,multi_eval_seed_extension_completed=extend,
              single_training_seed=True,no_training=True,steps=20,restarts=3,epsilon=.8,scale=1.,
              next_action='Review full three-eval-seed results before deciding training' if extend else 'Pilot did not meet expansion gate; no retraining or automatic protocol changes'))
        state('COMPLETE',phase='complete');(OUTPUT/'COMPLETE').write_text(stamp()+'\n')
        print(stamp(),'COMPLETE; NO TRAINING STARTED',flush=True)
    except BaseException as error:
        traceback.print_exc();state('FAILED',error=repr(error));(OUTPUT/'FAILED').write_text(repr(error)+'\n');raise


if __name__=='__main__':main()
