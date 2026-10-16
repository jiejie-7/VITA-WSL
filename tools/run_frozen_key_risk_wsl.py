"""One preregistered risk-cap policy, serial frozen evaluation, no training."""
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
import run_frozen_interface_pgd_pair_wsl as common

ROOT,SEEDS=common.ROOT,common.SEEDS
BASELINE=common.OUTPUT
RANDOM=common.RANDOM
OUTPUT=Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/interface_v2_key_node_odds_cap_3x64_20261014')
common.common.TOOLS+=('tools/frozen_key_risk_policy.py','tools/evaluate_frozen_key_risk.py',
                      'tools/test_frozen_key_risk.py','tools/run_frozen_key_risk_wsl.py')
write,stamp,fingerprints=common.write,common.stamp,common.fingerprints


def main():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):raise FileExistsError('Refusing overwrite/restart')
    if subprocess.run(['pgrep','-x','SC2_x64'],stdout=subprocess.DEVNULL).returncode==0:raise AssertionError('SC2 busy')
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()!='vita/source-conditioned-recovery':raise AssertionError('Wrong branch')
    if not (BASELINE/'COMPLETE').exists() or not (RANDOM/'COMPLETE').exists():raise AssertionError('Reference incomplete')
    source=fingerprints()
    for name,value in json.loads((BASELINE/'provenance/source_hashes.json').read_text()).items():
        if source[name]!=value:raise AssertionError('Training/reference source changed: '+name)
    hashes=json.loads((BASELINE/'provenance/checkpoint_hashes.json').read_text())
    baseline=json.loads((BASELINE/'summary.json').read_text())
    OUTPUT.mkdir(parents=True,exist_ok=False)
    lock=(OUTPUT/'run.lock').open('a');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1',VITA_DIAG_GRADIENT='complete',VITA_DIAG_RESTARTS='1')
    audit=OUTPUT/'provenance';audit.mkdir()
    write(audit/'source_hashes.json',source);write(audit/'checkpoint_hashes.json',hashes)
    write(audit/'baseline.json',dict(path=str(BASELINE),random_path=str(RANDOM),methods=baseline['methods']))
    (audit/'git_status.txt').write_bytes(subprocess.check_output(['git','status','--short','--branch'],cwd=ROOT))
    (audit/'dirty.patch').write_bytes(subprocess.check_output(['git','diff','--binary','HEAD'],cwd=ROOT))
    with tarfile.open(audit/'frozen_source.tar.gz','x:gz') as archive:
        for name in source:archive.add(ROOT/name,arcname=name)
    jobs=[dict(policy='none',scenario='pgd_joint',seed=1101)]
    jobs += [dict(policy='node_odds_cap',scenario=scenario,seed=seed) for seed in SEEDS for scenario in ('clean','seen_random_joint','pgd_joint')]
    write(audit/'plan.json',dict(jobs=jobs,episodes=64,no_training=True,policy='node_odds_cap',single_training_seed=True,
          formula='cap relative to local logit using clipped predicted node-safe odds; no tuned gain/threshold',
          epsilon=.8,scale=1.,node=.30,drop=.15,content=.15,pgd_steps=5,pgd_step_size=.5,restarts=1,gradient='complete',
          control='Disabled adapter PGD seed1101 must exactly reproduce prior full trajectory and counts',
          unchanged='Recovery, Value gate, trained weights, hyperparameters and attack sampler',
          adaptive='PGD is regenerated for each modified policy step; no cached old-model directions'))
    completed=[]

    def state(status,**extra):write(OUTPUT/'state.json',dict(status=status,utc=stamp(),completed_jobs=completed,**extra))

    def unchanged():
        if fingerprints()!=source:raise AssertionError('Source changed during evaluation')
        for items in hashes.values():
            for name,value in items.items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=value:raise AssertionError('Weight changed')

    try:
        unchanged();state('RUNNING',phase='cpu_tests')
        with (audit/'cpu_tests.log').open('x') as stream:
            subprocess.run(['env','CUDA_VISIBLE_DEVICES=',sys.executable,'-W','ignore::UserWarning',str(ROOT/'tools/test_frozen_key_risk.py')],
                           cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
        for index,job in enumerate(jobs):
            scenario=job['scenario'];seed=job['seed']
            reference=(RANDOM/'interface/base'/('seed'+str(seed)) if scenario=='seen_random_joint'
                       else BASELINE/'interface'/scenario/('seed'+str(seed)))
            values=json.loads((reference/'effective_config.json').read_text())
            values={key:value for key,value in values.items() if key not in common.common.RUNTIME}
            values.update(eval_scenario=scenario,pgd_steps=5,pgd_step_size=.5)
            destination=OUTPUT/job['policy']/scenario/('seed'+str(seed))
            command=[sys.executable,'-u','-W','ignore::UserWarning',str(ROOT/'tools/evaluate_frozen_key_risk.py'),
                     '--method','vita_qmix','--map','1o_2r_vs_4r','--output',str(destination),'--overrides',json.dumps(values)]
            write(audit/('job'+str(index)+'.json'),dict(job=job,command=command,environment=dict(VITA_KEY_POLICY=job['policy'])))
            state('RUNNING',phase='evaluation',current_job=job,job_index=index,total_jobs=len(jobs))
            print(stamp(),'START',json.dumps(job),flush=True)
            with (audit/('job'+str(index)+'.stdout')).open('x') as stream:
                subprocess.run(command,cwd=ROOT,env=dict(os.environ,VITA_KEY_POLICY=job['policy']),stdout=stream,stderr=subprocess.STDOUT,check=True)
            unchanged()
            if not (destination/'COMPLETE').exists() or (destination/'FAILED').exists():raise AssertionError('Evaluation incomplete')
            result=json.loads((destination/'evaluation.json').read_text())
            diag=json.loads((destination/'mechanisms.json').read_text())
            routing=json.loads((destination/'key_routing.json').read_text())
            expected=json.loads((reference/'evaluation.json').read_text())
            if result['scenario']!=scenario or result['episodes']!=64 or result['unique_trajectories']!=64 or not result['isolated_evaluation_environment']:
                raise AssertionError('Wrong evaluation scope')
            if result['worker_environment_seeds']!=[1000000000+seed+i for i in range(8)]:raise AssertionError('Wrong worker seeds')
            if not diag['weights_unchanged'] or diag['labels_used_by_execution'] or routing['policy']!=job['policy']:raise AssertionError('Frozen/label boundary failure')
            attack_counts=[result[key] for key in ('node_edges','drop_edges','corrupt_edges')]
            if scenario=='clean':
                if any(attack_counts) or result['epsilon']!=0 or result['scale']!=0:raise AssertionError('Clean attacked')
            else:
                if any(x<=0 for x in attack_counts) or (result['epsilon'],result['scale'])!=(.8,1.):raise AssertionError('Wrong attack budget')
            if any(not math.isfinite(row['mean']) for row in diag['means'].values()):raise AssertionError('Nonfinite mechanism')
            if job['policy']=='none':
                for key in ('win_rate','trajectory_hashes','action_flips','agents','q_softmax_kl_sum','node_edges','drop_edges','corrupt_edges'):
                    if result[key]!=expected[key]:raise AssertionError('Control failed exact parity: '+key)
            if scenario=='pgd_joint':
                if result['pgd_steps']!=5 or routing['pgd_gradient_mode']!='complete':raise AssertionError('Weakened PGD')
                for name in ('budget.node_chord','budget.link_chord'):
                    if abs(diag['means'][name]['mean']-.8)>2e-4:raise AssertionError('Wrong actual chord')
            write(destination/'validation.json',dict(status='PASS',reference=str(reference),**job))
            completed.append(dict(**job,win_rate=result['win_rate'],episodes=64,output=str(destination)))
            print(stamp(),'PASS',json.dumps(completed[-1]),flush=True)
        summary={}
        for scenario in ('clean','seen_random_joint','pgd_joint'):
            group=[row for row in completed if row['policy']=='node_odds_cap' and row['scenario']==scenario]
            base=baseline['methods']['interface'][scenario]
            means={};counts={};flips=agents=kl=0.
            for job in group:
                d=Path(job['output']);e=json.loads((d/'evaluation.json').read_text());m=json.loads((d/'mechanisms.json').read_text())
                flips+=e['action_flips'];agents+=e['agents'];kl+=e['q_softmax_kl_sum']
                for name,row in m['means'].items():
                    total=means.setdefault(name,dict(sum=0.,count=0));total['sum']+=row['sum'];total['count']+=row['count']
                for name,row in m['confusions'].items():
                    total=counts.setdefault(name,{key:0 for key in ('tp','fp','fn','tn')})
                    for key in total:total[key]+=row[key]
            for row in counts.values():row['f1']=None if row['tp']+row['fn']==0 else 2*row['tp']/max(2*row['tp']+row['fp']+row['fn'],1)
            per_seed={str(row['seed']):row['win_rate'] for row in group}
            deltas=[per_seed[str(seed)]-base['per_seed'][str(seed)] for seed in SEEDS]
            summary[scenario]=dict(mean=statistics.mean(per_seed.values()),eval_seed_sd=statistics.stdev(per_seed.values()),per_seed=per_seed,
                episodes=192,wins=sum(round(row['win_rate']*64) for row in group),
                change_vs_interface=dict(mean=statistics.mean(deltas),eval_seed_sd=statistics.stdev(deltas)),
                baseline_interface={key:base[key] for key in ('mean','eval_seed_sd','per_seed')},
                action_flip_rate=flips/max(agents,1),q_softmax_kl=kl/max(agents,1),confusions=counts,
                means={name:dict(row,mean=row['sum']/row['count']) for name,row in means.items()})
        for scenario in ('seen_random_joint','pgd_joint'):
            deltas=[summary[scenario]['per_seed'][str(seed)]-summary['clean']['per_seed'][str(seed)] for seed in SEEDS]
            summary[scenario]['change_vs_clean']=dict(mean=statistics.mean(deltas),eval_seed_sd=statistics.stdev(deltas))
        unchanged()
        write(OUTPUT/'summary.json',dict(status='COMPLETE',policy='node_odds_cap',scenarios=summary,jobs=completed,
              single_training_seed=True,eval_seed_sd_ddof=1,no_training=True,control_exact_parity=True,
              limitations='Post-training policy intervention, one map/seed; not a retrained final method or certified worst-case robustness'))
        state('COMPLETE',phase='complete');(OUTPUT/'COMPLETE').write_text(stamp()+'\n')
        print(stamp(),'COMPLETE; NO TRAINING STARTED',flush=True)
    except BaseException as error:
        traceback.print_exc();state('FAILED',error=repr(error));(OUTPUT/'FAILED').write_text(repr(error)+'\n');raise


if __name__=='__main__':main()
