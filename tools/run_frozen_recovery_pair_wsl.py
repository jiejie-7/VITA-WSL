"""Serial frozen recovery diagnosis; no training, oracle policy, or auto retries."""
from datetime import datetime, timezone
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

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/interface_v2_recovery_interventions_3x64_20261014')
RUNS = {
    'full': Path('/home/jiejie/VITA/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_random_only_mixed_gate40_80_1m_20261009/seed1'),
    'interface': Path('/home/jiejie/VITA/paper-runs/development/1o_2r_vs_4r/VITA_QMIX_ATT/recovery_interface_v2_20261014/interface_only/seed1'),
}
SEEDS = (1101, 2101, 3101)
EPISODES = 64
TOOLS = ('tools/frozen_recovery_interventions_v2.py', 'tools/evaluate_frozen_recovery_v2.py',
         'tools/test_frozen_recovery_v2.py', 'tools/run_frozen_recovery_pair_wsl.py',
         'tools/run_vita_qmix.py', 'tools/frozen_causal_interventions.py')
RUNTIME = {'environment_info', 'environment_worker_seeds', 'communication_architecture',
           'n_agents', 'n_actions', 'state_shape', 'obs_shape', 'device'}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def fingerprints():
    paths = set(ROOT/name for name in TOOLS)
    for directory in ('src/vita_qmix', 'src/vita', 'src/robust_comm_attack', 'configs/vita_qmix'):
        paths.update(path for path in (ROOT/directory).rglob('*')
                     if path.is_file() and path.suffix in ('.py', '.json', '.yaml')
                     and '__pycache__' not in path.parts and not path.name.startswith('._'))
    return {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def main():
    if OUTPUT.exists() and any((OUTPUT/name).exists() for name in ('state.json', 'provenance', 'summary.json')):
        raise FileExistsError('Refusing to restart or overwrite this diagnosis')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT/'run.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if subprocess.run(['pgrep','-x','SC2_x64'],stdout=subprocess.DEVNULL).returncode == 0:
        raise AssertionError('SC2 is already running')
    branch = subprocess.check_output(['git','-C',str(ROOT),'branch','--show-current'],text=True).strip()
    if branch != 'vita/source-conditioned-recovery':
        raise AssertionError('Wrong WSL checkout')
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    configs, checkpoints, checkpoint_hashes = {}, {}, {}
    for name, run in RUNS.items():
        if not (run/'COMPLETE').is_file():
            raise AssertionError('Incomplete training reference: '+name)
        config = json.loads((run/'effective_config.json').read_text())
        for key,value in dict(t_max=1000000,seed=1,comm_backbone='native_qmix_att',
                              attack_scenario='mixed',eval_scenario='seen_random_joint',
                              batch_size_run=8,eval_epsilon=.8,eval_scale=1.).items():
            if config[key] != value: raise AssertionError(name+': '+key)
        if any(config.get(key,False) for key in ('source_recovery','decision_quality','residual_trust')):
            raise AssertionError('Wrong candidate flags')
        checkpoint = Path((run/'FINAL_CHECKPOINT').read_text().strip())
        state = json.loads((checkpoint/'training_state.json').read_text())
        if state['t_env'] < 1000000: raise AssertionError('Not the final 1M checkpoint')
        files = [checkpoint/file for file in ('agent.th','target_agent.th','mixer.th','target_mixer.th','opt.th','training_state.json')]
        checkpoint_hashes[name] = {str(file):hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
        configs[name] = {key:copy.deepcopy(value) for key,value in config.items() if key not in RUNTIME}
        checkpoints[name] = str(checkpoint)
    for key,value in configs['full'].items():
        if key not in ('recovery_interface',) and configs['interface'].get(key)!=value:
            raise AssertionError('Matched training configs differ: '+key)
    reference = json.loads((RUNS['interface'].parent/'preflight/source_hashes.json').read_text())
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected for name,expected in reference.items()):
        raise AssertionError('Training source changed after the completed interface trial')
    source = fingerprints()
    audit = OUTPUT/'provenance'
    audit.mkdir(exist_ok=False)
    write(audit/'source_hashes.json',source)
    write(audit/'checkpoint_hashes.json',checkpoint_hashes)
    (audit/'dirty.patch').write_bytes(subprocess.check_output(['git','diff','--binary','HEAD'],cwd=ROOT))
    (audit/'git_status.txt').write_bytes(subprocess.check_output(['git','status','--short','--branch'],cwd=ROOT))
    with tarfile.open(audit/'diagnostic_source.tar.gz','x:gz') as archive:
        for file in source: archive.add(ROOT/file,arcname=file)
    jobs = [dict(method=method,seed=seed,mode=mode) for seed in SEEDS for method in RUNS
            for mode in ('base','no_recovery')]
    write(audit/'plan.json',dict(jobs=jobs,episodes=EPISODES,scenario='seen_random_joint',epsilon=.8,
                                scale=1.,no_training=True,checkpoints=checkpoints,
                                selected_episode_modes_use_oracle=False,single_training_seed=True,
                                action_probes_are_same_state=True,
                                episode_pairing='Evaluation seed and initial worker seeds only; policy trajectories/reset/attack-event schedules can diverge.'))
    completed=[]

    def unchanged():
        if source != fingerprints(): raise AssertionError('Diagnostic/training source changed')
        for hashes in checkpoint_hashes.values():
            if any(hashlib.sha256(Path(file).read_bytes()).hexdigest()!=value for file,value in hashes.items()):
                raise AssertionError('Frozen checkpoint changed')

    def state(phase,status,**extra):
        write(OUTPUT/'state.json',dict(phase=phase,status=status,utc=stamp(),completed_jobs=completed,**extra))

    def validate(destination, job):
        if not (destination/'COMPLETE').is_file() or (destination/'FAILED').exists():
            raise AssertionError('Evaluation incomplete')
        result=json.loads((destination/'evaluation.json').read_text())
        diagnostics=json.loads((destination/'recovery_interventions.json').read_text())
        if (result['scenario'],result['episodes'],result['epsilon'],result['scale'])!=('seen_random_joint',EPISODES,.8,1.):
            raise AssertionError('Changed scenario or budget')
        if not result['isolated_evaluation_environment'] or len(result['trajectory_hashes'])!=EPISODES:
            raise AssertionError('Independent episode records missing')
        if result['worker_environment_seeds'] != [1000000000+job['seed']+i for i in range(8)]:
            raise AssertionError('Wrong evaluation worker seeds')
        if any(result[key]<=0 for key in ('node_edges','drop_edges','corrupt_edges')):
            raise AssertionError('Attacks missing')
        if not diagnostics['weights_unchanged'] or diagnostics['oracle_information_used_by_episode_policy']:
            raise AssertionError('Weights or execution-label boundary violated')
        for row in diagnostics['means'].values():
            if not math.isfinite(row['mean']): raise AssertionError('Nonfinite diagnostics')
        write(destination/'validation.json',dict(status='PASS',weights_unchanged=True,
                                               checkpoint=checkpoints[job['method']],**job))
        return dict(**job,win_rate=result['win_rate'],episodes=result['episodes'],
                    wins=round(result['win_rate']*result['episodes']),output=str(destination))

    try:
        state('cpu_tests','RUNNING')
        with (audit/'cpu_tests.log').open('x') as stream:
            subprocess.run(['env','CUDA_VISIBLE_DEVICES=',sys.executable,'-W','ignore::UserWarning',
                            str(ROOT/'tools/test_frozen_recovery_v2.py')],cwd=ROOT,stdout=stream,
                           stderr=subprocess.STDOUT,check=True)
        unchanged()
        for index,job in enumerate(jobs):
            destination=OUTPUT/job['method']/job['mode']/('seed'+str(job['seed']))
            values=dict(configs[job['method']],evaluate=True,seed=job['seed'],test_nepisode=EPISODES,
                        checkpoint_path=checkpoints[job['method']])
            command=[sys.executable,'-u','-W','ignore::UserWarning',str(ROOT/'tools/evaluate_frozen_recovery_v2.py'),
                     '--method','vita_qmix','--map','1o_2r_vs_4r','--output',str(destination),
                     '--overrides',json.dumps(values)]
            write(audit/('job'+str(index)+'.json'),dict(job=job,command=command,
                 environment=dict(VITA_RECOVERY_INTERVENTION=job['mode'],VITA_RECOVERY_PROBES='1' if job['mode']=='base' else '0')))
            state('evaluation','RUNNING',current_job=job,job_index=index,total_jobs=len(jobs))
            print(stamp(),'START',json.dumps(job),flush=True)
            env=dict(os.environ,VITA_RECOVERY_INTERVENTION=job['mode'],VITA_RECOVERY_PROBES='1' if job['mode']=='base' else '0')
            with (audit/('job'+str(index)+'.stdout')).open('x') as stream:
                subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
            unchanged()
            completed.append(validate(destination,job))
            state('evaluation','RUNNING',current_job=None,job_index=index,total_jobs=len(jobs))
            print(stamp(),'PASS',json.dumps(completed[-1]),flush=True)
        summary={}
        for method in RUNS:
            groups={mode:[job for job in completed if job['method']==method and job['mode']==mode]
                    for mode in ('base','no_recovery')}
            summary[method]={mode:dict(mean=statistics.mean(job['win_rate'] for job in group),
                                     eval_seed_sd=statistics.stdev(job['win_rate'] for job in group),
                                     wins=sum(job['wins'] for job in group),episodes=EPISODES*len(group),
                                     per_seed={str(job['seed']):job['win_rate'] for job in group})
                             for mode,group in groups.items()}
            delta=[summary[method]['base']['per_seed'][str(seed)]-summary[method]['no_recovery']['per_seed'][str(seed)] for seed in SEEDS]
            summary[method]['recovery_effect']=dict(mean=statistics.mean(delta),eval_seed_sd=statistics.stdev(delta))
            totals={};means={};probes={}
            for job in groups['base']:
                data=json.loads((Path(job['output'])/'recovery_interventions.json').read_text())
                for key,value in data['recovery_decision_pairs'].items():totals[key]=totals.get(key,0)+value
                for key,row in data['means'].items():
                    target=means.setdefault(key,dict(sum=0.,count=0));target['sum']+=row['sum'];target['count']+=row['count']
                for mode,row in data['action_probes'].items():
                    target=probes.setdefault(mode,{key:0 for key in ('count','flips','corrected_base','newly_wrong_vs_base')})
                    for key in target:target[key]+=row[key]
            summary[method].update(recovery_decision_pairs=totals,
                means={key:dict(row,mean=row['sum']/row['count']) for key,row in means.items()},
                same_state_action_probes={mode:dict(row,flip_rate=row['flips']/max(row['count'],1)) for mode,row in probes.items()})
        write(OUTPUT/'summary.json',dict(status='COMPLETE',methods=summary,jobs=completed,
                                        single_training_seed=True,eval_seed_sd_ddof=1,
                                        scenario='seen_random_joint',clean_episode_evaluation_done=False,
                                        pgd_evaluation_done=False))
        unchanged()
        state('complete','COMPLETE')
        (OUTPUT/'COMPLETE').write_text(stamp()+'\n')
        print(stamp(),'COMPLETE; NO FURTHER EXPERIMENTS',flush=True)
    except BaseException as error:
        traceback.print_exc()
        state('failure','FAILED',error=repr(error))
        (OUTPUT/'FAILED').write_text(repr(error)+'\n')
        raise


if __name__=='__main__':
    main()
