"""Serial existing-checkpoint diagnosis: attack audit, baselines, node/link split."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
BASELINE_ROOT=Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/native_pressure_3x64_20261007_2335/_audit/code/qmix_att')
OLD=Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/ablation_node_pgd_3x64_20261012')
OUT=Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/pgd_three_checks_3x64_20261012')
TRAIN=Path('/home/jiejie/VITA/paper-runs/main/1o_2r_vs_4r')
ABLATIONS=Path('/home/jiejie/VITA/paper-runs/ablations/1o_2r_vs_4r/VITA_QMIX_ATT')
MODELS=dict(Full=TRAIN/'VITA_QMIX_ATT/native_backbone_random_only_mixed_gate40_80_1m_20261009/seed1',
            QMIX_ATT=TRAIN/'QMIX_ATT/native_random_only_mixed_1m_20261005/seed1',
            wo_recovery=ABLATIONS/'wo_message_recovery_random_gate40_80_1m_20261011/seed1')
SEEDS=(1101,1102,1103)
JOBS=[('Full','joint_stock20','pgd_joint','stock',20,3),
      ('Full','joint_complete20','pgd_joint','complete',20,3),
      ('Full','seen_random_joint','seen_random_joint','stock',5,1)]
for model in ('QMIX_ATT','wo_recovery'):
    JOBS.extend([(model,'clean','clean','stock',5,1),
                 (model,'seen_random_joint','seen_random_joint','stock',5,1),
                 (model,'joint_complete20','pgd_joint','complete',20,3)])
JOBS.extend([('Full','node_complete20','pgd_joint','complete',20,3),
             ('Full','link_complete20','pgd_joint','complete',20,3)])
completed=[]
owns_output=False

def write(name,data):
    path=OUT/name
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)

def state(status,**kwargs):
    write('state.json',dict(status=status,completed_jobs=completed,**kwargs))

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def hash_sources():
    paths=[p for base in (ROOT,BASELINE_ROOT) for folder in ('src/vita_qmix','src/vita/components','src/robust_comm_attack')
           for p in (base/folder).rglob('*.py') if not p.name.startswith('._')]
    paths.extend(ROOT/'tools'/name for name in ('frozen_pgd_diagnostics.py','evaluate_frozen_pgd_diagnostics.py',
                                              'evaluate_vita_qmix_mechanisms.py','run_frozen_pgd_three_checks.py'))
    return {str(p):digest(p) for p in paths}

def intact():
    assert hash_sources()==source_hashes,'Frozen source changed'
    assert all(digest(Path(p))==h for p,h in checkpoint_hashes.items()),'Checkpoint changed'

def checkpoint(model):
    root=MODELS[model]
    marker=root/('WSL_FINAL_CHECKPOINT' if model=='QMIX_ATT' else 'FINAL_CHECKPOINT')
    path=Path(marker.read_text().strip())
    assert path.is_dir(),path
    return path

def config(job,seed,episodes):
    model,case,scenario,gradient,steps,restarts=job
    original=json.loads((MODELS[model]/'effective_config.json').read_text())
    fields={'environment_info','environment_worker_seeds','communication_architecture',
            'n_agents','n_actions','state_shape','obs_shape','device'}
    cfg={k:copy.deepcopy(v) for k,v in original.items() if k not in fields}
    cfg.update(evaluate=True,checkpoint_path=str(checkpoint(model)),seed=seed,test_nepisode=episodes,
               eval_scenario=scenario,eval_epsilon=.8,eval_scale=1.,pgd_steps=steps,pgd_step_size=.5)
    if case=='node_complete20':
        cfg['reference']['vita_edge_attack_drop_budget']=0.
        cfg['reference']['vita_edge_attack_perturb_budget']=0.
    if case=='link_complete20': cfg['reference']['vita_node_attack_budget']=0.
    return cfg

def run(job,seed,episodes,phase='formal'):
    intact()
    model,case,scenario,gradient,steps,restarts=job
    dest=OUT/phase/model/case/f'seed{seed}'
    dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists(),dest
    cfg=config(job,seed,episodes)
    env=dict(os.environ,VITA_DIAG_GRADIENT=gradient,VITA_DIAG_RESTARTS=str(restarts),
             VITA_DIAG_BASELINE_ROOT=str(BASELINE_ROOT),SC2PATH='/home/jiejie/StarCraftII',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    method='qmix_att' if model=='QMIX_ATT' else 'vita_qmix'
    command=[sys.executable,'-u','-W','ignore::UserWarning',str(ROOT/'tools/evaluate_frozen_pgd_diagnostics.py'),
             '--method',method,'--map','1o_2r_vs_4r','--output',str(dest),'--overrides',json.dumps(cfg)]
    (dest.parent/f'seed{seed}.command.json').write_text(json.dumps(dict(command=command,
        attack_environment={k:env[k] for k in ('VITA_DIAG_GRADIENT','VITA_DIAG_RESTARTS','VITA_DIAG_BASELINE_ROOT')}),indent=2))
    state(phase,model=model,case=case,seed=seed,output=str(dest))
    print(time.strftime('%Y-%m-%d %H:%M:%S'),'START',phase,model,case,seed,flush=True)
    started=time.monotonic()
    with (dest.parent/f'seed{seed}.stdout').open('x') as stream:
        subprocess.run(command,env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    intact()
    report=json.loads((dest/'evaluation.json').read_text())
    assert (dest/'COMPLETE').exists() and not (dest/'FAILED').exists()
    assert report['episodes']==episodes and report['isolated_evaluation_environment']
    assert report['worker_environment_seeds']==[1000000000+seed+i for i in range(8)]
    assert report['t_env']==json.loads((checkpoint(model)/'training_state.json').read_text())['t_env']
    assert len(report['trajectory_hashes'])==episodes and math.isfinite(report['win_rate'])
    if scenario=='clean': assert report['node_edges']==report['drop_edges']==report['corrupt_edges']==0
    else:
        assert report['epsilon']==.8 and report['scale']==1.
        assert (report['node_edges']==0 if case=='link_complete20' else report['node_edges']>0)
        assert (report['drop_edges']==report['corrupt_edges']==0 if case=='node_complete20'
                else report['drop_edges']>0 and report['corrupt_edges']>0)
    if scenario=='pgd_joint':
        audit=json.loads((dest/'pgd_audit.json').read_text())
        assert audit['steps']==steps and audit['restarts']==restarts and audit['gradient_mode']==gradient
        assert audit['audit']['exact_forward_parity'] and report['agents']>0
    print(time.strftime('%Y-%m-%d %H:%M:%S'),'PASS',report['win_rate'],round(time.monotonic()-started,1),'seconds',flush=True)
    return report

def aggregate():
    rows=[]
    for job in JOBS:
        model,case=job[:2]
        paths=[OUT/'formal'/model/case/f'seed{seed}' for seed in SEEDS]
        reports=[json.loads((p/'evaluation.json').read_text()) for p in paths]
        wins=[r['win_rate'] for r in reports]
        agents=sum(r['agents'] for r in reports)
        rows.append(dict(model=model,condition=case,mean=statistics.mean(wins),
            eval_seed_sample_std=statistics.stdev(wins),win_rates=wins,episodes=192,
            action_flip_rate=sum(r['action_flips'] for r in reports)/max(agents,1),
            q_softmax_kl=sum(r['q_softmax_kl_sum'] for r in reports)/max(agents,1),
            evaluation_paths=[str(p) for p in paths]))
    old=json.loads((OLD/'summary.json').read_text())
    write('summary.json',dict(status='COMPLETE',single_training_seed=True,evaluation_seeds=list(SEEDS),
        episodes_per_seed=64,conditions=rows,reference_full_clean=old['models']['Full']['clean'],
        reference_full_historical_pgd5=old['models']['Full']['pgd_joint'],
        caveat='More search maximizes a per-state margin proxy; does not guarantee monotonic episode win-rate or certify robustness.'))

def main():
    global owns_output,source_hashes,checkpoint_hashes
    if OUT.exists(): raise FileExistsError('Refuse overwrite or automatic restart')
    if subprocess.run(['pgrep','-f','SC2_x64'],stdout=subprocess.DEVNULL).returncode==0:
        raise AssertionError('SC2 already active; do not launch in parallel')
    OUT.mkdir(parents=True); owns_output=True
    source_hashes=hash_sources()
    checkpoint_hashes={str(p):digest(p) for model in MODELS for p in checkpoint(model).iterdir() if p.is_file()}
    write('source_hashes.json',source_hashes); write('checkpoint_hashes.json',checkpoint_hashes)
    write('plan.json',dict(jobs=JOBS,models={k:str(v) for k,v in MODELS.items()},seeds=list(SEEDS),
                           node_budget=.3,drop_budget=.15,content_budget=.15,epsilon=.8,scale=1.,
                           no_training=True,baseline_source_root=str(BASELINE_ROOT)))
    (OUT/'tracked_source.patch').write_bytes(subprocess.check_output(['git','-C',str(ROOT),'diff','--binary','HEAD']))
    setup=OUT/'setup'; setup.mkdir()
    for name in ('frozen_pgd_diagnostics.py','evaluate_frozen_pgd_diagnostics.py',
                 'test_frozen_pgd_diagnostics.py','run_frozen_pgd_three_checks.py'):
        (setup/name).write_bytes((ROOT/'tools'/name).read_bytes())
    pilot=[JOBS[0],JOBS[1],next(j for j in JOBS if j[0]=='QMIX_ATT' and j[1]=='joint_complete20'),
           next(j for j in JOBS if j[0]=='wo_recovery' and j[1]=='joint_complete20')]
    for job in pilot: run(job,1191,8,'preflight')
    (OUT/'PREFLIGHT_PASSED').write_text('Four real SC2 frozen preflights passed.\n')
    for job in JOBS:
        for seed in SEEDS:
            run(job,seed,64)
            completed.append(dict(model=job[0],case=job[1],seed=seed))
    aggregate()
    (OUT/'COMPLETE').write_text('All 33 formal frozen jobs passed.\n')
    state('COMPLETE')

if __name__=='__main__':
    try: main()
    except BaseException as error:
        traceback.print_exc()
        if owns_output:
            (OUT/'FAILED').write_text(repr(error)+'\n'); state('FAILED',error=repr(error))
        raise
