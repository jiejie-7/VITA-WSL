"""Fail-closed serial causal diagnostics; no training and no source changes."""
import copy
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
TRAIN = Path('/home/jiejie/VITA/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_random_only_mixed_gate40_80_1m_20261009/seed1')
OUT = Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/causal_interventions_3x64_20261012')
CHECKPOINT = Path((TRAIN/'FINAL_CHECKPOINT').read_text().strip())
SEEDS = (12101, 13101, 14101)
MODES = ('base','oracle_risk','oracle_isolate','oracle_node_restore','raw_kv_fixed_gate','clean_kv_fixed_gate','clean_transport')
JOBS = [('clean','base',False),('seen_random_joint','base',True)] + [('pgd_joint',m,m=='base') for m in MODES]
completed = []
owned = False


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def state(status, **fields):
    write(OUT/'state.json',dict(status=status, completed_jobs=completed, **fields))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    files = [p for base in ('src/vita_qmix','src/vita','src/robust_comm_attack')
             for p in (ROOT/base).rglob('*.py') if not p.name.startswith('._')]
    files += [ROOT/'tools'/name for name in ('frozen_causal_interventions.py',
             'evaluate_frozen_causal_interventions.py','test_frozen_causal_interventions.py',
             'run_frozen_causal_interventions.py','frozen_pgd_diagnostics.py')]
    return {str(p):digest(p) for p in files}


def intact():
    assert hashes() == source_hashes, 'Source changed during diagnosis'
    assert all(digest(Path(p)) == h for p,h in checkpoint_hashes.items()), 'Checkpoint changed'


def config(scenario, seed, episodes):
    cfg = json.loads((TRAIN/'effective_config.json').read_text())
    cfg = {k:copy.deepcopy(v) for k,v in cfg.items() if k not in (
        'environment_info','environment_worker_seeds','communication_architecture',
        'n_agents','n_actions','state_shape','obs_shape','device')}
    cfg.update(evaluate=True,checkpoint_path=str(CHECKPOINT),seed=seed,test_nepisode=episodes,
               eval_scenario=scenario,eval_epsilon=.8,eval_scale=1.,pgd_steps=20,pgd_step_size=.5)
    return cfg


def run(job, seed, episodes, phase):
    intact()
    scenario, mode, probes = job
    dest = OUT/phase/scenario/mode/f'seed{seed}'
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable,'-u','-W','ignore::UserWarning',str(ROOT/'tools/evaluate_frozen_causal_interventions.py'),
               '--method','vita_qmix','--map','1o_2r_vs_4r','--output',str(dest),
               '--overrides',json.dumps(config(scenario,seed,episodes))]
    env = dict(os.environ,SC2PATH='/home/jiejie/StarCraftII',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',VITA_CAUSAL_MODE=mode,
               VITA_CAUSAL_PROBES='1' if probes else '0',VITA_DIAG_GRADIENT='complete',VITA_DIAG_RESTARTS='3')
    write(dest.parent/f'seed{seed}.command.json',dict(command=command,
          environment={k:v for k,v in env.items() if k.startswith('VITA_')}))
    state(phase,scenario=scenario,mode=mode,seed=seed,output=str(dest))
    print(time.strftime('%Y-%m-%d %H:%M:%S'),'START',phase,scenario,mode,seed,flush=True)
    begin = time.monotonic()
    with (dest.parent/f'seed{seed}.stdout').open('x') as output:
        subprocess.run(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
    intact()
    d = json.loads((dest/'evaluation.json').read_text())
    a = json.loads((dest/'interventions.json').read_text())
    assert (dest/'COMPLETE').exists() and not (dest/'FAILED').exists()
    assert d['episodes']==episodes and d['isolated_evaluation_environment']
    assert d['worker_environment_seeds']==[1000000000+seed+i for i in range(8)]
    assert len(d['trajectory_hashes'])==episodes and d['unique_trajectories']==episodes
    assert d['t_env']==json.loads((CHECKPOINT/'training_state.json').read_text())['t_env']
    assert a['mode']==mode and a['probes']==probes
    if scenario=='clean':
        assert all(d[k]==0 for k in ('node_edges','drop_edges','corrupt_edges'))
    else:
        assert all(d[k]>0 for k in ('node_edges','drop_edges','corrupt_edges'))
    if scenario=='pgd_joint':
        assert d['pgd_steps']==20 and a['gradient_audit']['exact_forward_parity']
    if probes:
        assert len(a['action_probes'])==9 and a['recovery_decision_pairs']['receiver_steps']>0
    write(dest/'validation.json',dict(status='PASS',source_and_checkpoint_unchanged=True,
                                    worker_seeds_disjoint_across_bases=True,episodes=episodes))
    print(time.strftime('%Y-%m-%d %H:%M:%S'),'PASS',d['win_rate'],round(time.monotonic()-begin,1),'seconds',flush=True)


def summary():
    rows = {}
    for scenario,mode,probes in JOBS:
        files = [OUT/'formal'/scenario/mode/f'seed{s}' for s in SEEDS]
        values = [json.loads((p/'evaluation.json').read_text()) for p in files]
        wins = [d['win_rate'] for d in values]
        item = dict(win_rates=wins,mean=statistics.mean(wins),eval_seed_sample_std=statistics.stdev(wins),
                    episodes=192,paths=[str(p) for p in files])
        if probes:
            pooled = dict(action_probes={},recovery_decision_pairs={},recovery_information={})
            for p in files:
                d = json.loads((p/'interventions.json').read_text())
                for key in ('recovery_decision_pairs','recovery_information'):
                    for k,v in d[key].items():pooled[key][k]=pooled[key].get(k,0)+v
                for name,row in d['action_probes'].items():
                    target=pooled['action_probes'].setdefault(name,{})
                    for k,v in row.items():
                        if k not in ('flip_rate','reference_q_gap'):target[k]=target.get(k,0)+v
            for row in pooled['action_probes'].values():
                row['flip_rate']=row['flips']/max(row['count'],1)
                row['reference_q_gap']=row['reference_q_gap_sum']/max(row['count'],1)
            item['same_state_probes']=pooled
        rows[scenario+'/'+mode]=item
    write(OUT/'summary.json',dict(status='COMPLETE',conditions=rows,seeds=SEEDS,
          single_training_seed=True,checkpoint=str(CHECKPOINT),
          caveats=['Offline oracle diagnostics, not deployable performance.',
                   'Attacks crafted on original Full forward, not optimized against each intervention.',
                   'Episode trajectories and hidden/reputation histories diverge after interventions; local probes alone hold history fixed.',
                   'Q reference is current-state no-attack Full, not optimal action or true return.']))


def main():
    global owned,source_hashes,checkpoint_hashes
    if OUT.exists():raise FileExistsError('No overwrite/restart')
    if subprocess.run(['pgrep','-f','SC2_x64'],stdout=subprocess.DEVNULL).returncode==0:
        raise RuntimeError('SC2 already active; do not start concurrent diagnosis')
    assert all((CHECKPOINT/name).is_file() for name in ('agent.th','mixer.th','training_state.json'))
    worker_sets=[set(1000000000+s+i for i in range(8)) for s in SEEDS]
    assert len(set.union(*worker_sets))==24
    OUT.mkdir(parents=True);owned=True
    source_hashes=hashes();checkpoint_hashes={str(p):digest(p) for p in CHECKPOINT.iterdir() if p.is_file()}
    write(OUT/'source_hashes.json',source_hashes);write(OUT/'checkpoint_hashes.json',checkpoint_hashes)
    write(OUT/'plan.json',dict(jobs=JOBS,seeds=SEEDS,episodes_per_seed=64,checkpoint=str(CHECKPOINT),
          node_budget=.3,drop_budget=.15,content_budget=.15,epsilon=.8,pgd_steps=20,restarts=3,no_training=True))
    (OUT/'tracked_source.patch').write_bytes(subprocess.check_output(['git','-C',str(ROOT),'diff','--binary','HEAD']))
    setup=OUT/'setup';setup.mkdir()
    for name in ('frozen_causal_interventions.py','evaluate_frozen_causal_interventions.py',
                 'test_frozen_causal_interventions.py','run_frozen_causal_interventions.py'):
        (setup/name).write_bytes((ROOT/'tools'/name).read_bytes())
    state('cpu_tests')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (setup/'cpu_tests.log').open('x') as output:
        subprocess.run([sys.executable,'-u',str(ROOT/'tools/test_frozen_causal_interventions.py')],
                       env=env,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
    for scenario,mode,probes in JOBS:
        run((scenario,mode,probes),15101,8,'preflight')
    (OUT/'PREFLIGHT_PASSED').write_text('CPU tests and 9 real SC2 preflights passed.\n')
    for job in JOBS:
        for seed in SEEDS:
            run(job,seed,64,'formal')
            completed.append(dict(scenario=job[0],mode=job[1],seed=seed))
    summary();(OUT/'COMPLETE').write_text('All 27 formal jobs passed.\n');state('COMPLETE')


if __name__=='__main__':
    try:main()
    except BaseException as error:
        traceback.print_exc()
        if owned:
            (OUT/'FAILED').write_text(repr(error)+'\n');state('FAILED',error=repr(error))
        raise
