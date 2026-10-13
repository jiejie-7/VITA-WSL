"""Serial frozen final-checkpoint diagnosis; never trains or changes a checkpoint."""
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

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/home/jiejie/VITA/paper-runs/ablations/1o_2r_vs_4r/VITA_QMIX_ATT/remaining_three_random_gate40_80_1m_20261012/summary.json')
OUT = Path('/home/jiejie/VITA/paper-runs/frozen/1o_2r_vs_4r/VITA_QMIX_ATT/ablation_node_pgd_3x64_20261012')
SEEDS = (1101, 1102, 1103)
CASES = ('clean', 'persistent_node_random', 'pgd_joint')
RUNTIME_FIELDS = {'environment_info', 'environment_worker_seeds', 'communication_architecture',
                  'n_agents', 'n_actions', 'state_shape', 'obs_shape', 'device'}
completed = []
owns_output = False


def write(name, data):
    path = OUT / name
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def state(status, **kwargs):
    write('state.json', dict(status=status, completed_jobs=completed, **kwargs))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes():
    paths = [p for prefix in ('src/vita_qmix', 'src/vita', 'src/robust_comm_attack')
             for p in (ROOT / prefix).rglob('*.py') if '__pycache__' not in p.parts]
    paths += [Path(__file__).resolve(), ROOT / 'tools/evaluate_vita_qmix_mechanisms.py']
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def unchanged():
    if code_hashes() != frozen_hashes:
        raise AssertionError('Execution source changed while frozen evaluation was running')
    for path, expected in checkpoint_hashes.items():
        if digest(Path(path)) != expected:
            raise AssertionError(f'Checkpoint modified: {path}')


def config(item, case, seed, episodes=64):
    saved = json.loads((Path(item['output']) / 'effective_config.json').read_text())
    cfg = {k: copy.deepcopy(v) for k,v in saved.items() if k not in RUNTIME_FIELDS}
    checkpoint = (Path(item['output']) / 'FINAL_CHECKPOINT').read_text().strip()
    cfg.update(evaluate=True, checkpoint_path=checkpoint, seed=seed, test_nepisode=episodes,
               eval_scenario='seen_random_joint' if case=='persistent_node_random' else case,
               eval_epsilon=.8, eval_scale=1., pgd_steps=5, pgd_step_size=.5)
    if case=='persistent_node_random':
        cfg['reference']['vita_edge_attack_drop_budget'] = 0.
        cfg['reference']['vita_edge_attack_perturb_budget'] = 0.
    return cfg


def run(destination, cfg, instrumented=True):
    unchanged()
    entry = 'evaluate_vita_qmix_mechanisms.py' if instrumented else 'run_vita_qmix.py'
    command = [sys.executable, '-u', '-W', 'ignore::UserWarning', str(ROOT / 'tools' / entry),
               '--method', 'vita_qmix', '--map', '1o_2r_vs_4r', '--output', str(destination),
               '--overrides', json.dumps(cfg)]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    (destination.parent / (destination.name + '.command.json')).write_text(json.dumps(command, indent=2))
    print(time.strftime('%Y-%m-%d %H:%M:%S'), 'START', destination, flush=True)
    with (destination.parent / (destination.name + '.stdout')).open('x') as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    unchanged()
    report = json.loads((destination / 'evaluation.json').read_text())
    assert (destination / 'COMPLETE').exists() and not (destination / 'FAILED').exists()
    assert report['episodes']==cfg['test_nepisode'] and report['isolated_evaluation_environment']
    assert len(report['trajectory_hashes'])==cfg['test_nepisode']
    assert report['worker_environment_seeds']==[1000000000+cfg['seed']+i for i in range(8)]
    assert math.isfinite(report['win_rate']) and 0<=report['win_rate']<=1
    saved=json.loads((Path(cfg['checkpoint_path']) / 'training_state.json').read_text())
    assert report['t_env']==saved['t_env'] and report['t_env']>=1000000
    if cfg['eval_scenario']=='clean':
        assert report['node_edges']==report['drop_edges']==report['corrupt_edges']==0
    else:
        assert report['node_edges']>0 and report['epsilon']==.8 and report['scale']==1
        if cfg['reference']['vita_edge_attack_drop_budget']==0:
            assert report['drop_edges']==report['corrupt_edges']==0
        else:
            assert report['drop_edges']>0 and report['corrupt_edges']>0
    if cfg['eval_scenario']=='pgd_joint':
        assert report['pgd_steps']==5 and report['agents']>0
    if instrumented:
        mechanism=json.loads((destination / 'mechanisms.json').read_text())
        assert mechanism['threshold']==.5 and mechanism['environment_steps']>0
    print(time.strftime('%Y-%m-%d %H:%M:%S'), 'PASS', destination.name, report['win_rate'], flush=True)
    return report


def aggregate():
    result={}
    for model in models:
        result[model]={}
        for case in CASES:
            records=[json.loads((OUT/model/f'seed{seed}'/case/'evaluation.json').read_text()) for seed in SEEDS]
            mechanisms=[json.loads((OUT/model/f'seed{seed}'/case/'mechanisms.json').read_text()) for seed in SEEDS]
            values=[r['win_rate'] for r in records]
            means={}
            for key in set().union(*(m['means'].keys() for m in mechanisms)):
                entries=[m['means'][key] for m in mechanisms if key in m['means']]
                count=sum(x['count'] for x in entries)
                means[key]=dict(mean=sum(x['sum'] for x in entries)/count, count=count)
            confusions={}
            for key in set().union(*(m['confusions'].keys() for m in mechanisms)):
                entries=[m['confusions'][key] for m in mechanisms if key in m['confusions']]
                row={k:sum(x[k] for x in entries) for k in ('tp','fp','fn','tn')}
                tp,fp,fn,tn=[row[k] for k in ('tp','fp','fn','tn')]
                row.update(f1=None if tp+fn==0 else 2*tp/max(2*tp+fp+fn,1),
                           false_positive_rate=None if fp+tn==0 else fp/(fp+tn))
                confusions[key]=row
            agents=sum(r['agents'] for r in records)
            result[model][case]=dict(win_rates=values, mean=statistics.mean(values),
                                     eval_seed_sample_std=statistics.stdev(values), episodes=192,
                                     action_flip_rate=sum(r['action_flips'] for r in records)/max(agents,1),
                                     q_softmax_kl=sum(r['q_softmax_kl_sum'] for r in records)/max(agents,1),
                                     means=means, confusions=confusions)
        clean=result[model]['clean']['mean']
        for case in CASES:
            result[model][case]['drop_from_clean']=clean-result[model][case]['mean']
    write('summary.json', dict(status='COMPLETE', single_training_seed=True,
                               training_seed=1, evaluation_seeds=list(SEEDS), episodes_per_seed=64,
                               std_definition='Sample standard deviation across three evaluation seeds, not training-seed uncertainty.',
                               models=result))


def main():
    global models, frozen_hashes, checkpoint_hashes, owns_output
    if OUT.exists():
        raise FileExistsError('Refuse overwrite/restart of frozen diagnosis')
    OUT.mkdir(parents=True)
    owns_output = True
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    if subprocess.run(['pgrep','-f','SC2_x64'], stdout=subprocess.DEVNULL).returncode==0:
        raise AssertionError('Another SC2 run is active; refuse parallel launch')
    summary=json.loads(SOURCE.read_text())
    models={'Full':summary['reference']}
    models.update({row['name']:row for row in summary['remaining_ablations'] if row['name']!='wo_edge_trust'})
    assert len(models)==3
    frozen_hashes=code_hashes()
    checkpoint_hashes={}
    for item in models.values():
        checkpoint=Path((Path(item['output'])/'FINAL_CHECKPOINT').read_text().strip())
        for name in ('agent.th','mixer.th','opt.th','target_agent.th','target_mixer.th','training_state.json'):
            path=checkpoint/name
            checkpoint_hashes[str(path)]=digest(path)
    write('source_hashes.json',frozen_hashes)
    write('checkpoint_hashes.json',checkpoint_hashes)
    write('plan.json',dict(models=models,cases=list(CASES),eval_seeds=list(SEEDS),episodes=64,
                           node_budget=.3,relative_epsilon=.8,scale=1,pgd_steps=5,pgd_step_size=.5,
                           joint_drop=.15,joint_content=.15,threshold=.5,
                           node_only='Only link budgets zeroed; episode-persistent sender identity unchanged.',
                           from_scratch_training=False,single_training_seed=True))
    (OUT/'source.patch').write_bytes(subprocess.check_output(['git','-C',str(ROOT),'diff','--binary','HEAD']))
    for name in ('evaluate_vita_qmix_mechanisms.py','run_vita_1o2r_ablation_diagnosis.py','test_vita_qmix_mechanism_collector.py'):
        (OUT/name).write_bytes((ROOT/'tools'/name).read_bytes())
    state('preflight')
    for case in ('persistent_node_random','pgd_joint'):
        cfg=config(models['Full'],case,1191,episodes=8)
        plain=run(OUT/'preflight'/f'{case}_standard',cfg,False)
        observed=run(OUT/'preflight'/f'{case}_observed',cfg,True)
        for key in ('win_rate','trajectory_hashes','node_edges','drop_edges','corrupt_edges',
                    'action_flips','agents','q_softmax_kl_sum'):
            assert plain[key]==observed[key], (case,key)
    (OUT/'PREFLIGHT_PASSED').write_text('Standard and instrumented SC2 execution agree for node-only and PGD.\n')
    for case in CASES:
        for seed in SEEDS:
            for model,item in models.items():
                destination=OUT/model/f'seed{seed}'/case
                state('running',model=model,case=case,seed=seed,output=str(destination))
                run(destination,config(item,case,seed))
                completed.append(dict(model=model,case=case,seed=seed))
    aggregate()
    (OUT/'COMPLETE').write_text('All 27 frozen jobs passed.\n')
    state('COMPLETE')


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        traceback.print_exc()
        if owns_output and not (OUT/'COMPLETE').exists():
            (OUT/'FAILED').write_text(repr(error)+'\n')
            state('FAILED',error=repr(error))
        raise
