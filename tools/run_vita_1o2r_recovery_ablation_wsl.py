"""Controlled from-scratch Recovery ablation; never modifies Full VITA source."""
import copy
import difflib
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
FULL = Path('/home/jiejie/VITA/paper-runs/main/1o_2r_vs_4r/VITA_QMIX_ATT/native_backbone_random_only_mixed_gate40_80_1m_20261009/seed1')
OUTPUT = Path('/home/jiejie/VITA/paper-runs/ablations/1o_2r_vs_4r/VITA_QMIX_ATT/wo_message_recovery_random_gate40_80_1m_20261011/seed1')
AUDIT = OUTPUT.parent / 'preflight'
AUDIT_OWNED = False
RUNTIME = {'environment_info', 'environment_worker_seeds', 'communication_architecture',
           'n_agents', 'n_actions', 'state_shape', 'obs_shape', 'device'}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def state(stage, status, **extra):
    write(AUDIT / 'state.json', dict(stage=stage, status=status, utc=stamp(),
                                   output=str(OUTPUT), **extra))


def source_hashes():
    paths = []
    for directory in ('src/vita_qmix', 'src/vita', 'src/robust_comm_attack', 'configs/vita_qmix'):
        paths.extend(p for p in (ROOT / directory).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and p.suffix in {'.py', '.json', '.yaml'})
    paths.extend([ROOT / 'tools/run_vita_qmix.py', Path(__file__).resolve()])
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def unchanged():
    if source_hashes() != json.loads((AUDIT / 'source_hashes.json').read_text()):
        raise AssertionError('Source changed during the controlled trial')


def run(stage, command):
    unchanged()
    state(stage, 'running')
    write(AUDIT / f'{stage}.command.json', command)
    print(stamp(), 'START', stage, flush=True)
    with (AUDIT / f'{stage}.stdout').open('x') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    unchanged()
    print(stamp(), 'PASS', stage, flush=True)


def entry(stage, destination, overrides):
    run(stage, [sys.executable, '-u', '-W', 'ignore::UserWarning',
                str(ROOT / 'tools/run_vita_qmix.py'), '--method', 'vita_qmix',
                '--map', '1o_2r_vs_4r', '--output', str(destination),
                '--overrides', json.dumps(overrides)])


def validate(destination, budget, expected):
    if not (destination / 'COMPLETE').is_file() or (destination / 'FAILED').exists():
        raise AssertionError(f'Incomplete run: {destination}')
    cfg = json.loads((destination / 'effective_config.json').read_text())
    for key, value in expected.items():
        if key == 'env_args':
            value = dict(value, seed=expected['seed'])
        if cfg.get(key) != value:
            raise AssertionError(f'Unexpected effective config field: {key}')
    if cfg['environment_info'] != dict(n_agents=3, n_actions=10, obs_shape=49,
                                       state_shape=68, episode_limit=50):
        raise AssertionError('Map dimensions changed')
    rows = [json.loads(line) for line in (destination / 'metrics.jsonl').read_text().splitlines()]
    collections = [r for r in rows if r['type'] == 'collection']
    evaluations = [r for r in rows if r['type'] == 'evaluation']
    if not collections or collections[-1]['t_env'] < budget or collections[-1]['update'] <= 0:
        raise AssertionError('Training budget/replay updates missing')
    for row in collections:
        for key in ('loss', 'loss_td', 'loss_auxiliary', 'grad_norm'):
            if key in row and not math.isfinite(row[key]):
                raise AssertionError(f'Nonfinite {key}')
        if not 0 <= row['epsilon_min'] <= row['epsilon_max'] <= .800001:
            raise AssertionError('Training epsilon outside intended range')
    clean = sum(row['clean_episodes'] for row in collections)
    if not 0 < clean < len(collections) * cfg['batch_size_run']:
        raise AssertionError('Clean/attacked mixture absent')
    for group in (collections, evaluations):
        if not group or any(sum(r[k] for r in group) <= 0 for k in ('node_edges', 'drop_edges', 'corrupt_edges')):
            raise AssertionError('Training/evaluation attacks absent')
    for row in evaluations:
        if (row['scenario'], row['episodes'], row['epsilon'], row['scale'], row['pgd_steps']) != ('seen_random_joint', 32, .8, 1., 0):
            raise AssertionError('Wrong evaluation protocol')
        if not row['isolated_evaluation_environment'] or len(row['trajectory_hashes']) != 32:
            raise AssertionError('Independent evaluation trajectories missing')
        if row['worker_environment_seeds'] != [1000000001 + i for i in range(8)]:
            raise AssertionError('Changed evaluation seeds')
    checkpoint = Path((destination / 'FINAL_CHECKPOINT').read_text().strip())
    for name in ('agent.th', 'mixer.th', 'opt.th', 'target_agent.th', 'target_mixer.th', 'training_state.json'):
        if not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size:
            raise AssertionError(f'Missing checkpoint file {name}')
    saved = json.loads((checkpoint / 'training_state.json').read_text())
    if saved['t_env'] != collections[-1]['t_env'] or saved['updates'] != collections[-1]['update']:
        raise AssertionError('Checkpoint step/update mismatch')
    if saved['communication_architecture'] != cfg['communication_architecture']:
        raise AssertionError('Architecture mismatch')
    return dict(status='PASS', final_step=saved['t_env'], updates=saved['updates'],
                checkpoint=str(checkpoint), final_eval_win_rate=evaluations[-1]['win_rate'],
                fps=collections[-1]['fps'], peak_cuda_mb=collections[-1]['peak_cuda_mb'],
                clean_episode_fraction=clean / (len(collections) * cfg['batch_size_run']),
                strict_resume=False)


def reload_checkpoint(stage, checkpoint, overrides):
    destination = AUDIT / stage
    entry(stage, destination, dict(overrides, evaluate=True, seed=1101, checkpoint_path=checkpoint))
    report = json.loads((destination / 'evaluation.json').read_text())
    if not (destination / 'COMPLETE').is_file() or report['episodes'] != 32:
        raise AssertionError('Checkpoint reload failed')
    if not report['isolated_evaluation_environment'] or report['scenario'] != 'seen_random_joint':
        raise AssertionError('Reload used wrong evaluation')
    if any(report[k] <= 0 for k in ('node_edges', 'drop_edges', 'corrupt_edges')):
        raise AssertionError('Reload attacks absent')
    return report


def cpu_ablation_test():
    spec = importlib.util.spec_from_file_location('native_fixture', ROOT / 'tools/test_vita_qmix_native_attention.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch = module.torch
    torch.set_num_threads(1)
    torch.manual_seed(7101)
    args, batch, full = module.fixture()
    disabled_args = copy.deepcopy(args)
    disabled_args.reference['vita_enable_message_recovery'] = False
    torch.manual_seed(918)
    full = module.VITAMAC(batch.scheme, {'agents': args.n_agents}, args)
    torch.manual_seed(918)
    ablated = module.VITAMAC(batch.scheme, {'agents': args.n_agents}, disabled_args)
    for key, value in full.agent.state_dict().items():
        torch.testing.assert_close(value, ablated.agent.state_dict()[key], rtol=0, atol=0)
    defense = ablated.agent.communication
    assert not defense.message_recovery.enable
    assert defense.cfg.enable_edge_trust
    assert defense.temporal_sender_reputation.mode == 'temporal'
    r, k, d = 6, 2, ablated.agent.message_dim
    context = torch.randn(r, defense.cfg.hidden_dim)
    received = torch.randn(r, k, d)
    valid = torch.ones(r, k, 1)
    mask = valid.clone()
    mask[0, 0] = 0
    received[0, 0] = 0
    labels = dict(node=torch.zeros_like(valid), edge=torch.zeros_like(valid),
                  drop=1 - mask, clean=torch.randn_like(received))
    labels['node'][1, 0] = 1
    labels['edge'][2, 0] = 1
    prior = torch.full_like(valid, .3)
    captured = []
    handle = defense.message_recovery.register_forward_hook(lambda m, a, out: captured.append(out))
    plain = defense(context, received, valid, mask, prior, 1.)
    supervised = defense(context, received, valid, mask, prior, 1., labels)
    handle.remove()
    for index in range(4):
        torch.testing.assert_close(plain[index], supervised[index], rtol=0, atol=0)
    torch.testing.assert_close(supervised[0], received, rtol=0, atol=0)
    torch.testing.assert_close(supervised[1], mask, rtol=0, atol=0)
    assert captured[-1]['recovery_loss'].item() == 0
    assert supervised[4]['recovery_alpha'].count_nonzero().item() == 0
    aux = defense.auxiliary_loss([supervised[-1]], 1.)
    assert math.isfinite(aux.item()) and aux.item() > 0
    aux.backward()
    for prefix in ('trust_predictor.', 'receiver_threshold_router.'):
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0
                   for name, p in defense.named_parameters() if name.startswith(prefix)), prefix
    assert all(p.grad is None for p in defense.message_recovery.parameters())
    learner = module.VITALearner(ablated, batch.scheme, module.fixture_module.Logger(), disabled_args)
    before = {name: p.detach().clone() for name, p in ablated.agent.named_parameters()}
    stats = learner.train(batch, 1300000, 0)
    assert all(math.isfinite(value) for value in stats.values())
    assert any(not torch.equal(before[name], p) for name, p in ablated.agent.named_parameters()
               if name.startswith('q_core.'))
    assert all(torch.equal(before[name], p) for name, p in ablated.agent.named_parameters()
               if name.startswith('communication.message_recovery.'))
    print(json.dumps(dict(status='PASS', alpha_zero=True, candidates_equal_received=True,
                          missing_edges_not_recovered=True, recovery_loss_zero=True,
                          other_supervision_gradients_present=True, labels_do_not_affect_execution=True,
                          initial_weights_identical=True, finite_replay_update=True)), flush=True)


def main():
    global AUDIT_OWNED
    if '--cpu-test' in sys.argv:
        cpu_ablation_test()
        return
    if OUTPUT.exists() or AUDIT.exists():
        raise FileExistsError('Refusing to overwrite/restart this ablation')
    AUDIT.mkdir(parents=True)
    AUDIT_OWNED = True
    os.environ.update(SC2PATH='/home/jiejie/StarCraftII', OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    branch = subprocess.check_output(['git', '-C', str(ROOT), 'branch', '--show-current'], text=True).strip()
    if branch != 'vita/qmix-backbone':
        raise AssertionError('Wrong authoritative WSL branch')
    if not (FULL / 'COMPLETE').is_file():
        raise AssertionError('Full reference incomplete')
    original = json.loads((FULL / 'effective_config.json').read_text())
    expected = dict(vita_enable_message_recovery=True, vita_attack_adaptive_fraction=0,
                    vita_attack_clean_episode_prob=.2, vita_attack_epsilon_min=.4,
                    vita_attack_epsilon_max=.8, vita_attack_scale_min=.5, vita_attack_scale_max=1.5,
                    vita_node_attack_budget=.30, vita_edge_attack_drop_budget=.15,
                    vita_edge_attack_perturb_budget=.15, vita_edge_attack_stale_budget=0,
                    vita_trust_loss_delay_updates=8, vita_trust_loss_warmup_updates=8,
                    vita_trust_gate_delay_updates=40, vita_trust_gate_warmup_updates=80)
    for key, value in expected.items():
        if original['reference'][key] != value:
            raise AssertionError(f'Full reference changed: {key}')
    assert original['attack_scenario'] == 'mixed' and original['eval_scenario'] == 'seen_random_joint'
    assert original['t_max'] == 1000000 and original['test_interval'] == 10000
    assert original['test_nepisode'] == 32 and original['max_neighbors'] == 2
    assert original['comm_backbone'] == 'native_qmix_att' and original['comm_sight_range'] == 999
    overrides = {k: copy.deepcopy(v) for k, v in original.items() if k not in RUNTIME}
    overrides['reference']['vita_enable_message_recovery'] = False
    overrides.update(checkpoint_path='', evaluate=False)
    write(AUDIT / 'overrides.json', overrides)
    write(AUDIT / 'ablation_definition.json', dict(
        full_reference=str(FULL), changed_fields={'reference.vita_enable_message_recovery': [True, False]},
        semantics='No reconstructed candidates or recovery quality/reconstruction loss; retain node/edge supervision, temporal reputation and receiver gate supervision.',
        disabled_recovery_gate_target='Existing no-recovery branch uses predicted node/edge reliability; unchanged implementation.',
        from_scratch=True, training_seed=1, training_steps=1000000, evaluation_episodes=32,
        limitations='One training seed. Evaluation seed repetitions are not training-seed replications.'))
    hashes = source_hashes()
    write(AUDIT / 'source_hashes.json', hashes)
    prior = json.loads((FULL / 'provenance.json').read_text())
    previous_hashes = dict(prior['source_hashes'], **prior['implementation_hashes'])
    changes = {k: dict(full=v, current=hashes.get(k)) for k, v in previous_hashes.items() if hashes.get(k) != v}
    audited_changes = {
        'src/vita_qmix/config.py': 'e3b78fc2089a96e872ac41d6ee1a778c67b7fad0abc6abf410f1ff5c0020b23b',
        'src/vita_qmix/main.py': 'a40b199ece12a8d0b7b689321df8d742a1240b819f31e79970f8ca55216e4b83',
        'src/vita_qmix/runner.py': 'e84d0d869e86a15609a8477004066a9a67e2c0b9b83d0c39cb364568dce0a075',
    }
    if any(k not in audited_changes or v['current'] != audited_changes[k] for k, v in changes.items()):
        raise AssertionError(f'Full source mismatch beyond audited runner startup: {changes}')
    imported = Path('/home/jiejie/VITA/paper-runs/imports/autodl_latest_qmix_20261007_211142/vita-speed-20261003/native-att-worktree')
    diff = []
    for name in changes:
        old_path = imported / name
        if hashlib.sha256(old_path.read_bytes()).hexdigest() != previous_hashes[name]:
            raise AssertionError(f'Archived Full source does not match provenance: {name}')
        diff.extend(difflib.unified_diff(old_path.read_text().splitlines(True),
                                        (ROOT / name).read_text().splitlines(True),
                                        fromfile='full/' + name, tofile='current/' + name))
    (AUDIT / 'full_source_changes.diff').write_text(''.join(diff))
    write(AUDIT / 'full_source_changes_review.json', dict(
        config='Only adds 6h map support and changes a comment.',
        main='Only adds the 6h CLI map choice.',
        runner='Serializes first SC2 reset to avoid port races; subsequent resets and training semantics unchanged.'))
    write(AUDIT / 'full_source_comparison.json', changes)
    for name, arguments in (('source_status.txt', ['status', '--short', '--branch']),
                            ('source_head.txt', ['rev-parse', 'HEAD']), ('source.patch', ['diff', '--binary', 'HEAD'])):
        (AUDIT / name).write_bytes(subprocess.check_output(['git', '-C', str(ROOT), *arguments]))
    with tarfile.open(AUDIT / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for directory in ('src/vita_qmix', 'src/vita', 'src/robust_comm_attack', 'configs/vita_qmix', 'external/pymarl2'):
            archive.add(ROOT / directory, arcname=directory,
                        filter=lambda member: None if '__pycache__' in member.name or '/.git/' in member.name else member)
        archive.add(Path(__file__).resolve(), arcname='tools/' + Path(__file__).name)
    cpu_env_command = ['env', 'CUDA_VISIBLE_DEVICES=', sys.executable, '-W', 'ignore::UserWarning']
    run('backbone_regression', cpu_env_command + ['tests/test_vita_qmix_backbone.py'])
    run('native_regression', cpu_env_command + ['tools/test_vita_qmix_native_attention.py'])
    run('recovery_ablation_regression', cpu_env_command + [str(Path(__file__).resolve()), '--cpu-test'])
    smoke_config = dict(overrides, t_max=20000, save_model_interval=10000)
    smoke = AUDIT / 'scheduled_20k'
    entry('scheduled_20k', smoke, smoke_config)
    write(AUDIT / 'scheduled_validation.json', validate(smoke, 20000, smoke_config))
    full_strength = copy.deepcopy(smoke_config)
    for key in ('vita_trust_loss_delay_updates', 'vita_trust_loss_warmup_updates',
                'vita_trust_gate_delay_updates', 'vita_trust_gate_warmup_updates'):
        full_strength['reference'][key] = 0
    diagnostic = AUDIT / 'full_strength_20k'
    entry('full_strength_20k', diagnostic, full_strength)
    report = validate(diagnostic, 20000, full_strength)
    write(AUDIT / 'full_strength_validation.json', report)
    write(AUDIT / 'smoke_reload_validation.json', reload_checkpoint('smoke_reload_32', report['checkpoint'], full_strength))
    unchanged()
    (AUDIT / 'PREFLIGHT_PASSED').write_text(stamp() + '\n')
    print(stamp(), 'PREFLIGHT_PASSED; START WO RECOVERY 1M FROM SCRATCH', flush=True)
    entry('formal_1m', OUTPUT, overrides)
    final = validate(OUTPUT, 1000000, overrides)
    reload_report = reload_checkpoint('final_reload_32', final['checkpoint'], overrides)
    final['checkpoint_reload'] = 'PASS'
    final['reload_eval_win_rate'] = reload_report['win_rate']
    write(OUTPUT / 'validation.json', final)
    state('formal_1m', 'complete', validation=final)
    (AUDIT / 'COMPLETE').write_text(stamp() + '\n')
    print(stamp(), 'ABLATION COMPLETE', json.dumps(final), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        if AUDIT_OWNED and '--cpu-test' not in sys.argv:
            (AUDIT / 'FAILED').write_text('See stage stdout and supervisor.log\n')
            state('failure', 'failed')
        raise
