"""Executable non-oracle frozen Key constraint with regenerated adaptive PGD."""
import json
import os
import torch
import evaluate_frozen_interface_pgd as pgd
from frozen_key_risk_policy import Adapter

POLICY = os.environ.get('VITA_KEY_POLICY', 'none')
adapter = Adapter(POLICY)
adapter.install()
runtime = pgd.runtime


def evaluate(runner, episodes, scenario, logger):
    args, mac = runner.args, runner.mac
    if not args.evaluate or scenario not in ('clean', 'seen_random_joint', 'pgd_joint'):
        raise AssertionError('Frozen Clean/random/PGD trial only')
    if args.recovery_interface != 'separated_v1' or any(getattr(args, key) for key in ('source_recovery', 'decision_quality', 'residual_trust')):
        raise AssertionError('Wrong model variant')
    weights = {key:value.clone() for key,value in mac.agent.state_dict().items()}
    for parameter in mac.agent.parameters():parameter.requires_grad_(False)
    mac.agent.eval()
    collector = pgd.Collector(mac)
    handle = mac.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
    original = mac.select_actions

    def select(batch, t_ep, t_env, bs=slice(None), test_mode=False):
        actions = original(batch, t_ep, t_env, bs=bs, test_mode=test_mode)
        with torch.no_grad():
            collector.observe(batch, t_ep, bs)
            if POLICY != 'none':
                diag = mac.agent._key_routing_diagnostics
                b, n, k = batch['neighbor_ids'][:, t_ep].shape
                valid = batch['neighbor_mask'][:, t_ep].bool()
                active = torch.zeros((b, 1, 1, 1), dtype=torch.bool, device=valid.device)
                active[bs]=True
                valid = valid & active
                bound = diag['safe_bound'].reshape(b, n, k, 1)
                attention = diag['head_attention'].reshape(b, n, k, -1)
                if (attention-bound).masked_fill(~valid, 0).max()>2e-6:
                    raise AssertionError('Predicted per-peer attention bound violated')
                for name,value in (('clipped_head_fraction', diag['clipped'].float()),
                                   ('logit_reduction', diag['logits_change']),
                                   ('predicted_safe_bound', diag['safe_bound'])):
                    collector.mean('key_routing.'+name, value.reshape(b, n, k, -1), valid)
        return actions

    mac.select_actions = select
    try:
        result = pgd.STANDARD_EVALUATE(runner, episodes, scenario, logger)
    finally:
        mac.select_actions = original
        handle.remove()
    for key,value in weights.items():torch.testing.assert_close(value, mac.agent.state_dict()[key], rtol=0, atol=0)
    if any(parameter.grad is not None for parameter in mac.agent.parameters()):raise AssertionError('Weight gradient')
    audit = getattr(mac, '_diagnostic_audit', None)
    if scenario == 'pgd_joint':pgd.validate_audit(audit)
    diagnostics = collector.report()
    diagnostics.update(weights_unchanged=True, labels_used_by_execution=False, scenario=scenario, policy=POLICY,
                       seed=args.seed, episodes=episodes)
    (logger.output/'mechanisms.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+'\n')
    (logger.output/'key_routing.json').write_text(json.dumps(dict(policy=POLICY,
        formula='peer_logit=min(original_peer_logit, local_logit+log(s)-log(1-s)); s=clip(1-predicted_node_posterior,1e-6,1-1e-6)',
        unchanged='Recovery candidates, masks, Values and Value Gate are unchanged at an identical input state.',
        guarantee='Each peer/head raw attention is at most s conditional on fixed predicted risk. Not a robustness certificate or calibration claim.',
        single_training_seed=True, no_new_training=True, attack_regenerated_for_policy=True,
        pgd_gradient_mode='complete', pgd_steps=args.pgd_steps, pgd_restarts=1,
        pgd_step_size=args.pgd_step_size, gradient_audit=audit), indent=2, allow_nan=False)+'\n')
    return result


runtime.evaluate = evaluate
if __name__=='__main__':runtime.main()
