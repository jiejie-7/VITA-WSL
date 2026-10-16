"""Frozen final-checkpoint evaluation; never installs the old post-hoc Key adapter."""
import json
import os

if os.environ.get('VITA_STRONG_VARIANT', 'interface') != 'interface':
    raise AssertionError('Do not install a second Key cap over the trained policy')
import evaluate_frozen_strong_pgd as strong
import torch

pgd = strong.pgd
runtime = strong.runtime
VARIANTS = ('full', 'interface', 'trained_key_cap')


def check_variant(args, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if not args.evaluate or any(getattr(args, key) for key in ('source_recovery', 'decision_quality', 'residual_trust')):
        raise AssertionError('Final frozen weights only; no other method revisions')
    if args.recovery_interface != ('legacy' if variant == 'full' else 'separated_v1'):
        raise AssertionError('Wrong recovery interface')
    if args.key_risk_policy != ('node_odds_cap' if variant == 'trained_key_cap' else 'none'):
        raise AssertionError('Wrong Key policy or a double-cap attempt')


def evaluate(runner, episodes, scenario, logger):
    args, mac = runner.args, runner.mac
    variant = os.environ['VITA_EVAL_MODEL']
    check_variant(args, variant)
    if scenario not in ('clean', 'seen_random_joint', 'pgd_joint'):
        raise AssertionError('Unregistered scenario')
    if strong.schedule(args, mac.t_env)['gate'] != 1 or strong.schedule(args, mac.t_env)['comm'] != 1:
        raise AssertionError('Defense or communication is not fully enabled')
    weights = {key: value.detach().clone() for key, value in mac.agent.state_dict().items()}
    for parameter in mac.agent.parameters():
        parameter.requires_grad_(False)
    mac.agent.eval()
    collector = pgd.Collector(mac)
    handle = mac.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
    original = mac.select_actions

    def select(batch, t_ep, t_env, bs=slice(None), test_mode=False):
        result = original(batch, t_ep, t_env, bs=bs, test_mode=test_mode)
        with torch.no_grad():
            collector.observe(batch, t_ep, bs)
            if variant == 'trained_key_cap':
                debug = mac.last_debug
                b = batch.batch_size
                valid = batch['neighbor_mask'][:, t_ep].bool()
                active = torch.zeros((b, 1, 1, 1), device=valid.device, dtype=torch.bool)
                active[bs] = True
                valid = valid & active
                bound = (1 - debug['posterior']).clamp(1e-6, 1 - 1e-6)
                attention = debug['attention_per_head']
                if (attention - bound).masked_fill(~valid, 0).max() > 2e-6:
                    raise AssertionError('Trained Key attention bound violated')
                if not (debug['key_risk_strength'] == 1).all():
                    raise AssertionError('Native Key cap is not fully enabled')
                collector.mean('key_routing.safe_probability', bound, valid)
                collector.mean('key_routing.raw_attention_per_head', attention, valid)
        return result

    mac.select_actions = select
    try:
        result = pgd.STANDARD_EVALUATE(runner, episodes, scenario, logger)
    finally:
        mac.select_actions = original
        handle.remove()
    for key, value in weights.items():
        torch.testing.assert_close(value, mac.agent.state_dict()[key], rtol=0, atol=0)
    if any(parameter.grad is not None for parameter in mac.agent.parameters()):
        raise AssertionError('Frozen weights accumulated gradients')
    mechanisms = collector.report()
    mechanisms.update(weights_unchanged=True, labels_used_by_execution=False, variant=variant,
                      scenario=scenario, seed=args.seed, frozen_posthoc_adapter=False)
    (logger.output / 'mechanisms.json').write_text(json.dumps(mechanisms, indent=2, allow_nan=False) + '\n')
    if scenario == 'pgd_joint':
        pgd.validate_audit(mac._diagnostic_audit)
        proof = mac._strong_search_proof
        if proof['environment_states'] <= 0 or proof['minimum_margin_gain'] < -1e-6:
            raise AssertionError('Stronger search failed its five-step comparison')
        audit = dict(variant=variant, steps=20, restarts=3, step_size=.5, gradient_mode='complete',
                     audit=mac._diagnostic_audit, five_step_comparison=proof,
                     weights_unchanged=True, no_oracle_policy=True, frozen_posthoc_adapter=False,
                     selection='Model-specific best visited legal-alternative Q margin per environment.',
                     scope='Current state spherical-direction attack; recurrent histories fixed during search.')
        (logger.output / 'strong_pgd_audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    return result


runtime.evaluate = evaluate
if __name__ == '__main__':
    runtime.main()
