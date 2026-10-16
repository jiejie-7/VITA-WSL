"""Frozen whole-module evaluation using the existing model-specific strong PGD."""
import json
import os

if os.environ.get('VITA_STRONG_VARIANT', 'interface') != 'interface':
    raise AssertionError('Never install a post-hoc Key adapter over an ablation')
import evaluate_frozen_strong_pgd as strong
import torch
from vita_qmix.core_ablations import NoMessageRecovery

pgd, runtime = strong.pgd, strong.runtime
VARIANTS = ('wo_recovery', 'wo_trust')


class Collector(pgd.Collector):
    def observe(self, batch, t, active):
        if self.mac.args.module_ablation != 'wo_trust':
            return super().observe(batch, t, active)
        # The policy really has no reputation object. Collect only quantities
        # that still exist, without injecting dummy modules into execution.
        debug = self.mac.last_debug
        ids = batch['neighbor_ids'][:, t]
        b, n, k = ids.shape
        active_mask = torch.zeros((b, 1, 1, 1), dtype=torch.bool, device=ids.device)
        active_mask[active] = True
        valid = batch['neighbor_mask'][:, t].bool() & active_mask
        truth = batch['episode_node_mask'].squeeze(-1)
        node = truth[:, None].expand(-1, n, -1).gather(2, ids)[..., None].bool()
        drop, content = batch['edge_drop'][:, t].bool(), batch['edge_corrupt'][:, t].bool()
        normal = valid & ~node & ~drop & ~content
        self.steps += int(active_mask.sum())
        for name, selected in (('normal', normal), ('node_attacked', valid & node),
                               ('recoverable_link', valid & ~node & (drop | content))):
            for key in ('contribution', 'soft_gate', 'attention', 'recovery_alpha'):
                self.mean(name + '.' + key, debug[key], selected)
            for key in ('repair_confidence', 'edge_usability'):
                self.mean(name + '.' + key, self.last_recovery[key].reshape(b, n, k, 1), selected)
        clean = pgd.gather_senders(self.mac._build_inputs(batch, t), ids).detach()
        raw, repaired = debug['received'].detach(), debug['repaired'].detach()
        candidate = self.last_recovery['candidate_messages'].reshape_as(raw)
        torch.testing.assert_close(candidate, debug['candidate'], rtol=0, atol=0)
        chord = (raw - clean).norm(dim=-1, keepdim=True) / clean.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.mean('node_attacked.relative_chord', chord, valid & node & ~drop)
        self.mean('normal.relative_chord', chord, normal)
        error = pgd.TrustConditionedMessageRecovery._per_edge_error
        raw_error, repaired_error, candidate_error = (error(value, clean)[0] for value in (raw, repaired, candidate))
        for name, selected in (('drop', valid & ~node & drop),
                               ('content', valid & ~node & ~drop & content)):
            for key, values in (('raw_error', raw_error), ('reconstruction_error', repaired_error),
                                ('candidate_error', candidate_error), ('candidate_gain', raw_error - candidate_error),
                                ('contribution', debug['contribution'])):
                self.mean(name + '.' + key, values, selected)
        self.mean('observed.recovery_alpha', debug['recovery_alpha'], valid & (debug['received_mask'] > .5))
        for name, (values, selected) in getattr(self.mac, '_last_pgd_budget', {}).items():
            self.mean('budget.' + name, values, selected & active_mask)

    def report(self):
        if self.mac.args.module_ablation != 'wo_trust':
            return super().report()
        return dict(threshold=self.threshold, sender_risk_ablated=True, environment_steps=self.steps,
                    confusions={}, means={key: dict(row, mean=row['sum'] / row['count'])
                                          for key, row in self.means.items()},
                    definitions=dict(risk_f1='Not applicable: Trust and its predictions are removed.',
                                     contribution='Head-mean attention weight times the actual continuous gate.',
                                     cohorts='Valid live edge-times; normal excludes node/drop/content. Link cohorts exclude attacked senders.',
                                     error='Feature-mean Smooth-L1 + 0.25*(1-cosine), not MSE.',
                                     candidate='Actual candidate before projection, including full missing-packet reconstruction.',
                                     labels='Offline post-action statistics only; never used by execution or PGD.',
                                     action_flip='Same-model no-current-attack comparison on fixed current state/history.',
                                     kl='KL of softmax(Q), not an on-policy action-distribution KL.',
                                     budget='Relative chord separately constrained per node/link stage.'))


def check_variant(args, mac, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if not args.evaluate or mac.learning or mac.supervise or mac.agent.training:
        raise AssertionError('Frozen final-checkpoint execution only')
    if any(getattr(args, key) for key in ('source_recovery', 'decision_quality', 'residual_trust')):
        raise AssertionError('Unexpected method revision')
    if args.module_ablation != variant or args.recovery_interface != 'separated_v1':
        raise AssertionError('Wrong whole-module checkpoint')
    key = 'node_odds_cap' if variant == 'wo_recovery' else 'none'
    if args.key_risk_policy != key:
        raise AssertionError('Wrong remaining Key policy')
    arch = mac.agent.communication_architecture()
    expected = dict(trust=variant != 'wo_trust', recovery=variant != 'wo_recovery',
                    key_cap=variant != 'wo_trust')
    if (arch['version'] != 6 or arch['module_ablation'] != variant or
            arch['active_modules'] != expected or arch['ablation_semantics'] != 'whole_module_removal_v1'):
        raise AssertionError('Wrong executed architecture')
    defense = mac.agent.communication
    if variant == 'wo_recovery':
        if not isinstance(defense.message_recovery, NoMessageRecovery):
            raise AssertionError('Recovery was not physically removed')
        if list(defense.message_recovery.parameters()) or defense.trust_predictor is None:
            raise AssertionError('Wrong retained/removed module parameters')
    elif any(getattr(defense, name) is not None for name in (
            'risk_adapter', 'trust_predictor', 'temporal_sender_reputation', 'receiver_threshold_router')):
        raise AssertionError('Trust was not physically removed')


def evaluate(runner, episodes, scenario, logger):
    args, mac = runner.args, runner.mac
    variant = os.environ['VITA_EVAL_MODEL']
    if not args.evaluate:
        raise AssertionError('This entry cannot train a model')
    mac.agent.eval()
    check_variant(args, mac, variant)
    if scenario not in ('clean', 'seen_random_joint', 'pgd_joint'):
        raise AssertionError('Unregistered scenario')
    coefficients = strong.schedule(args, mac.t_env)
    if coefficients['gate'] != 1 or coefficients['comm'] != 1:
        raise AssertionError('Remaining defenses are not fully enabled')
    weights = {key: value.detach().clone() for key, value in mac.agent.state_dict().items()}
    for parameter in mac.agent.parameters():
        parameter.requires_grad_(False)
    collector = Collector(mac)
    handle = mac.agent.communication.message_recovery.register_forward_hook(collector.recovery_hook)
    original = mac.select_actions

    def select(batch, t_ep, t_env, bs=slice(None), test_mode=False):
        result = original(batch, t_ep, t_env, bs=bs, test_mode=test_mode)
        with torch.no_grad():
            collector.observe(batch, t_ep, bs)
            debug = mac.last_debug
            if variant == 'wo_recovery':
                valid = batch['neighbor_mask'][:, t_ep].bool()
                active = torch.zeros((batch.batch_size, 1, 1, 1), device=valid.device, dtype=torch.bool)
                active[bs] = True
                valid = valid & active
                bound = (1 - debug['posterior']).clamp(1e-6, 1 - 1e-6)
                attention = debug['attention_per_head']
                if (attention - bound).masked_fill(~valid, 0).max() > 2e-6:
                    raise AssertionError('Remaining native Key attention cap violated')
                if not (debug['key_risk_strength'] == 1).all():
                    raise AssertionError('Remaining Key cap is not fully enabled')
                if debug['recovery_alpha'].count_nonzero():
                    raise AssertionError('Removed Recovery modified message content')
                collector.mean('key_routing.safe_probability', bound, valid)
                collector.mean('key_routing.raw_attention_per_head', attention, valid)
            elif debug['posterior'].count_nonzero() or debug['edge_prob'].count_nonzero():
                raise AssertionError('Removed Trust produced nonneutral risk predictions')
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
        raise AssertionError('Frozen model accumulated weight gradients')
    mechanisms = collector.report()
    not_applicable = {}
    if variant == 'wo_trust':
        mechanisms['confusions'] = {}
        not_applicable['risk_f1'] = 'Trust removed; neutral zeros are not risk predictions.'
    else:
        not_applicable['recovery_quality'] = 'Recovery removed; candidate errors describe bypass inputs, not reconstructions.'
    mechanisms.update(weights_unchanged=True, labels_used_by_execution=False, variant=variant,
                      scenario=scenario, seed=args.seed, frozen_posthoc_adapter=False,
                      active_modules=mac.agent.communication_architecture()['active_modules'],
                      not_applicable=not_applicable)
    (logger.output / 'mechanisms.json').write_text(json.dumps(mechanisms, indent=2, allow_nan=False) + '\n')
    if scenario == 'pgd_joint':
        pgd.validate_audit(mac._diagnostic_audit)
        proof = mac._strong_search_proof
        if proof['environment_states'] <= 0 or proof['minimum_margin_gain'] < -1e-6:
            raise AssertionError('Strong search failed its five-step comparison')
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
