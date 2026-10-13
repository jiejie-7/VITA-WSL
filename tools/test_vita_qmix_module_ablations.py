"""Regression checks for the three controlled scalar-defense ablations."""
import copy
import importlib.util
import math
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('native_ablation_fixture', ROOT / 'tools/test_vita_qmix_native_attention.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
torch = fixture.torch
from vita_qmix.communication import VITACommunication

VARIANTS = {
    'wo_sender_reputation': {'vita_sender_reputation_mode': 'off', 'vita_enable_temporal_sender_reputation': False},
    'wo_temporal_reputation': {'vita_sender_reputation_mode': 'instant', 'vita_enable_temporal_sender_reputation': False},
    'wo_edge_trust': {'vita_disable_edge_trust': True},
}


def close_tree(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            close_tree(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            close_tree(x, y)
    else:
        assert a == b


class ModuleAblationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7101)
        self.args, self.batch, self.full = fixture.fixture()
        self.args.reference['vita_sender_reputation_mode'] = 'temporal'
        self.args.reference['vita_enable_temporal_sender_reputation'] = True
        self.r, self.k, self.d = 6, 2, self.full.agent.message_dim
        self.context = torch.randn(self.r, self.full.agent.cfg.hidden_dim)
        self.received = torch.randn(self.r, self.k, self.d)
        self.valid = torch.ones(self.r, self.k, 1)
        self.mask = self.valid.clone()
        self.mask[0, 0] = 0
        self.received[0, 0] = 0
        self.prior = torch.full_like(self.mask, .25)
        self.labels = dict(node=torch.zeros_like(self.mask), edge=torch.zeros_like(self.mask),
                           drop=1 - self.mask, clean=torch.randn_like(self.received))
        self.labels['node'][1, 0] = 1
        self.labels['edge'][2, 0] = 1

    def build(self, variant=None):
        args = copy.deepcopy(self.args)
        if variant:
            args.reference.update(VARIANTS[variant])
        torch.manual_seed(918)
        mac = fixture.VITAMAC(self.batch.scheme, {'agents': args.n_agents}, args)
        return args, mac

    def forward(self, defense, supervised=True, strength=1., prior=None):
        return defense(self.context, self.received, self.valid, self.mask,
                       self.prior if prior is None else prior, strength,
                       self.labels if supervised else None)

    def test_full_output_loss_and_gradients_unchanged_from_saved_source(self):
        backup = Path(os.environ['VITA_ABLATION_BEFORE_SOURCE'])
        old = {}
        for name in ('communication', 'native_attention'):
            spec = importlib.util.spec_from_file_location('vita_qmix.' + name + '_before_ablation', backup / (name + '.py'))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            old[name] = module
        old['native_attention'].NativeMessageDefense.auxiliary_loss = old['communication'].VITACommunication.auxiliary_loss
        _, full = self.build()
        cfg = full.agent.cfg
        pairs = [(full.agent.communication, old['native_attention'].NativeMessageDefense(cfg, self.d)),
                 (VITACommunication(cfg, self.d), old['communication'].VITACommunication(cfg, self.d))]
        for current, previous in pairs:
            if isinstance(current, VITACommunication):
                self.received = torch.randn(self.r, self.k, cfg.hidden_dim)
                self.received[0, 0] = 0
                self.labels['clean'] = torch.randn_like(self.received)
            previous.load_state_dict(current.state_dict())
            current.eval()
            previous.eval()
            for supervised, strength in ((False, 0.), (False, .6), (True, .6), (True, 1.)):
                close_tree(self.forward(current, supervised, strength), self.forward(previous, supervised, strength))
            current.zero_grad(set_to_none=True)
            previous.zero_grad(set_to_none=True)
            out, ref = self.forward(current), self.forward(previous)
            loss, baseline = current.auxiliary_loss([out[-1]], 1.), previous.auxiliary_loss([ref[-1]], 1.)
            close_tree(loss, baseline)
            loss.backward()
            baseline.backward()
            for name, parameter in current.named_parameters():
                close_tree(parameter.grad, dict(previous.named_parameters())[name].grad)

    def test_variants_keep_initial_weights_and_labels_out_of_execution(self):
        _, full = self.build()
        for variant in VARIANTS:
            _, mac = self.build(variant)
            close_tree(full.agent.state_dict(), mac.agent.state_dict())
            defense = mac.agent.communication.eval()
            plain, supervised = self.forward(defense, False), self.forward(defense)
            close_tree(plain[:5], supervised[:5])
            different_labels = copy.deepcopy(self.labels)
            different_labels['node'] = 1 - different_labels['node']
            different_labels['edge'] = 1 - different_labels['edge']
            different_labels['clean'] *= 100
            changed = defense(self.context, self.received, self.valid, self.mask, self.prior,
                              1., different_labels)
            close_tree(plain[:5], changed[:5])

    def test_temporal_ablation_uses_instant_evidence_not_history(self):
        _, mac = self.build('wo_temporal_reputation')
        defense = mac.agent.communication.eval()
        self.assertEqual(defense.temporal_sender_reputation.mode, 'instant')
        close_tree(self.forward(defense, prior=self.prior * .1),
                   self.forward(defense, prior=self.prior * 3.))
        out = self.forward(defense)
        self.assertGreater(out[4]['posterior'].std().item(), 0)
        defense.auxiliary_loss([out[-1]], 1.).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in defense.trust_predictor.node_head.parameters()))

    def test_sender_ablation_removes_node_path_and_dedicated_losses_only(self):
        _, mac = self.build('wo_sender_reputation')
        defense = mac.agent.communication.eval()
        self.assertEqual(defense.temporal_sender_reputation.mode, 'off')
        original = self.forward(defense)
        original_loss = defense.auxiliary_loss([original[-1]], 1.)
        with torch.no_grad():
            for p in defense.trust_predictor.node_head.parameters():
                p.add_(100)
        changed = self.forward(defense, prior=self.prior * 3.)
        close_tree(original, changed)
        close_tree(original_loss, defense.auxiliary_loss([changed[-1]], 1.))
        weight = defense.cfg.reputation_brier_weight
        defense.cfg.reputation_brier_weight = 1000
        close_tree(original_loss, defense.auxiliary_loss([changed[-1]], 1.))
        defense.cfg.reputation_brier_weight = weight
        original_loss.backward()
        self.assertTrue(all(p.grad is None for p in defense.trust_predictor.node_head.parameters()))
        for prefix in ('trust_predictor.malicious_head.', 'message_recovery.', 'receiver_threshold_router.'):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for name, p in defense.named_parameters() if name.startswith(prefix)), prefix)

    def test_edge_ablation_has_no_hidden_edge_path_but_can_repair_drop(self):
        _, mac = self.build('wo_edge_trust')
        defense = mac.agent.communication.eval()
        self.assertFalse(defense.cfg.enable_edge_trust)
        original = self.forward(defense)
        self.assertEqual(original[4]['edge_prob'].count_nonzero().item(), 0)
        self.assertEqual(original[4]['recovery_alpha'][self.mask.bool()].count_nonzero().item(), 0)
        self.assertGreater(original[4]['recovery_alpha'][0, 0].item(), 0)
        self.assertGreater(original[1][0, 0].item(), 0)
        original_loss = defense.auxiliary_loss([original[-1]], 1.)
        with torch.no_grad():
            for head in (defense.trust_predictor.preliminary_edge_head, defense.trust_predictor.malicious_head):
                for p in head.parameters():
                    p.add_(100)
        changed = self.forward(defense)
        # Raw unused logits may change, but no execution result or loss may change.
        close_tree(original[:5], changed[:5])
        close_tree(original_loss, defense.auxiliary_loss([changed[-1]], 1.))
        original_loss.backward()
        for head in (defense.trust_predictor.preliminary_edge_head, defense.trust_predictor.malicious_head):
            self.assertTrue(all(p.grad is None for p in head.parameters()))
        for prefix in ('trust_predictor.node_head.', 'message_recovery.', 'receiver_threshold_router.'):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for name, p in defense.named_parameters() if name.startswith(prefix)), prefix)
        fast = self.forward(defense, False, 0.)
        self.assertEqual(fast[4]['edge_prob'].count_nonzero().item(), 0)

    def test_each_variant_has_finite_replay_update_and_unchanged_removed_heads(self):
        for variant in VARIANTS:
            args, mac = self.build(variant)
            learner = fixture.VITALearner(mac, self.batch.scheme, fixture.fixture_module.Logger(), args)
            before = {name: p.detach().clone() for name, p in mac.agent.named_parameters()}
            stats = learner.train(copy.deepcopy(self.batch), 1300000, 0)
            self.assertTrue(all(math.isfinite(value) for value in stats.values()))
            self.assertTrue(any(not torch.equal(before[name], p) for name, p in mac.agent.named_parameters()
                                if name.startswith('q_core.')))
            prefixes = ()
            if variant == 'wo_sender_reputation':
                prefixes = ('communication.trust_predictor.node_head.', 'communication.trust_predictor.node_posterior_net.')
            elif variant == 'wo_edge_trust':
                prefixes = ('communication.trust_predictor.preliminary_edge_head.', 'communication.trust_predictor.malicious_head.')
            for name, p in mac.agent.named_parameters():
                if name.startswith(prefixes) and prefixes:
                    self.assertTrue(torch.equal(before[name], p), name)


if __name__ == '__main__':
    unittest.main(verbosity=2)
