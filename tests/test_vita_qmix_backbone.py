from __future__ import annotations

import copy
import ast
import dataclasses
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "external/on-policy", ROOT, ROOT / "src", ROOT / "external/pymarl2/src"):
    sys.path.insert(0, str(entry))

from vita_qmix.bootstrap import pin_namespaces
pin_namespaces(ROOT)

import numpy as np
import torch
from components.episode_buffer import EpisodeBatch, ReplayBuffer
from controllers.n_controller import NMAC
from modules.agents.n_rnn_agent import NRNNAgent
from learners.nq_learner import NQLearner
from src.vita.agent import VITAAgent, VITAAgentConfig

from vita_qmix.agent import VITAQAgent
from vita_qmix.communication import VITACommunication
from vita_qmix.config import UPSTREAM, load_config, schedule, vita_config
from vita_qmix.controller import VITAMAC
from vita_qmix.events import EventSampler, directions, gather_senders, graph, transport
from vita_qmix.learner import VITALearner, full_episode_targets
from vita_qmix.main import evaluate, save_checkpoint
from vita_qmix.runner import MetadataParallelRunner, scheme_for


def fixture(batch_size=2, time=5, n=3):
    args = load_config("vita_qmix", "1o_2r_vs_4r", {"use_cuda": False, "activation_checkpoint": False})
    args.n_agents, args.n_actions, args.obs_shape, args.state_shape = n, 5, 12, 19
    args.max_neighbors = min(5, n - 1)
    info = dict(n_agents=n, n_actions=5, obs_shape=12, state_shape=19)
    scheme, groups, preprocess = scheme_for(info, args)
    batch = EpisodeBatch(scheme, groups, batch_size, time, preprocess=preprocess, device="cpu")
    sampler = EventSampler(args, batch_size, 71, "seen_random_joint")
    batch.update(sampler.start(np.ones((batch_size, n))), mark_filled=False)
    pos = np.tile(np.arange(n)[None, :, None], (batch_size, 1, 2)).astype(np.float32)
    alive = np.ones((batch_size, n), np.float32)
    ids, masks = graph(pos, alive, np.ones(batch_size), args.max_neighbors, 9)
    for t in range(time):
        batch.update(dict(obs=torch.randn(batch_size, n, 12), state=torch.randn(batch_size, 19),
                          avail_actions=torch.ones(batch_size, n, 5, dtype=torch.int),
                          actions=torch.zeros(batch_size, n, 1, dtype=torch.long),
                          reward=torch.randn(batch_size, 1), terminated=torch.zeros(batch_size, 1, dtype=torch.uint8),
                          positions=pos, alive=alive[..., None], positions_ready=np.ones((batch_size, 1)),
                          reset=np.full((batch_size, 1), t == 0), neighbor_ids=ids, neighbor_mask=masks,
                          **sampler.step(ids, masks)), ts=t)
    return args, batch, info


class Logger:
    class Console:
        def info(self, *args):
            pass
    console_logger = Console()
    def __init__(self):
        self.values = {}
    def log_stat(self, *args):
        self.values[args[0]] = float(args[1])


class BackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_import_paths_and_configuration(self):
        for name in ("controllers.n_controller", "modules.agents.n_rnn_agent", "learners.nq_learner", "envs.starcraft"):
            self.assertTrue(Path(importlib.import_module(name).__file__).resolve().is_relative_to(UPSTREAM))
        for map_name in ("MMM2", "1o_2r_vs_4r"):
            a = load_config("vita_qmix", map_name)
            self.assertEqual((a.rnn_hidden_dim, a.batch_size_run, a.batch_size, a.td_lambda), (64, 8, 128, 0.6))
            self.assertEqual(a.reference["vita_attack_adaptive_fraction"], 0)
        att = load_config("qmix_att", "1o_2r_vs_4r")
        self.assertEqual((att.agent, att.td_lambda, att.att_heads, att.att_embed_dim), ("att_rnn", 0.3, 4, 32))
        with self.assertRaises(ValueError):
            load_config("qmix_att", "MMM2", {"eval_scenario": "pgd_joint"})

    def test_schedule_matches_source_update_functions(self):
        from onpolicy.algorithms.r_vita.algorithm.rVITAPolicy import _comm_schedule_coeff, _schedule_coeff
        args, _, _ = fixture()
        for updates in (0, 1, 59, 60, 120, 180, 239, 240, 320, 360, 1000):
            s = schedule(args, updates * 3200)
            self.assertEqual(s["comm"], _comm_schedule_coeff(updates, 60, 120))
            self.assertEqual(s["gate"], _schedule_coeff(updates - 240, 120))
            self.assertAlmostEqual(s["trust"], .2 * _schedule_coeff(updates - 80, 80))

    def test_effective_configuration_matches_policy_source_mapping(self):
        args, _, _ = fixture()
        path = ROOT / "external/on-policy/onpolicy/algorithms/r_vita/algorithm/rVITAPolicy.py"
        tree = ast.parse(path.read_text())
        constructor = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id == "agent_cfg" for target in node.targets))
        context = dict(args=SimpleNamespace(**args.reference), self=SimpleNamespace(obs_dim=12, state_dim=19, action_dim=5))
        kwargs = {keyword.arg: eval(compile(ast.Expression(keyword.value), str(path), "eval"), context)
                  for keyword in constructor.keywords}
        expected = VITAAgentConfig(**kwargs)
        expected.max_neighbors = min(expected.max_neighbors, args.n_agents - 1)
        self.assertEqual(dataclasses.asdict(vita_config(args, 12, 19, 5)), dataclasses.asdict(expected))

    def test_no_comm_exact_native_qmix_outputs_and_gradients(self):
        args, batch, _ = fixture()
        args.communication = False
        vita = VITAMAC(batch.scheme, {"agents": args.n_agents}, args)
        native_args = copy.deepcopy(args)
        native_args.agent = "n_rnn"
        native = NMAC(batch.scheme, {"agents": args.n_agents}, native_args)
        native.agent.load_state_dict(vita.agent.q_core.state_dict())
        vita.init_hidden(batch.batch_size)
        native.init_hidden(batch.batch_size)
        native_outputs, vita_outputs = [], []
        for t in range(batch.max_seq_length):
            native_outputs.append(native.forward(batch, t))
            vita_outputs.append(vita.forward(batch, t))
            torch.testing.assert_close(native_outputs[-1], vita_outputs[-1], rtol=0, atol=0)
        torch.stack(native_outputs).sum().backward()
        torch.stack(vita_outputs).sum().backward()
        for p, q in zip(native.agent.parameters(), vita.agent.q_core.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)

    def test_source_communication_regression(self):
        args, batch, _ = fixture()
        cfg = vita_config(args, 12, 19, 5)
        adapter = VITACommunication(cfg).eval()
        # Source agent is instantiated only as a test oracle, never by the QMIX training path.
        original = VITAAgent(cfg).eval()
        for name in ("comm_encoder", "neighbor_norm", "trust_predictor", "temporal_sender_reputation",
                     "message_recovery", "receiver_threshold_router", "vib_gat"):
            getattr(original, name).load_state_dict(getattr(adapter, name).state_dict())
        original.set_comm_strength(1)
        original.set_trust_strength(.73)
        obs = batch["obs"][:, 0]
        ids = batch["neighbor_ids"][:, 0]
        k, b, n = ids.shape[-1], batch.batch_size, args.n_agents
        messages = adapter.encode(obs)
        data = {key: batch[key][:, 0] for key in ("neighbor_ids", "neighbor_mask", "edge_drop", "edge_corrupt", "alive", "direction_seed")}
        data.update(profile_epsilon=batch["profile_epsilon"], episode_node_mask=batch["episode_node_mask"])
        received, received_mask, labels = transport(messages, data)
        context = torch.randn(b * n, 128)
        prior = torch.full((b * n, k, 1), .24)
        flat = lambda x: x.reshape(b * n, k, x.shape[-1])
        comm, debug, _ = adapter(context, flat(received), flat(data["neighbor_mask"]), flat(received_mask), prior, .73)
        nd, ed = directions(data["direction_seed"], n, k, 128, "cpu")
        neighbor_seq = gather_senders(obs, ids).reshape(b * n, k, 1, 12)
        oracle = original._comm_forward(
            context, neighbor_seq, flat(data["neighbor_mask"]), flat(received_mask),
            flat(ed * data["edge_corrupt"]), None, flat(labels["node"]), prior, None,
            receiver_context=context, receiver_self_conf=torch.ones(b * n, 1),
            deterministic=True, training=False, node_attack_direction=flat(gather_senders(nd, ids)),
            attack_relative_epsilon=data["profile_epsilon"][:, None].expand(b, n, 1).reshape(b * n, 1, 1),
            collect_debug=True)
        torch.testing.assert_close(comm, oracle["comm_feat"], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(debug["attention"], oracle["edge_attention_weight"], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(debug["contribution"], oracle["edge_final_contribution"], rtol=2e-5, atol=2e-6)

    def test_no_comm_td_lambda_update_matches_official(self):
        args, batch, _ = fixture()
        args.communication = False
        migrated = VITAMAC(batch.scheme, {"agents": 3}, args)
        native_args = copy.deepcopy(args)
        native_args.agent = "n_rnn"
        official = NMAC(batch.scheme, {"agents": 3}, native_args)
        official.agent.load_state_dict(migrated.agent.q_core.state_dict())
        live_logger, official_logger = Logger(), Logger()
        ours = VITALearner(migrated, batch.scheme, live_logger, args)
        reference = NQLearner(official, batch.scheme, official_logger, native_args)
        reference.mixer.load_state_dict(ours.mixer.state_dict())
        reference.target_mixer.load_state_dict(ours.target_mixer.state_dict())
        result = ours.train(copy.deepcopy(batch), 1300000, 0)
        reference.train(copy.deepcopy(batch), 1300000, 0)
        self.assertAlmostEqual(result["loss_td"], official_logger.values["loss_td"], places=6)
        for name, value in ours.mac.agent.q_core.state_dict().items():
            torch.testing.assert_close(value, reference.mac.agent.state_dict()[name], rtol=2e-5, atol=2e-6)
        for name, value in ours.mixer.state_dict().items():
            torch.testing.assert_close(value, reference.mixer.state_dict()[name], rtol=2e-5, atol=2e-6)

    def test_local_q_does_not_read_global_state_or_non_neighbor_observation(self):
        args, batch, _ = fixture()
        batch["neighbor_mask"][:, :, 0] = 0
        changed = copy.deepcopy(batch)
        changed["state"].add_(1000)
        changed["obs"][:, :, 1:] += 1000
        mac = VITAMAC(batch.scheme, {"agents": 3}, args)
        mac.agent.eval()
        mac.t_env = 1300000
        mac.init_hidden(batch.batch_size)
        original = mac.forward(batch, 0)[:, 0]
        mac.init_hidden(batch.batch_size)
        modified = mac.forward(changed, 0)[:, 0]
        torch.testing.assert_close(original, modified, rtol=0, atol=0)

    def test_labels_do_not_change_inference(self):
        args, batch, _ = fixture()
        cfg = vita_config(args, 12, 19, 5)
        core = VITACommunication(cfg).eval()
        received = torch.randn(4, 2, 128)
        context = torch.randn(4, 128)
        valid, prior = torch.ones(4, 2, 1), torch.full((4, 2, 1), .2)
        labels = dict(clean=torch.randn_like(received), node=torch.zeros_like(valid), edge=torch.ones_like(valid), drop=torch.zeros_like(valid))
        ref, debug, _ = core(context, received, valid, valid, prior, 1)
        sup, changed, aux = core(context, received, valid, valid, prior, 1, labels)
        torch.testing.assert_close(ref, sup, rtol=0, atol=0)
        for key in ("posterior", "soft_gate", "contribution", "recovery_alpha"):
            torch.testing.assert_close(debug[key], changed[key], rtol=0, atol=0)
        self.assertIsNotNone(aux)

    def test_empty_and_not_ready_and_dead_graphs(self):
        positions = np.zeros((2, 3, 2), np.float32)
        ids, mask = graph(positions, np.ones((2, 3)), np.array([0, 1]), 5, 9)
        self.assertEqual(ids.shape, (2, 3, 2))
        self.assertEqual(mask[0].sum(), 0)
        self.assertEqual(mask[1].sum(), 6)
        ids, mask = graph(positions, np.array([[1, 0, 1], [0, 0, 0]]), np.ones(2), 5, 9)
        self.assertEqual(mask[0, 1].sum(), 0)
        self.assertEqual(mask[1].sum(), 0)
        args, batch, _ = fixture()
        mac = VITAMAC(batch.scheme, {"agents": 3}, args)
        mac.agent.eval()
        mac.t_env = 1200000
        batch["neighbor_mask"].zero_()
        mac.init_hidden(batch.batch_size)
        inputs = mac._build_inputs(batch, 0)
        expected = mac.agent.q_core(inputs, mac.hidden_states)[0]
        actual = mac.forward(batch, 0)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_profiles_scope_and_chord_budget(self):
        args, _, _ = fixture()
        sampler = EventSampler(args, 10000, 5, "mixed")
        self.assertAlmostEqual(float((sampler.scale == 0).mean()), .2, delta=.02)
        eps = sampler.epsilon[sampler.scale > 0]
        self.assertTrue(((eps >= .4) & (eps <= .8)).all())
        self.assertTrue((sampler.epsilon[sampler.scale == 0] == 0).all())
        args, batch, _ = fixture()
        data = {key: batch[key][:, 0] for key in ("neighbor_ids", "neighbor_mask", "edge_drop", "edge_corrupt", "alive", "direction_seed")}
        data.update(profile_epsilon=batch["profile_epsilon"], episode_node_mask=batch["episode_node_mask"])
        messages = torch.randn(2, 3, 128)
        received, mask, labels = transport(messages, data)
        repeated, _, _ = transport(messages, data)
        torch.testing.assert_close(received, repeated, rtol=0, atol=0)
        self.assertEqual(float((data["edge_drop"] * data["edge_corrupt"]).sum()), 0)
        node_pre = labels["clean"]
        gathered = gather_senders(messages, data["neighbor_ids"])
        selected = labels["node"].bool().expand_as(gathered)
        torch.testing.assert_close(node_pre[~selected], gathered[~selected], rtol=0, atol=0)
        torch.testing.assert_close(node_pre.norm(dim=-1), gathered.norm(dim=-1), rtol=2e-5, atol=2e-6)
        for b in range(2):
            for sender in range(3):
                occurrences = data["neighbor_ids"][b] == sender
                if occurrences.sum() > 1:
                    copies = node_pre[b][occurrences]
                    torch.testing.assert_close(copies[0], copies[1], rtol=0, atol=0)
        corrupt = data["edge_corrupt"].squeeze(-1).bool() & mask.squeeze(-1).bool()
        ratio = (received - node_pre).norm(dim=-1) / node_pre.norm(dim=-1).clamp_min(1e-6)
        torch.testing.assert_close(ratio[corrupt], torch.full_like(ratio[corrupt], .8), rtol=2e-5, atol=2e-6)

    def test_gaussian_transport_scope_and_l2_radius(self):
        _, batch, _ = fixture()
        data = {key: batch[key][:, 0] for key in (
            "neighbor_ids", "neighbor_mask", "edge_drop", "edge_corrupt", "alive", "direction_seed")}
        data.update(profile_epsilon=batch["profile_epsilon"], episode_node_mask=batch["episode_node_mask"])
        messages = torch.randn(2, 3, 128)
        received, mask, labels = transport(messages, data, "gaussian_joint")
        original = gather_senders(messages, data["neighbor_ids"])
        node_ratio = (labels["clean"] - original).norm(dim=-1) / original.norm(dim=-1)
        torch.testing.assert_close(node_ratio, labels["node"].squeeze(-1) * .8, rtol=2e-5, atol=2e-6)
        delivered = mask.squeeze(-1).bool()
        edge_ratio = (received - labels["clean"]).norm(dim=-1) / labels["clean"].norm(dim=-1)
        expected = data["edge_corrupt"].squeeze(-1) * .8
        torch.testing.assert_close(edge_ratio[delivered], expected[delivered], rtol=2e-5, atol=2e-6)
        self.assertEqual(float(received[~delivered].abs().sum()), 0)

    def test_evaluation_mode_and_clean_metadata(self):
        args, _, _ = fixture()
        mac = SimpleNamespace(agent=torch.nn.Linear(1, 1).train())
        row = dict(valid_edges=10, node_edges=0, drop_edges=0, corrupt_edges=0,
                   action_flips=0, agents=0, q_softmax_kl_sum=0, wins=[0] * 8, elapsed=1)
        def run(**kwargs):
            self.assertFalse(mac.agent.training)
            self.assertTrue(kwargs["test_mode"])
            return None, row
        runner = SimpleNamespace(mac=mac, batch_size=8, t_env=12345, args=args, run=run)
        logged = []
        report = evaluate(runner, 8, "clean", SimpleNamespace(write=logged.append))
        self.assertEqual((report["epsilon"], report["scale"], report["episodes"]), (0, 0, 8))
        self.assertEqual(logged, [report])

    def test_reputation_reset_neighbor_ids_target_and_replay(self):
        args, batch, _ = fixture()
        online = VITAMAC(batch.scheme, {"agents": 3}, args)
        target = copy.deepcopy(online)
        online.agent.eval()
        target.agent.eval()
        online.t_env = target.t_env = 1300000
        online.init_hidden(batch.batch_size)
        target.init_hidden(batch.batch_size)
        first = []
        for t in range(batch.max_seq_length):
            a, b = online.forward(batch, t), target.forward(batch, t)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(online.reputation, target.reputation, rtol=0, atol=0)
            self.assertFalse(online.reputation.requires_grad)
            first.append(a.detach())
        online.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            torch.testing.assert_close(online.forward(batch, t), first[t], rtol=0, atol=0)
        shuffled = copy.deepcopy(batch)
        for key in ("neighbor_ids", "neighbor_mask", "edge_drop", "edge_corrupt"):
            shuffled[key][:, 1:] = shuffled[key][:, 1:].flip(3)
        # Clean replay makes order an index-only change (edge directions cannot be reordered as seeds).
        batch["profile_epsilon"].zero_()
        shuffled["profile_epsilon"].zero_()
        batch["edge_drop"].zero_()
        shuffled["edge_drop"].zero_()
        online.init_hidden(batch.batch_size)
        target.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            torch.testing.assert_close(online.forward(batch, t), target.forward(shuffled, t), rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(online.reputation, target.reputation, rtol=2e-5, atol=2e-6)
        with self.assertRaises(ValueError):
            online.init_hidden(batch.batch_size)
            online.forward(batch[:, 1:], 0)

    def test_padding_bootstrap_actions_and_aux_gradients(self):
        args, batch, _ = fixture(time=5)
        # One shorter time-limit episode: its bootstrap Q still receives communication.
        batch["filled"][0, 3:] = 0
        batch["neighbor_mask"][0, 3:] = 0
        mac = VITAMAC(batch.scheme, {"agents": 3}, args)
        learner = VITALearner(mac, batch.scheme, Logger(), args)
        before = {key: value.clone() for key, value in mac.agent.state_dict().items()}
        result = learner.train(batch, 1300000, 201)
        self.assertTrue(np.isfinite(list(result.values())).all())
        for prefix in ("q_core", "context_projection", "comm_projection", "communication.comm_encoder",
                       "communication.trust_predictor", "communication.message_recovery",
                       "communication.receiver_threshold_router", "communication.vib_gat"):
            self.assertTrue(any(not torch.equal(before[key], value) for key, value in mac.agent.state_dict().items() if key.startswith(prefix)), prefix)
        for parameter in list(learner.target_mac.parameters()) + list(learner.target_mixer.parameters()):
            self.assertIsNone(parameter.grad)
            self.assertFalse(parameter.requires_grad)
        for key, value in mac.agent.state_dict().items():
            torch.testing.assert_close(value, learner.target_mac.agent.state_dict()[key], rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as path:
            learner.save_models(path)
            clone = VITALearner(VITAMAC(batch.scheme, {"agents": 3}, args), batch.scheme, Logger(), args)
            clone.load_models(path)
            for key, value in learner.target_mixer.state_dict().items():
                torch.testing.assert_close(value, clone.target_mixer.state_dict()[key], rtol=0, atol=0)
            self.assertEqual(clone.t_env, 1300000)
            self.assertFalse(json.loads((Path(path) / "training_state.json").read_text())["strict_resume"])
        mac.agent.eval()
        mac.init_hidden(batch.batch_size)
        batch["avail_actions"].zero_()
        batch["avail_actions"][..., 2] = 1
        chosen = mac.select_actions(batch, 0, 1300000, test_mode=True)
        self.assertTrue((chosen == 2).all())

    def test_activation_checkpoint_same_output_and_gradients(self):
        args, batch, _ = fixture()
        first = VITAMAC(batch.scheme, {"agents": 3}, args)
        second = copy.deepcopy(first)
        second.args = copy.deepcopy(args)
        second.args.activation_checkpoint = True
        for mac in (first, second):
            mac.agent.train()
            mac.t_env, mac.supervise, mac.learning = 1300000, True, True
            mac.init_hidden(batch.batch_size)
        torch.manual_seed(101)
        out_one = torch.stack([first.forward(batch, t) for t in range(batch.max_seq_length)], 1)
        loss_one = out_one.sum() + first.auxiliary_loss()
        loss_one.backward()
        torch.manual_seed(101)
        out_two = torch.stack([second.forward(batch, t) for t in range(batch.max_seq_length)], 1)
        loss_two = out_two.sum() + second.auxiliary_loss()
        loss_two.backward()
        torch.testing.assert_close(out_one, out_two, rtol=0, atol=0)
        for (name, p), (_, q) in zip(first.agent.named_parameters(), second.agent.named_parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-6, msg=name)

    def test_q_based_pgd_runs_without_parameter_grads(self):
        args, batch, _ = fixture()
        args.pgd_steps = 2
        mac = VITAMAC(batch.scheme, {"agents": 3}, args)
        mac.agent.eval()
        mac.t_env = 1300000
        mac.attack_kind = "pgd_joint"
        mac.init_hidden(batch.batch_size)
        with torch.no_grad():
            out = mac.forward(batch, 0)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(np.isfinite(list(mac.last_pgd.values())).all())
        self.assertTrue(all(parameter.grad is None for parameter in mac.parameters()))

    def test_time_limit_bootstrap_not_padding(self):
        args, _, _ = fixture()
        args.gamma, args.td_lambda = .99, .6
        reward = torch.zeros(2, 4, 1)
        term = torch.zeros_like(reward)
        mask = torch.tensor([[[1], [1], [0], [0]], [[1], [1], [1], [1]]]).float()
        target_q = torch.ones(2, 5, 1)
        target_q[0, 2] = 7
        ref = full_episode_targets(reward, term, mask, target_q, args)
        changed = target_q.clone()
        changed[0, 3:] = 10000
        torch.testing.assert_close(ref, full_episode_targets(reward, term, mask, changed, args), rtol=0, atol=0)
        self.assertAlmostEqual(float(ref[0, 1]), .99 * 7, places=5)
        term[0, 1] = 1
        dead = full_episode_targets(reward, term, mask, target_q, args)
        self.assertEqual(float(dead[0, 1]), 0)

    def test_pgd_counts_only_selected_live_agents_with_alternatives(self):
        args, batch, _ = fixture()
        args.pgd_steps = 2
        batch["avail_actions"][0, 0, 0, 1:] = 0
        batch["alive"][0, 0, 1] = 0
        mac = VITAMAC(batch.scheme, {"agents": 3}, args)
        mac.agent.eval()
        mac.attack_kind = "pgd_joint"
        mac.init_hidden(batch.batch_size)
        with torch.no_grad():
            actions = mac.select_actions(batch, 0, 1300000, bs=[0], test_mode=True)
        self.assertEqual(actions.shape, (1, 3))
        self.assertEqual(mac.last_pgd["agents"], 1)
        self.assertTrue(np.isfinite(list(mac.last_pgd.values())).all())
        self.assertTrue(all(parameter.grad is None for parameter in mac.parameters()))

    def test_warmup_shortcut_matches_full_path_and_gradients(self):
        args, _, _ = fixture()
        cfg = vita_config(args, 12, 19, 5)
        first = VITACommunication(cfg).eval()
        second = copy.deepcopy(first).eval()
        context, message = torch.randn(4, 128), torch.randn(4, 2, 128)
        sender, prior = torch.ones(4, 2, 1), torch.full((4, 2, 1), .2)
        sender[0, 0] = 0
        received_mask = sender.clone()
        received_mask[1, 0] = 0
        received_mask[2] = 0
        labels = dict(clean=message, node=torch.zeros_like(sender), edge=torch.zeros_like(sender),
                      drop=sender - received_mask)
        context_one, context_two = context.clone().requires_grad_(True), context.clone().requires_grad_(True)
        raw_one = (message * received_mask).detach().requires_grad_(True)
        raw_two = raw_one.detach().clone().requires_grad_(True)
        shortcut, debug, _ = first(context_one, raw_one, sender, received_mask, prior, 0)
        full, reference, _ = second(context_two, raw_two, sender, received_mask, prior, 0, labels)
        torch.testing.assert_close(shortcut, full, rtol=0, atol=0)
        torch.testing.assert_close(debug["posterior"], reference["posterior"], rtol=0, atol=0)
        shortcut.sum().backward()
        full.sum().backward()
        torch.testing.assert_close(context_one.grad, context_two.grad, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(raw_one.grad, raw_two.grad, rtol=2e-5, atol=2e-6)
        for (name, p), (_, q) in zip(first.named_parameters(), second.named_parameters()):
            if p.grad is not None and q.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-6, msg=name)

    def test_native_checkpoint_creates_directory_and_saves_targets(self):
        args, batch, _ = fixture()
        args.communication = False
        for agent_name in ("n_rnn", "att_rnn"):
            args.agent, args.att_heads, args.att_embed_dim = agent_name, 4, 32
            mac = NMAC(batch.scheme, {"agents": args.n_agents}, args)
            learner = NQLearner(mac, batch.scheme, Logger(), args)
            with tempfile.TemporaryDirectory() as directory:
                runner = SimpleNamespace(t_env=12345, args=args)
                path = save_checkpoint(learner, runner, Path(directory), 7, 56)
                self.assertEqual(path.name, "12345")
                for name in ("agent.th", "mixer.th", "opt.th", "target_agent.th", "target_mixer.th", "training_state.json"):
                    self.assertTrue((path / name).is_file(), name)
                state = json.loads((path / "training_state.json").read_text())
                self.assertEqual((state["t_env"], state["updates"], state["episodes"]), (12345, 7, 56))
                self.assertFalse(state["strict_resume"])
                torch.testing.assert_close(next(iter(torch.load(path / "target_agent.th", weights_only=True).values())),
                                           next(iter(learner.target_mac.agent.state_dict().values())), rtol=0, atol=0)

    def test_training_rng_independent_of_evaluation(self):
        args, _, _ = fixture()
        runners = [MetadataParallelRunner.__new__(MetadataParallelRunner) for _ in range(2)]
        for runner in runners:
            runner.args = args
            runner.train_runs = runner.eval_runs = 0
        first, second = runners
        self.assertEqual(first.attack_seed(False), second.attack_seed(False))
        for _ in range(20):
            first.attack_seed(True)
        self.assertEqual(first.attack_seed(False), second.attack_seed(False))

    def test_reputation_updates_match_source_runner_including_drops(self):
        from onpolicy.runner.shared.smac_runner import SMACRunner
        args, batch, _ = fixture()
        mac = VITAMAC(batch.scheme, {"agents": 3}, args)
        mac.agent.eval()
        mac.t_env = 1300000
        mac.init_hidden(batch.batch_size)
        source = SMACRunner.__new__(SMACRunner)
        source.num_agents, source.n_rollout_threads = 3, batch.batch_size
        source._vita_reputation_initial = .2
        source._vita_reputation_stay_attacked, source._vita_reputation_attack_onset = .98, .005
        source._vita_temporal_reputation_enable = True
        source._vita_train_sender_reputation = source._vita_new_sender_reputation(batch.batch_size)
        for t in range(batch.max_seq_length):
            source._vita_predict_sender_reputation()
            prior = source._vita_gather_sender_reputation(batch["neighbor_ids"][:, t].numpy())
            expected = mac.prepare_step(batch, t)[3].detach().numpy()
            np.testing.assert_allclose(prior, expected, rtol=2e-6, atol=2e-7)
            mac.forward(batch, t)
            source._vita_update_sender_reputation(batch["neighbor_ids"][:, t].numpy(),
                                                  mac.last_debug["received_mask"].numpy(),
                                                  mac.last_debug["posterior"].detach().numpy())
            np.testing.assert_allclose(source._vita_train_sender_reputation,
                                       mac.reputation.detach().numpy()[..., 0], rtol=2e-6, atol=2e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
