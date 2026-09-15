import math
import unittest

import torch

from src.vita.components.vib_gat import VIBGATLayer


def _make_layer(mode: str) -> VIBGATLayer:
    layer = VIBGATLayer(
        hidden_dim=2,
        latent_dim=2,
        kl_beta=0.0,
        bias_coef=1.0,
        trust_attention_mode=mode,
    )
    with torch.no_grad():
        for projection in (layer.query_proj, layer.key_proj, layer.value_proj, layer.out_proj):
            projection.weight.copy_(torch.eye(2))
            projection.bias.zero_()
        for module in layer.bias_mlp:
            if isinstance(module, torch.nn.Linear):
                module.weight.zero_()
                module.bias.zero_()
    return layer


def _inputs():
    self_feat = torch.tensor([[1.0, 0.0]])
    messages = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    valid_mask = torch.ones(1, 2, 1)
    return self_feat, messages, valid_mask


def test_legacy_mode_preserves_trust_conditioned_double_gating():
    layer = _make_layer("legacy_coupled")
    self_feat, messages, valid_mask = _inputs()
    trust_mask = torch.tensor([[[0.25], [1.0]]])
    gate = torch.tensor([[[0.5], [1.0]]])

    output = layer.aggregate_messages(
        self_feat,
        messages,
        trust_mask,
        gate,
        recv_features=messages,
        valid_mask=torch.zeros_like(valid_mask),
    )

    content_logits = torch.tensor([1.0 / math.sqrt(2.0), 0.0])
    logits = content_logits + torch.log(trust_mask.view(-1))
    attention = torch.softmax(logits, dim=0) * gate.view(-1)
    attention = attention / attention.sum()
    expected = torch.tensor(
        [[attention[0] * gate[0, 0, 0], attention[1] * gate[0, 1, 0]]]
    )
    torch.testing.assert_close(output, expected)


def test_decoupled_gate_is_applied_once_after_content_attention():
    layer = _make_layer("decoupled_value_gate")
    self_feat, messages, valid_mask = _inputs()
    gate = torch.tensor([[[1.0], [0.25]]])
    trust_mask = torch.tensor([[[0.01], [0.99]]])

    output = layer.aggregate_messages(
        self_feat,
        messages,
        trust_mask,
        gate,
        recv_features=messages,
        valid_mask=valid_mask,
    )

    content_logits = torch.tensor([1.0 / math.sqrt(2.0), 0.0])
    alpha = torch.softmax(content_logits, dim=0)
    expected = torch.tensor([[alpha[0], alpha[1] * 0.25]])
    torch.testing.assert_close(output, expected)


def test_empty_neighborhood_does_not_emit_out_proj_bias():
    layer = _make_layer("legacy_coupled")
    with torch.no_grad():
        layer.out_proj.bias.fill_(3.0)
    self_feat, messages, _ = _inputs()
    empty_mask = torch.zeros(1, 2, 1)

    output = layer.aggregate_messages(
        self_feat,
        messages,
        empty_mask,
        empty_mask,
        recv_features=messages,
    )

    torch.testing.assert_close(output, torch.zeros_like(output))


def test_decoupled_attention_ignores_trust_prior():
    layer = _make_layer("decoupled_value_gate")
    self_feat, messages, valid_mask = _inputs()
    gate = torch.tensor([[[0.8], [0.4]]])

    low_high = layer.aggregate_messages(
        self_feat,
        messages,
        torch.tensor([[[0.01], [0.99]]]),
        gate,
        recv_features=messages,
        valid_mask=valid_mask,
    )
    high_low = layer.aggregate_messages(
        self_feat,
        messages,
        torch.tensor([[[0.99], [0.01]]]),
        gate,
        recv_features=messages,
        valid_mask=valid_mask,
    )

    torch.testing.assert_close(low_high, high_low)


def test_decoupled_valid_mask_excludes_unavailable_sender():
    layer = _make_layer("decoupled_value_gate")
    self_feat, messages, _ = _inputs()
    valid_mask = torch.tensor([[[1.0], [0.0]]])

    output = layer.aggregate_messages(
        self_feat,
        messages,
        torch.ones_like(valid_mask),
        torch.ones_like(valid_mask),
        recv_features=messages,
        valid_mask=valid_mask,
    )

    torch.testing.assert_close(output, torch.tensor([[1.0, 0.0]]))


def test_decoupled_zero_gates_produce_zero_communication():
    layer = _make_layer("decoupled_value_gate")
    self_feat, messages, valid_mask = _inputs()

    output = layer.aggregate_messages(
        self_feat,
        messages,
        torch.ones_like(valid_mask),
        torch.zeros_like(valid_mask),
        recv_features=messages,
        valid_mask=valid_mask,
    )

    torch.testing.assert_close(output, torch.zeros_like(self_feat))


def test_decoupled_gate_does_not_change_attention_gradient():
    layer = _make_layer("decoupled_value_gate")
    self_feat, messages, valid_mask = _inputs()
    gate = torch.tensor([[[0.8], [0.4]]], requires_grad=True)

    output = layer.aggregate_messages(
        self_feat,
        messages,
        torch.ones_like(valid_mask),
        gate,
        recv_features=messages,
        valid_mask=valid_mask,
    )
    output.sum().backward()

    content_logits = torch.tensor([1.0 / math.sqrt(2.0), 0.0])
    expected_gradient = torch.softmax(content_logits, dim=0).view(1, 2, 1)
    torch.testing.assert_close(gate.grad, expected_gradient)


def test_attention_debug_preserves_output_and_returns_edge_diagnostics():
    layer = _make_layer("legacy_coupled")
    self_feat, messages, valid_mask = _inputs()
    gate = torch.tensor([[[0.8], [0.4]]])
    trust_mask = torch.tensor([[[0.25], [1.0]]])

    plain = layer.aggregate_messages(
        self_feat,
        messages,
        trust_mask,
        gate,
        recv_features=messages,
        valid_mask=valid_mask,
    )
    debug_output, debug = layer.aggregate_messages(
        self_feat,
        messages,
        trust_mask,
        gate,
        recv_features=messages,
        valid_mask=valid_mask,
        return_debug=True,
    )

    torch.testing.assert_close(debug_output, plain)
    assert debug["edge_attention_weight"].shape == (1, 2, 1)
    assert debug["edge_final_contribution"].shape == (1, 2, 1)
    assert debug["edge_value_contribution"].shape == (1, 2, 1)
    assert debug["attention_entropy_per_receiver"].shape == (1, 1)
    torch.testing.assert_close(
        debug["edge_attention_weight"].sum(dim=1), torch.ones(1, 1)
    )
    torch.testing.assert_close(
        debug["edge_final_contribution"],
        debug["edge_attention_weight"] * gate,
    )


def test_decoupled_mode_requires_explicit_valid_mask():
    layer = _make_layer("decoupled_value_gate")
    self_feat, messages, valid_mask = _inputs()

    try:
        layer.aggregate_messages(
            self_feat,
            messages,
            torch.ones_like(valid_mask),
            torch.ones_like(valid_mask),
            recv_features=messages,
        )
    except ValueError as exc:
        if "valid_mask is required" not in str(exc):
            raise AssertionError(f"unexpected error: {exc}") from exc
    else:
        raise AssertionError("decoupled mode accepted a missing valid_mask")


def test_self_token_absorbs_attention_when_all_messages_are_untrusted():
    layer = _make_layer("legacy_coupled")
    self_feat, messages, valid_mask = _inputs()

    output, debug = layer.aggregate_messages(
        self_feat,
        messages,
        torch.full_like(valid_mask, 1e-4),
        valid_mask,
        recv_features=messages,
        valid_mask=valid_mask,
        self_token_logit=torch.zeros(1, 1),
        return_debug=True,
    )

    self_weight = debug["self_attention_weight"]
    message_weight = debug["edge_attention_weight"].sum(dim=1)
    assert float(self_weight.item()) > 0.99
    torch.testing.assert_close(
        self_weight + message_weight,
        torch.ones_like(self_weight),
    )
    assert float(output.norm().item()) < 1e-3


def test_self_token_handles_no_valid_neighbors_without_nan():
    layer = _make_layer("legacy_coupled")
    self_feat, messages, valid_mask = _inputs()
    no_neighbors = torch.zeros_like(valid_mask)

    output, debug = layer.aggregate_messages(
        self_feat,
        messages,
        torch.ones_like(valid_mask),
        no_neighbors,
        recv_features=messages,
        valid_mask=no_neighbors,
        self_token_logit=torch.zeros(1, 1),
        return_debug=True,
    )

    torch.testing.assert_close(output, torch.zeros_like(output))
    torch.testing.assert_close(
        debug["self_attention_weight"],
        torch.ones(1, 1),
    )
    assert torch.isfinite(debug["attention_entropy_per_receiver"]).all()


def load_tests(loader, tests, pattern):
    del loader, tests, pattern
    suite = unittest.TestSuite()
    for test_func in (
        test_legacy_mode_preserves_trust_conditioned_double_gating,
        test_empty_neighborhood_does_not_emit_out_proj_bias,
        test_decoupled_gate_is_applied_once_after_content_attention,
        test_decoupled_attention_ignores_trust_prior,
        test_decoupled_valid_mask_excludes_unavailable_sender,
        test_decoupled_zero_gates_produce_zero_communication,
        test_decoupled_gate_does_not_change_attention_gradient,
        test_attention_debug_preserves_output_and_returns_edge_diagnostics,
        test_self_token_absorbs_attention_when_all_messages_are_untrusted,
        test_self_token_handles_no_valid_neighbors_without_nan,
        test_decoupled_mode_requires_explicit_valid_mask,
    ):
        suite.addTest(unittest.FunctionTestCase(test_func))
    return suite


if __name__ == "__main__":
    unittest.main()
