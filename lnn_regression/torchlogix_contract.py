"""Opt-in checks for the feat-regression-qat TorchLogix branch."""

import unittest

import torch
from torchlogix import Circuit
from torchlogix.layers import GroupSum, LogicConv2d


class RegressionContract(unittest.TestCase):
    def test_per_group_sum_still_exports(self):
        model = GroupSum(2, tau=[2.0, 4.0], beta=[-2.0, 3.0])
        inputs = torch.tensor([[True, True, False, True], [False, False, True, True]])
        expected = torch.tensor([[0.0, 1.0], [-1.0, 1.25]])
        torch.testing.assert_close(model(inputs), expected)
        torch.testing.assert_close(Circuit.from_model(model, input_shape=(4,))(inputs), expected)

    def test_weighted_reduction_codes_gradients_and_round_trip(self):
        from torchlogix.layers import FixedPointWeightedReduction

        def make():
            return FixedPointWeightedReduction(4, 2, weight_bits=8, fractional_bits=[2, -1], device="cpu")

        layer = make()
        self.assertIsInstance(layer.weight, torch.nn.Parameter)
        self.assertIsInstance(layer.bias, torch.nn.Parameter)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[0.125, 0.375, -0.375, 40.0], [-300., 3., 1., -5.]]))
            layer.bias.copy_(torch.tensor([32.375, -257.]))
        codes, bias, frac = layer.integer_parameters()
        torch.testing.assert_close(codes, torch.tensor([[0, 2, -2, 127], [-127, 2, 0, -2]]))
        torch.testing.assert_close(bias, torch.tensor([130, -128]))
        torch.testing.assert_close(frac, torch.tensor([2, -1]))

        inputs = torch.tensor([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]], requires_grad=True)
        expected = torch.ldexp((inputs.detach().long() @ codes.T + bias).float(), -frac)
        torch.testing.assert_close(layer(inputs), expected)
        layer(inputs).sum().backward()
        for grad in (inputs.grad, layer.weight.grad, layer.bias.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

        restored = make().eval()
        restored.load_state_dict(layer.state_dict())
        torch.testing.assert_close(restored(inputs.bool()), expected)

    def test_convolution_warm_start_gradient_rewire_and_export(self):
        torch.manual_seed(42)
        opts = dict(in_dim=(5, 3), channels=2, num_kernels=2, tree_depth=2,
                    receptive_field_size=(3, 2), stride=1, padding=0,
                    parametrization_kwargs={"forward_sampling": "hard"})

        def make_learnable():
            return LogicConv2d(**opts, connections="learnable", connections_kwargs={"temperature": 1.0})

        fixed = LogicConv2d(**opts).eval()
        layer = make_learnable()
        layer.tree_weights.load_state_dict(fixed.tree_weights.state_dict())
        wiring = layer.connections
        wiring.initialize_from_fixed(fixed.connections)
        torch.testing.assert_close(wiring.resolve_connections(), fixed.connections.indices[0])
        self.assertIsInstance(wiring.connection_logits, torch.nn.Parameter)
        self.assertEqual(tuple(wiring.connection_logits.shape), (2, 2, 2, 12))
        inputs = torch.randint(0, 2, (16, 2, 5, 3)).float().requires_grad_(True)
        torch.testing.assert_close(layer.eval()(inputs), fixed(inputs))

        training = layer.train()(inputs)
        torch.testing.assert_close(training, fixed(inputs), rtol=0, atol=0)
        training.sum().backward()
        grad = wiring.connection_logits.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)
        self.assertIsNotNone(inputs.grad)
        self.assertGreater(inputs.grad.abs().sum().item(), 0)

        # Force new wiring, using the last (row, column, channel) local candidate.
        with torch.no_grad():
            wiring.connection_logits.zero_()
            wiring.connection_logits[..., -1] = 4.0
        resolved = wiring.resolve_connections()
        for pos, (row, col) in enumerate((r, c) for r in range(3) for c in range(2)):
            expected_coords = torch.tensor([row + 2, col + 1, 1]).expand_as(resolved[:, :, pos])
            torch.testing.assert_close(resolved[:, :, pos], expected_coords)
        expected = layer.eval()(inputs).detach()
        self.assertFalse(torch.equal(expected, fixed(inputs)))

        restored = make_learnable().eval()
        restored.load_state_dict(layer.state_dict())
        torch.testing.assert_close(restored(inputs), expected)
        circuit = Circuit.from_model(restored, input_shape=(2, 5, 3))
        circuit.simplify()
        torch.testing.assert_close(circuit(inputs.bool()).float(), expected.flatten(1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
