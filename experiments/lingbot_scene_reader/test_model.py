"""CPU-only contract and learning-path checks for the feasibility reader."""
import unittest

import torch

from model import HEIGHT, WIDTH, SceneReader, rotation_6d_to_matrix


class SceneReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(4)
        self.query = torch.randn(1, 576, 1024)
        self.features = torch.randn(1, 1, 4, 581, 2048)
        self.xyz = torch.randn(1, 1, 581, 3)
        self.xyz[:, :, :5] = 0

    def test_outputs_and_backpropagation(self):
        model = SceneReader(width=32, layers=1, heads=4)
        memory = model.compile_memory(self.features, self.xyz)
        self.assertEqual(memory.shape, (1, 581, 32))
        prediction = model(self.query, memory)
        expected = {"depth": (1, HEIGHT, WIDTH), "confidence": (1, HEIGHT, WIDTH),
                    "rotation": (1, 3, 3), "translation": (1, 3), "intrinsics": (1, 4)}
        for key, shape in expected.items():
            self.assertEqual(prediction[key].shape, shape)
            self.assertTrue(torch.isfinite(prediction[key]).all())
        self.assertTrue((prediction["depth"] > 0).all())
        self.assertTrue((prediction["confidence"] > 0).all())
        torch.testing.assert_close(prediction["rotation"], torch.eye(3)[None])
        self.assertTrue((prediction["intrinsics"][:, :2] > 0).all())
        target_rotation = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
        loss = ((prediction["depth"].log() - 0.3).square().mean()
                + (prediction["rotation"] - target_rotation).square().mean()
                + (prediction["translation"] - 0.2).square().mean()
                + (prediction["intrinsics"] - 0.7).square().mean()
                + (prediction["confidence"] - 2).square().mean())
        loss.backward()
        for parameter in [model.query_projection[1].weight, model.tap_projections[0][1].weight,
                          model.geometry_projection[0].weight, model.spatial_projection.weight,
                          model.rotation_head.weight, model.translation_head.weight,
                          model.intrinsics_head.weight, model.dense_head.output.weight]:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        for tap in model.tap_projections:
            self.assertGreater(tap[1].weight.grad.abs().sum().item(), 0)

    def test_memory_and_geometry_affect_predictions(self):
        model = SceneReader(width=32, layers=1).eval()
        with torch.no_grad():
            first = model.compile_memory(self.features, self.xyz)
            changed = model.compile_memory(self.features.flip(-1), self.xyz + 2)
            a, b = model(self.query, first), model(self.query, changed)
            self.assertGreater((a["depth"] - b["depth"]).abs().max().item(), 1e-6)
            geometry = model.compile_memory(self.features, self.xyz + 2)
            self.assertGreater((first - geometry).abs().mean().item(), 1e-3)
            absent = model(self.query, None)
            self.assertGreater((a["depth"] - absent["depth"]).abs().max().item(), 1e-6)

    def test_no_memory_is_exactly_invariant(self):
        model = SceneReader(width=32, layers=1, memory_mode="none").eval()
        with torch.no_grad():
            first = model(self.query, torch.randn(1, 581, 32), anchor_depth=torch.ones(1, HEIGHT, WIDTH))
            other = model(self.query, torch.randn(1, 29, 32), anchor_depth=torch.zeros(1, HEIGHT, WIDTH))
            for key in first:
                torch.testing.assert_close(first[key], other[key], rtol=0, atol=0)
            compiled = model.compile_memory(self.features, self.xyz)
            self.assertEqual(compiled.count_nonzero().item(), 0)

    def test_last_tap_ignores_earlier_taps(self):
        model = SceneReader(width=32, layers=1, memory_mode="last").eval()
        altered = self.features.clone()
        altered[:, :, :3] *= -4
        with torch.no_grad():
            first = model.compile_memory(self.features, self.xyz)
            second = model.compile_memory(altered, self.xyz)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_rotation_is_proper_even_for_degenerate_inputs(self):
        vectors = torch.cat((torch.randn(10, 6), torch.zeros(1, 6),
                             torch.tensor([[1., 0., 0., 2., 0., 0.]])), dim=0)
        rotation = rotation_6d_to_matrix(vectors)
        torch.testing.assert_close(rotation.transpose(-1, -2) @ rotation,
                                   torch.eye(3).expand(len(vectors), -1, -1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(len(vectors)), atol=1e-5, rtol=1e-5)

    def test_multiple_keys_batch_and_bfloat16_inputs(self):
        model = SceneReader(width=32, layers=1)
        with torch.no_grad():
            memory = model.compile_memory(self.features.expand(2, 2, -1, -1, -1).bfloat16(),
                                          self.xyz.expand(2, 2, -1, -1))
            result = model(self.query.expand(2, -1, -1).bfloat16(), memory)
        self.assertEqual(memory.shape, (2, 1162, 32))
        self.assertEqual(result["depth"].shape, (2, HEIGHT, WIDTH))


if __name__ == "__main__":
    unittest.main()
