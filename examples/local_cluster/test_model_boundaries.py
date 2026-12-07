import importlib.util
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "graph"))


class ModelBoundaryTest(unittest.TestCase):
    def test_gcn_prediction_and_batch_prefix_match_forward(self):
        path = ROOT / "python" / "graph" / "gcn.py"
        spec = importlib.util.spec_from_file_location("boundary_gcn", str(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        features = torch.tensor([[.1, .2, .3, .4], [.4, .3, .2, .1], [.2, .1, .4, .3]])
        edge = torch.tensor([[0, 1, 2, 0, 1, 2], [1, 2, 0, 0, 1, 2]])
        model = module.GCN(4, 8, 2)
        full = model.forward_(features, edge)
        batch = model.forward_(features, edge, 1)
        self.assertTrue(torch.allclose(full[:1], batch))
        self.assertEqual((1,), tuple(model.predict_(features, edge, 1).shape))
        loss = model.loss(batch, torch.tensor([1.]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        model2 = module.GCN2(4, 8, 2)
        prediction = model2.forward_(features, edge, edge)
        self.assertTrue(torch.equal(model2.predict_(features, edge, edge), prediction.argmax(dim=1)))
        self.assertTrue(torch.isfinite(model2.loss(prediction, torch.tensor([0., 1., 0.]))))

    def test_hgat_singleton_partition_keeps_training_gradients(self):
        from nn.conv.hgat_conv import HGATConv
        torch.manual_seed(123)
        conv = HGATConv(4, 4, 8, heads=1)
        conv.train()
        user = torch.tensor([[.1, .2, .3, .4]], requires_grad=True)
        item = torch.tensor([[.4, .3, .2, .1]], requires_grad=True)
        edge = torch.tensor([[0], [0]])
        before_mean = conv.batchnorm.running_mean.clone()
        output = conv(user, item, edge)
        self.assertEqual((1, 8), tuple(output.shape))
        output.sum().backward()
        self.assertTrue(torch.isfinite(user.grad).all())
        self.assertTrue(torch.isfinite(item.grad).all())
        self.assertTrue(torch.equal(before_mean, conv.batchnorm.running_mean))
        self.assertTrue(conv.training)

    def test_hgat_dense_inference_uses_training_feature_projection(self):
        path = ROOT / "python" / "graph" / "bipartite" / "unsupervised" / "bipartite_gat.py"
        spec = importlib.util.spec_from_file_location("boundary_hgat", str(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.manual_seed(123)
        model = module.UnsupervisedHGAT(4, 4, -1, -1, -1, -1, 8, 8, 1, 0., 2, "dense")
        model.eval()
        user = torch.tensor([[.1, .2, .3, .4], [.2, .3, .4, .5]])
        item = user.flip(0)
        edge = torch.tensor([[0, 1, 0, 1], [0, 0, 1, 1]])
        encoded_user, encoded_item = model.encode_feat(user, item)
        expected = model.embedding__(encoded_user, encoded_item, edge, edge, "u")
        self.assertTrue(torch.allclose(expected, model.user_embedding_(user, item, edge, edge)))
        self.assertEqual((2, 8), tuple(model.item_embedding_(user, item, edge, edge).shape))


if __name__ == "__main__":
    unittest.main()
