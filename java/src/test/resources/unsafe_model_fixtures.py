import argparse
import importlib.util
import json
import pathlib
import sys
import traceback
import xml.etree.ElementTree as ET

import torch

ROOT = pathlib.Path(__file__).resolve().parents[4] / "python"
sys.path.insert(0, str(ROOT / "graph"))


def load(relative, name, args):
    spec = importlib.util.spec_from_file_location("fixture_" + relative.replace("/", "_").replace(".", "_"), str(ROOT / relative))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)(*args)


def array(parent, key, value):
    if not torch.isfinite(value).all():
        raise ValueError("Non-finite reference tensor: " + key)
    kind = "float" if value.dtype == torch.float32 else "double" if value.dtype == torch.float64 else "long" if value.dtype == torch.int64 else "int"
    node = ET.SubElement(parent, "array", key=key, dtype=kind)
    node.text = " ".join(str(v) for v in value.detach().reshape(-1).tolist())


def encode(parent, key, value):
    if isinstance(value, torch.Tensor):
        array(parent, key, value)
    elif isinstance(value, list):
        node = ET.SubElement(parent, "list", key=key)
        for entry in value:
            array(node, "", entry)
    elif isinstance(value, (int, bool)):
        ET.SubElement(parent, "scalar", key=key, value=str(int(value)))
    else:
        raise ValueError("Unsupported fixture value " + key)


def output(parent, value):
    if isinstance(value, torch.Tensor):
        array(parent, "", value)
    elif isinstance(value, (tuple, list)):
        node = ET.SubElement(parent, "sequence")
        for entry in value:
            output(node, entry)
    else:
        raise ValueError("Unsupported model result")


def save_case(folder, label, relative, class_name, ctor, arguments, parameters, target=None, graph=True, sparse=False, gatne=False, method="forward_", inference_only=False, target_in_forward=False):
    torch.manual_seed(123)
    model = load(relative, class_name, ctor)
    scripted = model if isinstance(model, torch.jit.ScriptModule) else torch.jit.script(model)
    scripted.train()
    path = folder / (label + ".pt")
    scripted.save(str(path))
    params = dict(parameters)
    params["random_seed"] = 123
    if graph:
        params["weights"] = torch.cat([p.detach().reshape(-1) for p in scripted.parameters()])
    if target is not None:
        params["dsts" if gatne else "targets"] = target
    root = ET.Element("case", name=label, model=str(path), graph=str(graph).lower(), sparse=str(sparse).lower(), gatne=str(gatne).lower(), method=method, inference_only=str(inference_only).lower())
    inputs = ET.SubElement(root, "params")
    for key, value in params.items():
        encode(inputs, key, value)
    for value in arguments:
        for tensor in value if isinstance(value, list) else [value]:
            if isinstance(tensor, torch.Tensor) and tensor.is_leaf:
                tensor.grad = None
    torch.manual_seed(123)
    prediction = getattr(scripted, method)(*arguments)
    output(ET.SubElement(root, "expected"), prediction)
    if graph:
        methods = ET.SubElement(root, "methods")
        aliases = {"u": "pos_u", "i": "pos_i", "pos_u": "u", "pos_i": "i", "x": "feats" if "feats" in parameters else "pos_x", "second_edge_types": "second_edge_type", "edge_index": "second_edge_index" if "second_edge_index" in parameters else "first_edge_index", "edge_types": "second_edge_type", "batch_ids": "batchIds", "field_ids": "fieldIds"}
        for name in ("predict_", "embedding_", "user_embedding_", "item_embedding_"):
            if name not in scripted._c._method_names():
                continue
            values = []
            for argument in scripted._c._get_method(name).schema.arguments[1:]:
                key = argument.name if argument.name in parameters else aliases.get(argument.name, argument.name)
                value = parameters.get(key, argument.default_value)
                if key == "neighbors" and isinstance(value, torch.Tensor):
                    widths = parameters["neighbor_num"].tolist()
                    value = list(value.split([2 * width for width in widths]))
                    value = [v.reshape(2, width) for v, width in zip(value, widths)]
                values.append(value)
            torch.manual_seed(123)
            output(ET.SubElement(methods, "method", name=name), getattr(scripted, name)(*values))
    if inference_only:
        ET.ElementTree(root).write(str(folder / (label + ".xml")), encoding="utf-8", xml_declaration=True)
        return label
    loss_args = list(prediction) if isinstance(prediction, tuple) else [prediction]
    if target is not None:
        loss_args.append(target)
    loss = scripted.loss(*loss_args)
    loss.backward()
    ET.SubElement(root, "loss", value=str(loss.item()))
    gradients = ET.SubElement(root, "gradients")
    if graph:
        encode(gradients, "weights", torch.cat([p.grad.reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1) for p in scripted.parameters()]))
    if not graph and "mats" in parameters:
        for argument in arguments:
            if isinstance(argument, list):
                encode(gradients, "mats", torch.cat([m.grad.reshape(-1) if m.grad is not None else m.detach().reshape(-1) for m in argument]))
                break
    for key, value in parameters.items():
        if isinstance(value, torch.Tensor) and value.grad is not None:
            encode(gradients, key, value.grad)
        elif isinstance(value, list) and any(v.grad is not None for v in value):
            encode(gradients, key, [v.grad if v.grad is not None else v.detach() for v in value])
    ET.ElementTree(root).write(str(folder / (label + ".xml")), encoding="utf-8", xml_declaration=True)
    return label


def recommendation(folder, label, filename, cls, ctor):
    model = load("recommendation/" + filename, cls, ctor)
    index = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    feats = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
    values = torch.ones(6)
    params = {"batch_size": 2, "index": index, "feats": feats, "values": values}
    bias = model.bias.detach().clone().reshape(-1).requires_grad_()
    weights = model.weights.detach().clone()[:6].reshape(-1).requires_grad_()
    params.update(bias=bias, weights=weights)
    # Same call as JNI Torch.forward: (batch_size, training, index, feats, values,
    # targets, bias, weights, ...). training=0 makes forward_ return the predictions;
    # the loss is then evaluated against targets by save_case.
    targets = torch.tensor([0., 1.])
    args = [2, 0, index, feats, values, targets, bias, weights]
    if hasattr(model, "embedding"):
        embedding = model.embedding.detach().clone()[:6].requires_grad_()
        params.update(embedding=embedding, embedding_dim=embedding.size(1))
        args.append(embedding)
    if hasattr(model, "mats"):
        mats = [m.detach().clone().requires_grad_() for m in model.mats]
        params["mats"] = torch.cat([m.detach().reshape(-1) for m in mats])
        params["mats_sizes"] = torch.tensor([d for m in mats for d in m.shape], dtype=torch.int32)
        args.append(mats)
    if getattr(model, "encode", "onehot") != "onehot":
        fields = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)
        params["fields"] = fields
        args.append(fields)
    return save_case(folder, label, "recommendation/" + filename, cls, ctor, args, params, targets, graph=False)


def cases(folder):
    rec = [
        ("lr", "lr.py", "LogisticRegression", [8]),
        ("fm", "fm.py", "FactorizationMachine", [8, 2]),
        ("afm", "attention_fm.py", "AttentionFM", [8, 3, 2, 2]),
        ("attention", "attention_net.py", "AttentionNet", [8, 3, 2, [4, 1]]),
        ("multihead", "attention_net_multi_head.py", "AttentionNetMultiHead", [8, 3, 2, 1, 2, 1, [4, 1]]),
        ("pnn", "pnn.py", "PNN", [8, 3, 2, [4, 1]]),
        ("wide_deep", "deepandwide.py", "DeepAndWide", [8, 3, 2, [4, 1], "onehot"]),
        ("deepfm", "deepfm.py", "DeepFM", [8, 3, 2, [4, 1], "onehot"]),
        ("dcn", "dcn.py", "DCNet", [8, 3, 2, 2, [4, 1], "onehot"]),
        ("xdeepfm", "xdeepfm.py", "xDeepFM", [8, 3, 2, [2], [4, 1], "onehot"]),
    ]
    for entry in rec:
        yield entry[0], lambda e=entry: recommendation(folder, *e)
    for entry in rec[6:]:
        variant = list(entry[3]); variant[-1] = "multihot"
        yield entry[0] + "_fields", lambda e=entry, a=variant: recommendation(folder, e[0] + "_fields", e[1], e[2], a)
    edge = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=torch.int64)
    x = torch.tensor([[.2, .3, .4, .5], [.4, .3, .2, .1]])
    targets = torch.tensor([0., 1.])
    expanded = torch.cat([x, x.flip(0)], dim=0)
    expanded_edge = torch.tensor([[0, 0, 0, 1, 2, 3], [0, 1, 2, 3, 0, 1]], dtype=torch.int64)
    for edge_key in ("edge_index", "first_edge_index"):
        label = "gcn_minibatch_" + edge_key
        params = {"x": expanded, edge_key: expanded_edge, "second_edge_index": expanded_edge,
                  "feature_dim": 4, "batch_size": 1}
        yield label, lambda n=label, p=params: save_case(folder, n, "graph/gcn.py", "GCN", [4, 4, 2],
                                                       [expanded, expanded_edge, 1], p, targets[:1])
    yield "hgamlp_aggregation", lambda: save_case(folder, "hgamlp_aggregation", "graph/homogeneous/supervised/aggregator.py", "Aggregator", [], [x, edge], {"x": x, "edge_index": edge, "feature_dim": 4, "batch_size": 2}, method="embedding_", inference_only=True)
    homogeneous = [
        ("gcn", "gcn.py", "GCN", [4, 4, 2], [x, edge], {"x": x, "edge_index": edge}),
        ("gcn2", "gcn.py", "GCN2", [4, 4, 2], [x, edge, edge], {"x": x, "first_edge_index": edge, "second_edge_index": edge}),
        ("sigmoid_sage", "graphsage_sigmoid.py", "SAGETwoSigmoid", [4, 4], [x, edge, edge], {"x": x, "first_edge_index": edge, "second_edge_index": edge}),
        ("sage", "homogeneous/supervised/graphsage.py", "SAGETwoSoftmax", [4, 4, 2, "classification", 0, 0, "", "dense"], [x, edge, edge], {"x": x, "first_edge_index": edge, "second_edge_index": edge}),
        ("gat", "homogeneous/supervised/gat.py", "GATTwoOrder", [4, 4, 2, 1, 0., "classification", ""], [x, edge, edge], {"x": x, "first_edge_index": edge, "second_edge_index": edge}),
        ("rgcn", "homogeneous/supervised/rgcn.py", "RelationGCN", [4, 4, 2, 2, 2, "classification", ""], [x, edge, edge, torch.tensor([0, 1, 0, 1]), torch.tensor([0, 1, 0, 1])], {"x": x, "first_edge_index": edge, "second_edge_index": edge, "first_edge_type": torch.tensor([0, 1, 0, 1]), "second_edge_type": torch.tensor([0, 1, 0, 1])}),
        ("edgeprop", "homogeneous/supervised/edgeprop.py", "EdgePropSAGETwoSoftmax", [4, 4, 2, 2, "classification", 0, 0, ""], [x, edge, edge, torch.ones(4, 2), torch.ones(4, 2)], {"x": x, "first_edge_index": edge, "second_edge_index": edge, "first_edge_feature": torch.ones(4, 2), "second_edge_feature": torch.ones(4, 2), "edge_dim": 2}),
        ("gamlp", "homogeneous/supervised/gamlp.py", "GAMLP", [4, 4, 2, 0., 2], [x.repeat(1, 3)], {"x": x.repeat(1, 3), "feature_dim": 12}),
    ]
    for label, relative, cls, ctor, args, params in homogeneous:
        params.setdefault("feature_dim", 4); params["batch_size"] = 2
        target = targets.to(torch.int64) if label in ("gcn", "gcn2") else targets
        yield label, lambda n=label, r=relative, c=cls, a=ctor, v=args, p=params, t=target: save_case(folder, n, "graph/" + r, c, a, v, p, t)
    for label, relative, cls, ctor in [
        ("dgi", "homogeneous/unsupervised/dgi.py", "DGI", [4, 4, 4]),
        ("unsup_sage", "homogeneous/unsupervised/graphsage.py", "UnsupervisedSAGE", [4, 4]),
    ]:
        neg = x.flip(0).clone()
        p = {"pos_x": x, "neg_x": neg, "first_edge_index": edge, "second_edge_index": edge, "feature_dim": 4, "batch_size": 2}
        yield label, lambda n=label, r=relative, c=cls, a=ctor, q=p, z=neg: save_case(folder, n, "graph/" + r, c, a, [x, z, edge, edge], q)
    base = {"pos_u": x, "pos_i": x.flip(0), "first_u_edge_index": edge, "second_u_edge_index": edge,
            "first_i_edge_index": edge, "second_i_edge_index": edge, "batch_size": 2, "user_feature_dim": 4, "item_feature_dim": 4}
    yield "bisage", lambda: save_case(folder, "bisage", "graph/bipartite/supervised/bipartite_graphsage.py", "SupervisedBiSAGE", [4, 0, 0, 4, 0, 0, 4, 2, "classification", "dense"], [x, x.flip(0), edge, edge, edge], base, targets)
    production_bi = {key: value for key, value in base.items() if key not in ("pos_u", "pos_i")}
    production_bi.update(u=x, i=x.flip(0))
    yield "bisage_production", lambda: save_case(folder, "bisage_production", "graph/bipartite/supervised/bipartite_graphsage.py", "SupervisedBiSAGE", [4, 0, 0, 4, 0, 0, 4, 2, "classification", "dense"], [x, x.flip(0), edge, edge, edge], production_bi, targets)
    unsup = dict(base, neg_u=x.flip(0), neg_i=x)
    yield "unsup_bisage", lambda: save_case(folder, "unsup_bisage", "graph/bipartite/unsupervised/bipartite_graphsage.py", "UnsupervisedBiSAGE", [4, 4, 4, 4], [x, x.flip(0), x.flip(0), x, edge, edge, edge, edge], unsup)
    yield "hgat", lambda: save_case(folder, "hgat", "graph/bipartite/unsupervised/bipartite_gat.py", "UnsupervisedHGAT", [4, 4, 0, 0, 0, 0, 4, 4, 1, 0., 1, "dense"], [x, x.flip(0), edge, edge, edge, edge], base)
    han_types = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    yield "han", lambda: save_case(folder, "han", "graph/bipartite/supervised/han.py", "HAN", [4, 4, 2, 4, 2, "classification", 0, 0, "dense"], [x, edge, han_types], {"x": x, "second_edge_index": edge, "second_edge_type": han_types, "feature_dim": 4, "batch_size": 2}, targets)
    igmc_params = {"labeled_edge_index": edge, "edge_index": edge, "pos_u": x, "pos_i": x, "edge_type": han_types.to(torch.int32), "batch_size": 2, "user_feature_dim": 4, "item_feature_dim": 4}
    yield "igmc", lambda: save_case(folder, "igmc", "graph/bipartite/supervised/igmc.py", "SupervisedIGMC", [4, 4, 4, 2, 1, 2, 0., 2, "regression", 0.], [edge, edge, x, x, han_types.to(torch.int32).reshape(1, -1)], igmc_params, torch.tensor([0., 1., 0., 1.]))
    sparse_x = x.clone().requires_grad_()
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    fields = torch.tensor([[0, 0]], dtype=torch.int32)
    yield "sage_sparse", lambda: save_case(folder, "sage_sparse", "graph/homogeneous/supervised/graphsage.py", "SAGETwoSoftmax", [4, 4, 2, "classification", 4, 1, "", "onehot"], [sparse_x, edge, edge, ids, fields], {"x": sparse_x, "first_edge_index": edge, "second_edge_index": edge, "batch_ids": ids, "field_ids": fields, "embedding_dim": 4, "feature_dim": 4, "batch_size": 2}, targets, sparse=True)
    u = torch.tensor([[1., -1., 2., -2.], [-2., 3., -1., 4.]], requires_grad=True)
    i = torch.tensor([[2., 1., -1., 3.], [-1., 2., 3., -2.]], requires_grad=True)
    sparse_bi = dict(base, pos_u=u, pos_i=i, u_embedding_dim=4, i_embedding_dim=4, u_batch_ids=ids, i_batch_ids=ids, u_field_ids=fields, i_field_ids=fields)
    yield "hgat_sparse", lambda: save_case(folder, "hgat_sparse", "graph/bipartite/unsupervised/bipartite_gat.py", "UnsupervisedHGAT", [4, 4, 4, 4, 1, 1, 4, 4, 1, 0., 1, "onehot"], [u, i, edge, edge, edge, edge, ids, ids, fields, fields], sparse_bi, sparse=True)
    features = [x.clone()]
    neighbors = [torch.tensor([[0, 1], [1, 0]])]
    context = x.clone().requires_grad_()
    negatives = torch.tensor([[1], [0]])
    srcs = torch.tensor([0, 1])
    neighbor_types = torch.tensor([[0, 0]])
    flags = torch.tensor([1])
    edge_type = torch.tensor([0, 0])
    gatne_params = {"feats": features, "feature_dims": torch.tensor([4], dtype=torch.int32), "embedding_dims": torch.tensor([4], dtype=torch.int32), "srcs": srcs, "src_type": 0, "context_x": context, "context_dim": 4, "negatives": negatives, "negative_num": 1, "neighbors": neighbors, "neighbor_num": torch.tensor([2], dtype=torch.int32), "neighbors_type": neighbor_types, "neighbors_flag": flags, "edge_type_num": 1, "first_edge_type": edge_type, "batch_size": 2}
    yield "gatne", lambda: save_case(folder, "gatne", "graph/heterogeneous/unsupervised/gatne.py", "GATNEModel", ["0:4", "", "", "", 4, 2, 2, "0", "0", "0-0-0", "sum", "dense", 0.], [features, srcs, 0, context, negatives, neighbors, neighbor_types, flags, edge_type], gatne_params, srcs, gatne=True)
    sparse_features = [x.clone().requires_grad_()]
    sparse_gatne = dict(gatne_params, feats=sparse_features, batchIds=[ids], fieldIds=[fields], batchIds_size=1)
    yield "gatne_sparse", lambda: save_case(folder, "gatne_sparse", "graph/heterogeneous/unsupervised/gatne.py", "GATNEModel", ["0:4", "0:4", "0:1", "", 4, 2, 2, "0", "0", "0-0-0", "sum", "onehot", 0.], [sparse_features, srcs, 0, context, negatives, neighbors, neighbor_types, flags, edge_type, [ids], [fields]], sparse_gatne, srcs, sparse=True, gatne=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    args = parser.parse_args()
    folder = pathlib.Path(args.output).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    passed, failed = [], {}
    for label, action in cases(folder):
        try:
            passed.append(action())
            print("PASS", label)
        except Exception:
            failed[label] = traceback.format_exc()
            print("FAIL", label, failed[label])
    (folder / "report.json").write_text(json.dumps({"passed": passed, "failed": failed}, indent=2))
    print("Generated", len(passed), "fixtures; failures", len(failed))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
