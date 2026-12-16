#!/usr/bin/env python3
"""TorchScript -> ONNX with the pose head cut BEFORE LogSoftmax (raw 2-class logits).

Why: tract 0.23.10 evaluates LogSoftmax as ln(softmax(x)); once the two logits differ by more
than ~100, exp() underflows in f32 and the result is -inf (torch gives a finite log-prob). The
product computes log-softmax / class-1 probability itself, stably, from the logits.

The wrappers below re-state each model's printed `forward` (refs/inspect/*.forward_code.py)
using the scripted submodules unchanged, minus the final `softmax` module. Before exporting, the
script proves equivalence in torch: log_softmax(wrapper logits) must equal the original model's
log-prob output, and the affinity output must be bitwise identical.
Build/research tool only; the product runtime never imports torch.
"""
import hashlib, os, sys, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
# Same bypass as export_onnx.py: no onnxscript functions are used, so skip the `onnx`-package step.
onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_reference import make_input  # noqa: E402

M, OUT = sys.argv[1], sys.argv[2]
OPSET = 17
SOURCE_SHA256 = {
    'dense_1_3': '2fc61b1f75d5d79b0874d3f3fdb15c7eb2806e09e22f22d83b4f38ec6787d7b3',
    'dense_1_3_PT_KD_3': '87480e37828480b4c0a3eda41d5ca82e9a8f9e3ad48cbbfe83807f67a6046bc7',
    'crossdock_default2018_KD_4': '9f125b93875c78540558d9909e961e0dce1a38ff35feda5cdf3bb4e09686f68e'
}


class DenseLogits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        h = torch.relu(self.m.data_enc_init_conv(self.m.data_enc_init_pool(x)))
        h0 = torch.relu(self.m.data_enc_level0_bottleneck(self.m.dense_block_0(h)))
        h1 = torch.relu(self.m.data_enc_level1_bottleneck(self.m.dense_block_1(self.m.data_enc_level1_pool(h0))))
        b = self.m.dense_block_2(self.m.data_enc_level2_pool(h1))
        # global max-pool over the remaining spatial extent, then [B, C]
        g = torch.nn.functional.max_pool3d(b, kernel_size=b.shape[2:])
        flat = g.view(b.shape[0], b.shape[1])
        return self.m.pose_output(flat), torch.squeeze(self.m.affinity_output(flat), -1)


class CrossdockLogits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        h = torch.relu(self.m.unit1_conv(self.m.avgpool_0(x)))
        h = torch.relu(self.m.unit2_conv(h))
        h = torch.relu(self.m.unit3_conv(self.m.avgpool_1(h)))
        h = torch.relu(self.m.unit4_conv(h))
        h = torch.relu(self.m.unit5_conv(self.m.avgpool_2(h)))
        f = self.m.flatten(h)
        return self.m.pose_output(f), torch.squeeze(self.m.affinity_output(f), -1)


WRAP = {"dense_1_3": DenseLogits, "dense_1_3_PT_KD_3": DenseLogits, "crossdock_default2018_KD_4": CrossdockLogits}
os.makedirs(OUT, exist_ok=True)
for name, cls in WRAP.items():
    source = os.path.join(M, name + ".pt")
    with open(source, "rb") as handle:
        actual = hashlib.sha256(handle.read()).hexdigest()
    if actual != SOURCE_SHA256[name]:
        raise SystemExit(f"{source}: expected SHA-256 {SOURCE_SHA256[name]}, got {actual}")
    m = torch.jit.load(source, map_location="cpu").eval()
    w = torch.jit.script(cls(m)).eval()   # scripted wrapper -> same export path as the original models
    # equivalence proof in torch on three fixed inputs
    for kind in ["sparse_s4", "uniform_s6", "sparse_s0"]:
        x = torch.from_numpy(make_input(kind))
        with torch.no_grad():
            lp, aff = m(x)
            logits, aff2 = w(x)
            lp2 = torch.log_softmax(logits, dim=1)
        d_lp = (lp - lp2).abs().max().item()
        same_aff = bool(torch.equal(aff, aff2))
        print(f"{name:27s} {kind:11s} max|dlogprob|={d_lp:.3e} affinity_bitwise_equal={same_aff}")
        assert same_aff and d_lp <= 1e-6 * max(1.0, lp.abs().max().item()), (name, kind, d_lp, same_aff)
    x = torch.zeros(1, 28, 48, 48, 48, dtype=torch.float32)
    path = os.path.join(OUT, f"{name}.logits.opset{OPSET}.onnx")
    torch.onnx.export(w, (x,), path, input_names=["grid"], output_names=["pose_logits", "affinity"],
                      opset_version=OPSET, dynamo=False, do_constant_folding=True)
    b = open(path, "rb").read()
    print("exported", path, len(b), hashlib.sha256(b).hexdigest()[:16])
