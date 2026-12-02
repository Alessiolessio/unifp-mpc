"""Strictly load original encoder, decoder and actor. Decode exact native histories offline."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path("artifacts/cse")
CHECK = Path("../unifp-spot/pretrained/spot_unifp/model_5300.pt")
PROD = Path("artifacts/encoder_actor.onnx")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Diagnostic(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.encoder = policy.adaptation_encoder_module
        self.decoder = policy.adaptation_decoder_module
        self.actor = policy.actor_body

    def forward(self, h):
        z = self.encoder(h)
        return z, self.decoder(z), self.actor(torch.cat((h[:, -79:], z), dim=1))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pattern", nargs="?", default="*")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path("../unifp-spot").resolve()))
    from unifp_spot.learning.ppo_cse_pf.actor_critic import ActorCritic

    torch.set_num_threads(1)
    assert sha(CHECK) == "81ba5bafc4535c4e457cc38bb2b8f882e2b54e0a892b89466c81f502bf8f6106"
    assert sha(PROD) == "4b1f0b65467b3f85cef03f97a77f79988da138cc627d2219f909a87100a2c060"
    model = ActorCritic(
        num_obs=2528, num_privileged_obs=459, num_obs_pred=12, num_single_obs=79, num_actions=19
    ).eval()
    ck = torch.load(CHECK, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    diag = Diagnostic(model).eval()
    h = torch.randn(12, 2528, generator=torch.Generator().manual_seed(5300))
    h[0, :-79] = 0
    graph = ROOT / "diagnostic.onnx"
    names = ["latent", "decoder", "action"]
    torch.onnx.export(
        diag,
        (h[:1],),
        str(graph),
        input_names=["history"],
        output_names=names,
        opset_version=18,
        dynamo=False,
        dynamic_axes={k: {0: "batch"} for k in ["history", *names]},
    )
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(graph), opt, providers=["CPUExecutionProvider"])
    production = ort.InferenceSession(str(PROD), opt, providers=["CPUExecutionProvider"])

    def check(x, live=None):
        ob = {"history": x.numpy()}
        pred = sess.run(None, ob)
        source = [
            model.adaptation_encoder_module(x),
            model.get_student_latent(x),
            model.act_inference({"obs": x}, {}),
        ]
        differences = {}

        def verify(k, a, b):
            np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5, equal_nan=False)
            differences[k] = float(np.max(np.abs(a - b)))

        for k, t, p in zip(names, source, pred):
            verify(k, t.numpy(), p)
        verify("production", pred[-1], production.run(None, ob)[0])
        if live is not None:
            verify("live", pred[-1], live)
        return pred, differences

    _, synthetic = check(h)
    archived = {}
    for case in (
        "free_space_x_reset_verified/traces/seed_0_walk.npz",
        "wall_clearance_verified/traces/seed_0_x_+20N_force.npz",
    ):
        path = Path("../unifp-spot/outputs/validation") / case
        with np.load(path) as a:
            seq = np.pad(a["observation"], ((31, 0), (0, 0)))
            x = np.lib.stride_tricks.sliding_window_view(seq, 32, axis=0).transpose(0, 2, 1)
            pred, _ = check(torch.from_numpy(x.reshape(-1, 2528).copy()), a["action"])
            for k, value, ref in (
                ("latent", pred[0], a["encoder_latent"]),
                (
                    "raw_decoder",
                    pred[1],
                    a["cse_prediction_unscaled"] * np.repeat([2.0, 1.0, 0.01, 0.01], 3),
                ),
            ):
                np.testing.assert_allclose(value, ref, rtol=1e-5, atol=1e-5)
                archived[case + " " + k] = float(np.max(np.abs(value - ref)))
    real = {}
    ticks = 0
    dest = ROOT / "decoded"
    dest.mkdir(exist_ok=True)
    for path in sorted((ROOT / "raw").glob(args.pattern + ".npz")):
        with np.load(path) as a:
            seq = np.vstack([a["initial_history"][1:], a["frame"]])
            x = np.lib.stride_tricks.sliding_window_view(seq, 32, axis=0).transpose(0, 2, 1)
            pred, err = check(torch.from_numpy(x.reshape(-1, 2528).copy()), a["action"])
            ticks += len(x)
            for k, v in err.items():
                real[k] = max(real.get(k, 0.0), v)
            np.savez_compressed(dest / path.name, latent=pred[0], decoder=pred[1])
    assert ticks
    result = dict(
        synthetic=synthetic,
        source_recordings=archived,
        native=real,
        ticks=ticks,
        iteration=int(ck["iter"]),
        checkpoint_sha256=sha(CHECK),
        production_sha256=sha(PROD),
        diagnostic_sha256=sha(graph),
        torch=torch.__version__,
        onnxruntime=ort.__version__,
    )
    print(json.dumps(result, indent=2))
    (
        Path("docs/cse_data")
        / ("parity.json" if args.pattern == "*" else "development_parity.json")
    ).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
