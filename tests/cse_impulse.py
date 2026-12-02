"""Independent SI force/frame check on isolated airborne robot for one decision."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import native_probe
import numpy as np
from run_world import command_schedule
from unifp_native import World


def main():
    m = mujoco.MjModel.from_binary_path("artifacts/spot.mjb")
    m.key("spawn").qpos[2] += 1
    m.key("spawn").qpos[3:7] = [np.cos(0.37), 0, 0, np.sin(0.37)]
    d = mujoco.MjData(m)
    c = command_schedule("stand")[:1]
    rows = []
    with TemporaryDirectory() as folder:
        scene = str(Path(folder) / "air.mjb")
        mujoco.mj_saveModel(m, scene)
        w = World(scene, "artifacts/encoder_actor.onnx")
        snap = w.snapshot()
        for site in (0, 1):
            outcomes = []
            for magnitude in (0.0, 1.0):
                w.restore(snap)
                load = np.zeros((2, 3))
                load[site] = magnitude * np.array([11.0, -7.0, 2.0])
                tr, forces, points = native_probe.loaded_tick(w, c, load)
                d.qpos[:], d.qvel[:] = tr["qpos"][0], tr["qvel"][0]
                mujoco.mj_forward(m, d)
                mujoco.mj_subtreeVel(m, d)
                assert d.ncon == 0
                outcomes.append(m.body_subtreemass[0] * d.subtree_linvel[0].copy())
            delta = outcomes[1] - outcomes[0]
            impulse = forces[:, site].sum(0) * m.opt.timestep
            np.testing.assert_allclose(delta, impulse, rtol=0, atol=0.005)
            rows.append(
                dict(
                    site=["finger", "torso"][site],
                    impulse_Ns=impulse.tolist(),
                    delta_momentum_kg_m_s=delta.tolist(),
                )
            )
    Path("docs/cse_data/impulse.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
