"""One illustrative blind-model cone forecast, both plants driven by the identical 12-D schedule."""

import json
from pathlib import Path

import mujoco
import native_probe
import numpy as np
from cse_collect import CSV, OUT, POLICY, decision_state, record
from unifp_native import Rollouts, World


def main():
    base = Path("artifacts/final/3410")
    folder = base / "311-blind-Cz"
    ep = np.load(folder / "episode.npz")
    nominal = base / "scene.mjb"
    plant = folder / "scene.mjb"
    model = mujoco.MjModel.from_binary_path(str(nominal))
    physical = mujoco.MjModel.from_binary_path(str(plant))
    mass = [float(m.body("traffic_cone").mass.item()) for m in (model, physical)]
    pool = Rollouts(World(str(nominal), POLICY), 1)
    live = pool.execution_world(mass[1] / mass[0])
    # First stored winner predicting at least one 20 ms mean above 10 N.
    force = np.linalg.norm(ep["forecast_gripper_on_cone_N"], axis=-1)
    j = int(np.flatnonzero(force.max(axis=1) > 10)[0])
    start = int(ep["forecast_start_tick"][j])
    prefix = live.run(ep["policy_command"][:start])
    for k in ("action", "qpos", "qvel"):
        np.testing.assert_array_equal(prefix[k], ep[k][:start])
    snap = live.snapshot()
    initial = native_probe.history(live)
    u = ep["forecast_policy_command"][j]
    batch = pool.evaluate(snap, u[None])
    np.testing.assert_array_equal(batch["valid_steps"], [len(u)])
    for k in ("qpos", "qvel", "gripper_on_cone_N", "policy_command", "ee_world"):
        np.testing.assert_array_equal(batch[k][0], ep["forecast_" + k][j])
    h = native_probe.branch_histories(pool, snap, u)
    np.testing.assert_array_equal(h[0, :-1], initial[1:])
    np.testing.assert_array_equal(h[1:, :-1], h[:-1, 1:])
    q, v = prefix["qpos"][-1], prefix["qvel"][-1]
    record("blind_3410_plant", plant, u, world=live, raw=(q, v))
    states = []
    d = mujoco.MjData(model)
    for pose, vel in zip(
        np.vstack((q, batch["qpos"][0, :-1])), np.vstack((v, batch["qvel"][0, :-1]))
    ):
        d.qpos[:], d.qvel[:] = pose, vel
        states.append(
            {
                k: x.copy()
                for k, x in decision_state(
                    model, d, model.body("body"), model.body("arm_link_fngr")
                ).items()
            }
        )
    out = {k: np.stack([s[k] for s in states]) for k in states[0]}
    for k in (
        "qpos",
        "qvel",
        "action",
        "ee_world",
        "gripper_on_cone_N",
        "policy_command",
        "contact_duty",
    ):
        out[k] = batch[k][0]
    np.savez_compressed(
        OUT / "raw/blind_3410_nominal.npz",
        **out,
        frame=h[:, -1],
        initial_history=initial,
        payload_kg=0.0,
        load_buffer=np.zeros((len(u), 6)),
    )
    (CSV / "mismatch_branch.json").write_text(
        json.dumps(
            dict(
                case=3410,
                seed=311,
                mode="Cz",
                model_mass_kg=mass,
                start_tick=start,
                replan=j,
                steps=len(u),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
