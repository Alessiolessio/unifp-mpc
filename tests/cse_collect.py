"""Offline native CSE recordings. Each row is the decision state and its following interval."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import native_probe
import numpy as np
from base_load_mpc import effective_velocity
from fixed_policy_loads import command, prepare_case
from run_world import command_schedule, spherical
from unifp_native import World

OUT = Path("artifacts/cse")
CSV = Path("docs/cse_data")
POLICY = "artifacts/encoder_actor.onnx"
FREE = "artifacts/spot.mjb"
ON, OFF, END = 70, 145, 220


def decision_state(m, d, torso, finger):
    mujoco.mj_kinematics(m, d)
    root = d.qpos[:7]
    yaw = np.arctan2(
        2 * (root[3] * root[6] + root[4] * root[5]), 1 - 2 * (root[5] ** 2 + root[6] ** 2)
    )
    cy, sy = np.cos(yaw), np.sin(yaw)
    ry = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    rot = np.stack([d.body(b.id).xmat.reshape(3, 3) @ ry for b in (finger, torso)])
    velocity = d.body(torso.id).xmat.reshape(3, 3).T @ d.qvel[:3] + np.cross(
        d.qvel[3:6], torso.ipos
    )
    return dict(
        label_to_world=rot,
        qpre=root,
        velocity=velocity,
        ee=(d.body(finger.id).xpos - root[:3]) @ ry - [0.35, 0, 0.12],
        finger_com=d.body(finger.id).xipos,
    )


def record(
    name,
    scene,
    commands,
    *,
    warm=None,
    loads=None,
    world_force=None,
    archive=None,
    payload=0.0,
    forecast=None,
    raw=None,
    world=None,
):
    m = mujoco.MjModel.from_binary_path(str(scene))
    d = mujoco.MjData(m)
    w = world if world is not None else World(str(scene), POLICY)
    mujoco.mj_resetDataKeyframe(m, d, m.key("spawn").id)
    if warm is not None:
        prelude = w.run(warm)
        d.qpos[:], d.qvel[:] = prelude["qpos"][-1], prelude["qvel"][-1]
    elif world is not None:
        d.qpos[:], d.qvel[:] = raw
    initial = native_probe.history(w)
    history = initial.copy()
    out = {}

    def add(k, value):
        out.setdefault(k, []).append(np.array(value))

    torso, finger = m.body("body"), m.body("arm_link_fngr")
    for t, c in enumerate(commands):
        state = decision_state(m, d, torso, finger)
        for k, value in state.items():
            add(k, value)
        rot = state["label_to_world"]
        if forecast is not None and forecast[0] == t:
            snap = w.snapshot()
            record(
                name + "_forecast",
                scene,
                forecast[1],
                world=w,
                raw=(d.qpos.copy(), d.qvel.copy()),
                archive=forecast[2],
            )
            w.restore(snap)
            np.testing.assert_array_equal(native_probe.history(w), history)
        if loads is not None:
            tr, force, point = native_probe.loaded_tick(w, c[None], loads[t])
            np.testing.assert_allclose(
                force[0], np.einsum("bij,bj->bi", rot, loads[t].reshape(2, 3)), atol=1e-12
            )
            np.testing.assert_allclose(
                np.linalg.norm(force, axis=-1),
                np.tile(np.linalg.norm(loads[t].reshape(2, 3), axis=1), (4, 1)),
                atol=1e-12,
            )
            add("applied_world", force)
            add("application_com", point)
        else:
            if world_force is not None:
                native_probe.set_finger_load_z(w, world_force[t, 0, 2])
                w.set_torso_load(*world_force[t, 1, :2])
            tr = w.run(c[None])
        for k, v in tr.items():
            if isinstance(v, np.ndarray):
                add(k, v[0])
        current = native_probe.history(w)
        np.testing.assert_array_equal(history[1:], current[:-1])
        add("frame", current[-1])
        history = current
        d.qpos[:], d.qvel[:] = tr["qpos"][0], tr["qvel"][0]
    out = {k: np.stack(v) for k, v in out.items()}
    if archive is not None:
        for k in (
            "qpos",
            "qvel",
            "action",
            "ee_world",
            "gripper_on_box_N",
            "gripper_on_cone_N",
            "gripper_on_wall_N",
            "tension_N",
        ):
            if k in archive:
                np.testing.assert_array_equal(out[k], archive[k], err_msg=name + " " + k)
    if world_force is not None:
        out["applied_constant_world"] = world_force
    np.savez_compressed(
        OUT / "raw" / (name + ".npz"),
        **out,
        initial_history=initial,
        payload_kg=payload,
        load_buffer=np.zeros((len(commands), 6)) if loads is None else loads,
    )
    return out


def manifest(dev):
    rows = []
    for family in ("ee", "base"):
        for i in range(2) if dev else range(12):
            axis, sign, high = (i // 4, (1, -1)[(i // 2) % 2], i % 2) if not dev else (i * 2, 1, 0)
            amp = ([1.0, 2.25] if family == "base" and axis == 2 else [9.0, 18.0])[high] * sign
            walk = (i % 2 == 1) if not dev else (i == 1)
            rows.append(
                dict(
                    family=family,
                    case=i,
                    axis=axis,
                    physical_N=amp,
                    virtual_N=(1 if i % 3 else -1) * sign * (12 if family == "ee" else 16),
                    velocity=[0.25, -0.065, 0.0] if walk else [0.0, 0.0, 0.0],
                    xyz=[
                        (0.32 if dev else 0.33) + 0.015 * (i % 4),
                        -0.045 + 0.009 * i,
                        0.07 + 0.008 * (i % 3),
                    ],
                )
            )
    return rows


def trials(dev):
    rows = manifest(dev)
    path = CSV / ("development.json" if dev else "validation.json")
    config = dict(on_tick=ON, off_tick=OFF, end_tick=END, treatments=list("ABCDE"), conditions=rows)
    if path.exists():
        assert json.loads(path.read_text()) == config
    else:
        path.write_text(json.dumps(config, indent=2) + "\n")
    for p in rows:
        for arm in "ABCDE":
            family, axis = p["family"], p["axis"]
            nominal = command(p["xyz"], p["velocity"][:2])
            c = nominal.copy()
            vec = np.eye(3)[axis] * p["virtual_N"]
            start = 6 if family == "ee" else 9
            b = nominal.copy()
            b[start : start + 3] = vec
            if arm in "BD":
                c = b
            if arm == "E":
                if family == "ee":
                    c[3:6] = spherical(p["xyz"] + vec / 200)
                else:
                    c[:2] += vec[:2] / 200
                    np.testing.assert_allclose(
                        effective_velocity(c, [0, 0]),
                        effective_velocity(b, [0, 0]),
                        atol=1e-7,
                        rtol=0,
                    )
            u = np.tile(nominal, (END, 1))
            u[ON:OFF] = c
            load = np.zeros((END, 6))
            if arm in "CDE":
                load[ON:OFF, (0 if family == "ee" else 3) + axis] = p["physical_N"]
            name = f"{'dev' if dev else 'held'}_{family}_{p['case']:02}_{arm}"
            tr = record(name, FREE, u, loads=load)
            if dev and arm == "A":
                ref = World(FREE, POLICY).run(u)
                for k in ("policy_command", "action", "qpos", "qvel", "ee_world"):
                    np.testing.assert_array_equal(ref[k], tr[k])
    if not dev:
        free = [
            (0, 0, 0),
            (0.32, 0, 0),
            (-0.25, 0, 0),
            (0, 0.25, 0),
            (0, -0.24, 0),
            (0, 0, 0.6),
            (0, 0, 0),
            (0.24, 0.10, -0.35),
        ]
        for i, v in enumerate(free):
            u = command_schedule("stand")[:END]
            ramp = np.clip((np.arange(END) - 32) / 30, 0.0, 1.0)[:, None]
            u[:, :3] = ramp * v
            if i >= 6:
                u[:, 3:6] = spherical([0.35, 0, 0.1] + ramp * [0.06, 0.13, -0.11])
            record(f"free_{i}", FREE, u)


def archived(scene):
    from prepare_scene import scene_template

    data = Path("artifacts/supplemental")
    for arm in "ABC":
        folder = data / "push/replay/4101"
        _, warm, *_ = prepare_case("box", 4101, False, scene, 1.0)
        tr = np.load(folder / (arm + ".npz"))
        record("goal_4101_" + arm, scene, tr["policy_command"], warm=warm, archive=tr)
        folder = data / "wall/5201"
        rng = np.random.default_rng(5201)
        wall = scene_template(wall_face_x=0.89)
        wall.body("wall").pos[0] = rng.uniform(0.878, 0.902) + 0.2
        yaw = np.deg2rad(rng.uniform(-4, 4))
        wall.key("spawn").qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_setConst(wall, mujoco.MjData(wall))
        mujoco.mj_saveModel(wall, str(scene))
        warm = np.concatenate(
            [np.load(folder / (k + ".npz"))["policy_command"] for k in ("warm", "approach")]
        )
        tr = np.load(folder / (arm + ".npz"))
        record("wall_5201_" + arm, scene, tr["policy_command"], warm=warm, archive=tr)
        for task in ("box", "tether", "standing_payload", "walking_payload"):
            _, warm, _, _, meta = prepare_case(task, 100, False, scene, None)
            level = {"box": 12, "tether": -16}.get(task, 2) if arm != "A" else 0
            tr = np.load(f"artifacts/fixed_policy_loads/held/{task}_100_{arm}{level:+}.npz")
            u = np.tile(tr["command"], (len(tr["pose"]), 1))
            record(
                f"raw_{task}_100_{arm}",
                scene,
                u,
                warm=warm,
                payload=meta["mass_kg"] if "payload" in task else 0,
                archive=dict(qpos=tr["pose"], ee_world=tr["finger"], action=tr["action"]),
            )
        rng = np.random.default_rng(4201)
        xyz = [rng.uniform(0.30, 0.42), rng.uniform(-0.05, 0.05), rng.uniform(0.03, 0.12)]
        f = rng.uniform(-12.0, -6.0)
        u = np.tile(command(xyz), (150, 1))
        if arm == "B":
            u[40:60, 8] = 2.0
        if arm == "C":
            u[40:60, 3:6] = spherical(np.array(xyz) + [0, 0, 0.01])
        physical = np.zeros((150, 2, 3))
        physical[40:60, 0, 2] = f
        tr = record(
            "pulse_4201_" + arm, FREE, u, warm=np.tile(u[0], (100, 1)), world_force=physical
        )
        np.testing.assert_array_equal(
            tr["ee_world"][:, 2], np.load(f"docs/report_media/pulse_4201_{arm}.npz")["z"]
        )
        for case in (3015, 3109, 3212):
            tag = arm + "z" if case == 3109 and arm != "A" else arm
            folder = Path(f"artifacts/final/{case}/311-known-{tag}")
            ep = np.load(folder / "episode.npz")
            branch = None
            if "forecast_policy_command" in ep:
                j = len(ep["forecast_start_tick"]) // 2
                branch = (
                    ep["forecast_start_tick"][j],
                    ep["forecast_policy_command"][j],
                    {
                        k: ep["forecast_" + k][j]
                        for k in (
                            "qpos",
                            "qvel",
                            "ee_world",
                            "tension_N",
                            "gripper_on_box_N",
                            "gripper_on_cone_N",
                        )
                        if "forecast_" + k in ep
                    },
                )
            record(
                f"mpc_{case}_{arm}",
                folder / "scene.mjb",
                ep["policy_command"],
                warm=command_schedule("stand")[:50] if case == 3212 else None,
                archive=ep,
                forecast=branch,
            )
        mode = {"A": "off", "B": "conditioned", "C": "matched"}[arm]
        folder = Path("artifacts/base_load/held_pulse") / mode
        ep = np.load(folder / "episode.npz")
        load = np.zeros((len(ep["action"]), 2, 3))
        load[:, 1, :2] = ep["load_world_N"]
        record(
            "mpc_load_" + arm,
            json.loads((folder / "summary.json").read_text())["scene"],
            ep["policy_command"],
            warm=command_schedule("stand")[:50],
            archive=ep,
            world_force=load,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["dev", "held", "archive"])
    args = parser.parse_args()
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    CSV.mkdir(parents=True, exist_ok=True)
    if args.cohort == "archive":
        with TemporaryDirectory() as tmp:
            archived(Path(tmp) / "fixture.mjb")
    else:
        trials(args.cohort == "dev")
