"""Causal per-condition CSE scores, measured in physical units."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/cse")
DEST = Path("docs/cse_data")
DT = 0.02
norm = lambda x: np.linalg.norm(x, axis=-1)
rms = lambda x: np.sqrt(np.mean(np.square(x)))
ON, OFF = 70, 145


def write(name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (DEST / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def shift(x):
    return np.concatenate((np.zeros_like(x[:1]), x[:-1]))


def cart(s):
    r, e, a = s.T
    return np.stack((r * np.cos(e) * np.cos(a), r * np.cos(e) * np.sin(a), r * np.sin(e)), axis=1)


def read(name):
    with np.load(ROOT / "raw" / (name + ".npz")) as f:
        tr = dict(f)
    with np.load(ROOT / "decoded" / (name + ".npz")) as f:
        z, decoder = f["latent"], f["decoder"].astype(float)
    pos = tr["ee"]
    rr = norm(pos)
    sph = np.stack(
        (rr, np.arcsin(np.clip(pos[:, 2] / (rr + 1e-8), -1, 1)), np.arctan2(pos[:, 1], pos[:, 0])),
        1,
    )
    vel = decoder[:, :3] / 2
    forces = decoder[:, 6:].reshape(-1, 2, 3) * 100
    tr.update(
        latent=z,
        hat_velocity=vel,
        hat_ee=cart(decoder[:, 3:6]),
        hat_force=forces,
        sphere=sph,
        hat_sphere=decoder[:, 3:6],
        label=shift(tr["load_buffer"]).reshape(-1, 2, 3),
    )
    return tr


def metrics(pred, actual):
    err = pred - actual
    size = norm(err)
    d = dict(
        n=len(err),
        rmse=rms(size),
        mae=size.mean(),
        p50=np.median(size),
        p95=np.percentile(size, 95),
        max=size.max(),
        reference_zero_rmse=rms(norm(actual)),
        mag_mae=np.abs(norm(pred) - norm(actual)).mean(),
    )
    for j, k in enumerate("xyz"):
        d.update(
            {
                f"bias_{k}": err[:, j].mean(),
                f"rmse_{k}": rms(err[:, j]),
                f"mae_{k}": np.abs(err[:, j]).mean(),
                f"p95_abs_{k}": np.percentile(np.abs(err[:, j]), 95),
                f"max_abs_{k}": np.abs(err[:, j]).max(),
            }
        )
    return d


def sustained(x, n):
    starts = np.flatnonzero(np.convolve(x.astype(int), np.ones(n), "valid") == n)
    return (starts[0] + 1) * DT if len(starts) else np.nan


def align(p, g):
    a, b = norm(p), norm(g)
    good = (a > 1e-7) & (b > 1e-7)
    if not good.any():
        return np.nan
    return np.mean(np.sum(p[good] * g[good], axis=1) / (a[good] * b[good]))


def schedule_metrics():
    rows = []
    responses = []
    paired = []
    pval = json.loads((DEST / "validation.json").read_text())["conditions"]
    for case in pval:
        i = case["case"]
        site = case["family"]
        b = int(site == "base")
        j = case["axis"]
        prefix = f"held_{site}_{i:02}_"
        arms = {arm: read(prefix + arm) for arm in "ABCDE"}
        # D and E change observations while sharing the same reachable training target.
        d, e = (arms[k] for k in "DE")
        np.testing.assert_array_equal(d["load_buffer"], e["load_buffer"])
        cd, ce = d["policy_command"], e["policy_command"]
        if site == "ee":
            np.testing.assert_allclose(
                cart(cd[:, 3:6]) + cd[:, 6:9] / 200, cart(ce[:, 3:6]), rtol=0, atol=1e-7
            )
        else:
            v = cd[:, :2] + (cd[:, 9:11] + d["load_buffer"][:, 3:5]) / 200
            ve = ce[:, :2] + e["load_buffer"][:, 3:5] / 200
            np.testing.assert_allclose(v, ve, rtol=0, atol=1e-7)
            np.testing.assert_array_equal(
                np.max(np.abs(v), axis=1) > 0.1, np.max(np.abs(ve), axis=1) > 0.1
            )
        for arm, tr in arms.items():
            assert np.all(np.isfinite(tr["hat_sphere"]))
            regions = {
                "all": slice(1, None),
                "onset": slice(71, 96),
                "late": slice(96, 146),
                "unloading": slice(146, 171),
                "recovered": slice(171, None),
            }
            for ph, s in regions.items():
                for field, hat, truth in [
                    ("velocity", tr["hat_velocity"], tr["velocity"]),
                    ("ee_position", tr["hat_ee"], tr["ee"]),
                    ("ee_force", tr["hat_force"][:, 0], tr["label"][:, 0]),
                    ("base_force", tr["hat_force"][:, 1], tr["label"][:, 1]),
                ]:
                    rows.append(
                        dict(
                            site=site,
                            case=i,
                            axis="xyz"[j],
                            arm=arm,
                            phase=ph,
                            field=field,
                            **metrics(hat[s], truth[s]),
                        )
                    )
            if arm not in "CD":
                continue
            twin = arms["A" if arm == "C" else "B"]
            f = tr["hat_force"][:, b]
            delta = f - twin["hat_force"][:, b]
            amplitude = case["physical_N"]
            gain = delta[:, j] / amplitude
            s = regions["late"]
            responses.append(
                dict(
                    site=site,
                    case=i,
                    arm=arm,
                    axis="xyz"[j],
                    amplitude_N=amplitude,
                    late_gain=np.mean(gain[s]),
                    onset_s=sustained(gain[71:146] >= 0.5, 3),
                    recovery_s=sustained(np.abs(gain[146:]) <= 0.25, 5),
                    cosine=align(f[s], tr["label"][s, b]),
                    direction_error_deg=np.mean(
                        np.rad2deg(
                            np.arccos(
                                np.clip(
                                    np.sign(amplitude) * f[s, j] / np.maximum(norm(f[s]), 1e-12),
                                    -1,
                                    1,
                                )
                            )
                        )
                    ),
                    cross_axis_rms_N=rms(norm(np.delete(delta[s], j, axis=1))),
                    other_site_change_rms_N=rms(
                        norm(tr["hat_force"][s, 1 - b] - twin["hat_force"][s, 1 - b])
                    ),
                    min_root_height_m=tr["qpos"][:, 2].min(),
                    max_tilt_deg=np.rad2deg(
                        np.arccos(np.clip(1 - 2 * np.sum(tr["qpos"][:, 4:6] ** 2, axis=1), -1, 1))
                    ).max(),
                )
            )
        for x, y in (("B", "A"), ("C", "A"), ("D", "C"), ("D", "E")):
            a, g = arms[x], arms[y]
            np.testing.assert_array_equal(a["qpre"][:71], g["qpre"][:71])
            np.testing.assert_array_equal(a["frame"][:70], g["frame"][:70])
            np.testing.assert_array_equal(a["frame"][70, :64], g["frame"][70, :64])
            for ph, s in (("first", slice(70, 71)), ("late", slice(96, 146))):
                for k, p, q in [
                    ("latent", a["latent"], g["latent"]),
                    ("action", a["action"], g["action"]),
                    ("estimated_injected_site_N", a["hat_force"][:, b], g["hat_force"][:, b]),
                    ("estimated_other_site_N", a["hat_force"][:, 1 - b], g["hat_force"][:, 1 - b]),
                    ("estimated_velocity", a["hat_velocity"], g["hat_velocity"]),
                    ("estimated_ee", a["hat_ee"], g["hat_ee"]),
                    ("actual_velocity", a["velocity"], g["velocity"]),
                    ("actual_ee", a["ee"], g["ee"]),
                ]:
                    paired.append(
                        dict(
                            site=site,
                            case=i,
                            comparison=x + "-" + y,
                            phase=ph,
                            field=k,
                            mean_norm=norm((p - q)[s]).mean(),
                        )
                    )
    write("force_conditions", rows)
    write("response", responses)
    write("paired", paired)
    return rows


def free_metrics():
    rows = []
    for i in range(8):
        tr = read(f"free_{i}")
        c = tr["policy_command"]
        for ph, s in (
            ("reset", slice(0, 1)),
            ("warmup", slice(0, 32)),
            ("steady", slice(70, None)),
        ):
            for field, p, g in (
                ("velocity", tr["hat_velocity"], tr["velocity"]),
                ("ee_position", tr["hat_ee"], tr["ee"]),
                ("ee_force", tr["hat_force"][:, 0], tr["label"][:, 0]),
                ("base_force", tr["hat_force"][:, 1], tr["label"][:, 1]),
                ("policy_ee_tracking", tr["ee"], cart(c[:, 3:6])),
            ):
                rows.append(
                    dict(site="free", arm="A", case=i, phase=ph, field=field, **metrics(p[s], g[s]))
                )
            rate = tr["velocity"][s, :2] - c[s, :2]
            rows.append(
                dict(
                    site="free",
                    arm="A",
                    case=i,
                    phase=ph,
                    field="policy_planar_tracking",
                    rmse=rms(norm(rate)),
                )
            )
            ds = tr["hat_sphere"] - tr["sphere"]
            ds[:, 1:] = (ds[:, 1:] + np.pi) % (2 * np.pi) - np.pi
            for j, k in enumerate(("radius_m", "elevation_rad", "azimuth_rad")):
                rows.append(
                    dict(
                        site="free",
                        arm="A",
                        case=i,
                        phase=ph,
                        field=k,
                        rmse=rms(ds[s, j]),
                        mae=np.abs(ds[s, j]).mean(),
                        signed_bias=ds[s, j].mean(),
                    )
                )
    write("free_motion", rows)
    return rows


def world_comparison(name, tr):
    b = int("3212" in name or "tether" in name or "mpc_load" in name)
    if "payload" in name:
        # Centred acceleration of payload COM at decision t. First/last samples undefined.
        g = np.tile([0.0, 0.0, -9.81], (len(tr["ee"]), 1))
        acc = np.full_like(g, np.nan)
        acc[1:-1] = np.diff(tr["finger_com"], n=2, axis=0) / DT**2
        ref = (g - acc) * tr["payload_kg"]
    elif "applied_constant_world" in tr:
        ref = shift(tr["applied_constant_world"][:, b])
    elif b:
        ref = shift(
            -tr["tension_N"].mean(1)[:, None]
            * tr["eye_to_hitch_m"]
            / norm(tr["eye_to_hitch_m"])[:, None]
        )
    else:
        k = next(k for k in tr if k.startswith("gripper_on_"))
        ref = shift(-tr[k])
    # The preceding interval's onset link attitude approximates the substep rotations.
    p = np.einsum("tij,tj->ti", shift(tr["label_to_world"][:, b]), tr["hat_force"][:, b])
    return p, ref


def archives():
    rows = []
    forecasts = []
    contacts = []
    for path in sorted((ROOT / "decoded").glob("*.npz")):
        name = path.stem
        if name.startswith(("held", "free", "dev")) or name.endswith("forecast"):
            continue
        tr = read(name)
        p, g = world_comparison(name, tr)
        t = np.arange(len(p))
        ok = np.isfinite(g).all(axis=1) & (t > 0)
        if name.startswith(("mpc_3015", "mpc_3109")):
            ok &= t >= 50
        masks = {"all": ok, "loaded": ok & (norm(g) > 1.0), "low": ok & (norm(g) <= 1.0)}
        if "3109" in name:
            q = tr["qpos"]
            angle = np.rad2deg(np.arccos(np.clip(1 - 2 * (q[:, -3] ** 2 + q[:, -2] ** 2), -1, 1)))
            rate = shift(-np.diff(angle, prepend=angle[0]) / DT)
            masks.update(
                rotating=masks["loaded"] & (rate > 10), other_contact=masks["loaded"] & (rate <= 10)
            )
        for ph, v in masks.items():
            if not v.any():
                continue
            a, h = p[v], g[v]
            row = dict(
                episode=name,
                phase=ph,
                **metrics(a, h),
                cosine=align(a, h),
                mean_est_norm_N=norm(a).mean(),
                mean_physical_norm_N=norm(h).mean(),
                velocity_rmse=rms(norm(tr["hat_velocity"][v] - tr["velocity"][v])),
                ee_rmse_m=rms(norm(tr["hat_ee"][v] - tr["ee"][v])),
            )
            for j, k in enumerate("xyz"):
                row["corr_" + k] = (
                    np.corrcoef(a[:, j], h[:, j])[0, 1]
                    if min(a[:, j].std(), h[:, j].std()) > 1e-7
                    else np.nan
                )
            rows.append(row)
        # Descriptive event profile. No lag search or conditioning on a later response.
        if any(
            tag in name
            for tag in ("goal_", "wall_", "raw_box", "mpc_3015", "mpc_3109", "tether", "3212")
        ):
            loaded = norm(g) > 1
            for onset in np.flatnonzero(loaded & ~shift(loaded)):
                if (
                    onset < 6
                    or not ok[onset - 5 : onset + 1].all()
                    or loaded[onset - 5 : onset].any()
                ):
                    continue
                direction = g[onset] / norm(g[onset])
                baseline = p[onset - 5 : onset].mean(0)
                for delay in (0, 1, 5, 10, 20):
                    t = onset + delay
                    if t < len(g):
                        contacts.append(
                            dict(
                                episode=name,
                                onset_s=onset * DT,
                                delay_s=delay * DT,
                                projected_reaction_N=g[t] @ direction,
                                projected_est_increment_N=(p[t] - baseline) @ direction,
                            )
                        )
        if (ROOT / "raw" / (name + "_forecast.npz")).exists():
            _, case, arm = name.split("_")
            tag = arm + "z" if case == "3109" and arm != "A" else arm
            path = Path(f"artifacts/final/{case}/311-known-{tag}/episode.npz")
            with np.load(path) as ep:
                start = ep["forecast_start_tick"][len(ep["forecast_start_tick"]) // 2]
            branch = read(name + "_forecast")
            for k in (
                "policy_command",
                "action",
                "qpos",
                "qvel",
                "latent",
                "hat_force",
                "hat_ee",
                "hat_velocity",
            ):
                delta = branch[k][:5] - tr[k][start : start + 5]
                np.testing.assert_allclose(delta, 0, atol=1e-5, rtol=0)
                forecasts.append(
                    dict(
                        episode=name,
                        start=int(start),
                        horizon=len(branch["ee"]),
                        field=k,
                        prefix_max_abs=np.max(np.abs(delta)),
                    )
                )
    write("interactions", rows)
    write("forecasts", forecasts)
    write("contact_onsets", contacts)


def mismatch():
    nominal, plant = (read("blind_3410_" + s) for s in ("nominal", "plant"))
    np.testing.assert_array_equal(nominal["policy_command"], plant["policy_command"])
    rows = []
    for i in range(len(plant["ee"])):
        # State/decoder at decision i. Contact belongs to the interval ending at that decision.
        r = dict(
            t_s=i * DT,
            physical_ee_delta_m=norm(nominal["ee"][i] - plant["ee"][i]),
            physical_velocity_delta_m_s=norm(nominal["velocity"][i] - plant["velocity"][i]),
            decoder_ee_delta_m=norm(nominal["hat_ee"][i] - plant["hat_ee"][i]),
            decoder_ee_force_delta_N=norm(nominal["hat_force"][i, 0] - plant["hat_force"][i, 0]),
        )
        r["physical_contact_delta_N"] = (
            norm(nominal["gripper_on_cone_N"][i - 1] - plant["gripper_on_cone_N"][i - 1])
            if i
            else np.nan
        )
        for key, tr in (("prediction", nominal), ("execution", plant)):
            r[key + "_ee_est_error_m"] = norm(tr["hat_ee"][i] - tr["ee"][i])
            r[key + "_velocity_est_error_m_s"] = norm(tr["hat_velocity"][i] - tr["velocity"][i])
        rows.append(r)
    write("mismatch", rows)


def summary(rows):
    summary = []
    rng = np.random.default_rng(5300)
    for site, arm, phase, field in sorted(
        set((r["site"], r["arm"], r["phase"], r["field"]) for r in rows)
    ):
        group = [
            r
            for r in rows
            if (r["site"], r["arm"], r["phase"], r["field"]) == (site, arm, phase, field)
        ]
        ix = rng.integers(len(group), size=(4000, len(group)))
        for k in (
            "rmse",
            "mae",
            "p95",
            "max",
            "reference_zero_rmse",
            "bias_x",
            "bias_y",
            "bias_z",
            "rmse_x",
            "rmse_y",
            "rmse_z",
        ):
            if k not in group[0]:
                continue
            values = np.array([r[k] for r in group])
            lo, hi = np.quantile(values[ix].mean(1), [0.025, 0.975])
            summary.append(
                dict(
                    site=site,
                    arm=arm,
                    phase=phase,
                    field=field,
                    metric=k,
                    n=len(group),
                    mean=values.mean(),
                    median=np.median(values),
                    ci_low=lo,
                    ci_high=hi,
                )
            )
    write("condition_summary", summary)


def force_output_ranges():
    """Compare unclipped decoder components with the training disturbance support."""
    rows = []
    for pattern in ("held_*", "mpc_*"):
        for path in sorted((ROOT / "decoded").glob(pattern + ".npz")):
            if path.stem.endswith("_forecast"):
                continue
            with np.load(path) as data:
                force = data["decoder"][:, 6:].astype(float) * 100
            for component, bound in enumerate((25, 25, 25, 25, 25, 2.5)):
                measured = force[:, component]
                rows.append(
                    dict(
                        episode=path.stem,
                        site=("ee", "base")[component // 3],
                        axis="xyz"[component % 3],
                        training_bound_N=bound,
                        decisions=len(measured),
                        min_N=measured.min(),
                        max_N=measured.max(),
                        outside_bound=int(np.count_nonzero(np.abs(measured) > bound)),
                    )
                )
    write("output_ranges", rows)


if __name__ == "__main__":
    summary(free_metrics() + schedule_metrics())
    archives()
    mismatch()
    force_output_ranges()
