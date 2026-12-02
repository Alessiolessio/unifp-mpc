"""Rebuild CSE figures and two synchronized clips from retained decision records."""

import argparse
import csv
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cse_scores import DEST, norm, read, world_comparison

FIG = Path("docs/cse_figures")
TRUTH = "#1a635d"
EST = "#a54417"
VIRT = "#695294"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.grid": True,
        "grid.alpha": 0.18,
    }
)


def save(fig, name):
    for ext in ("svg", "png", "pdf"):
        fig.savefig(FIG / (name + "." + ext), dpi=150)
    plt.close(fig)


def both(ax, t, g, p, units):
    ax.plot(t, g, color=TRUTH, label="Physical reference", lw=1.55)
    ax.plot(t, p, color=EST, label="Decoder", lw=1.15)
    ax.set_ylabel(units)


def figures():
    FIG.mkdir(exist_ok=True)
    tr = read("free_7")
    t = np.arange(len(tr["ee"])) * 0.02
    fig, ax = plt.subplots(3, 2, figsize=(9, 5.6), sharex=True, layout="constrained")
    for j, k in enumerate("XYZ"):
        both(ax[j, 0], t, tr["velocity"][:, j], tr["hat_velocity"][:, j], k + " (m/s)")
        both(ax[j, 1], t, tr["ee"][:, j], tr["hat_ee"][:, j], k + " (m)")
    ax[0, 0].set_title("Torso COM velocity · body axes")
    ax[0, 1].set_title("Finger position · yaw axes about hand-command origin")
    ax[0, 0].legend()
    for a in ax[-1]:
        a.set_xlabel("Decision time (s)")
    save(fig, "free")
    fig, ax = plt.subplots(3, 2, figsize=(9, 5.8), sharex=True, layout="constrained")
    for b, site in enumerate(("ee", "base")):
        for j, k in enumerate("XYZ"):
            tr = read(f"held_{site}_{4 * j + 1:02}_C")
            both(ax[j, b], t, tr["label"][:, b, j], tr["hat_force"][:, b, j], k + " (N)")
        ax[0, b].set_title(["Finger injection · walking", "Torso injection · walking"][b])
        ax[-1, b].set_xlabel("Decision time (s)")
    ax[0, 0].legend(["Disturbance buffer", "Decoder"])
    save(fig, "steps")
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.7), layout="constrained")
    rows = list(csv.DictReader((DEST / "response.csv").open()))
    for b, site in enumerate(("ee", "base")):
        a = ax[0, b]
        sub = [r for r in rows if r["site"] == site and r["arm"] == "C"]
        for j, k in enumerate("xyz"):
            vals = [float(r["late_gain"]) for r in sub if r["axis"] == k]
            a.scatter(j + np.linspace(-0.12, 0.12, 4), vals, color=EST)
        a.axhline(1, ls="--", color=TRUTH, label="Unit gain")
        a.axhline(0, color="gray", lw=0.7)
        a.set(
            xticks=[0, 1, 2],
            xticklabels=list("XYZ"),
            ylabel="Incremental axial gain",
            title=["Finger", "Torso"][b],
        )
        a = ax[1, b]
        for arm, col, ls in zip(
            "ABCDE", ["#333333", VIRT, TRUTH, EST, "#3876a0"], ["-", "--", "-", "-", "-."]
        ):
            tr = read(f"held_{site}_01_{arm}")
            a.plot(t, tr["hat_force"][:, b, 0], color=col, ls=ls, label=arm, lw=1.2)
        a.axvspan(1.40, 2.90, color="gray", alpha=0.09)
        a.set(xlabel="Decision time (s)", ylabel="Decoded buffer X (N)")
        a.legend(ncol=5, fontsize=8)
    save(fig, "discrimination")
    rows = list(csv.DictReader((DEST / "force_conditions.csv").open()))
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.4), sharey=True, layout="constrained")
    for ax, site in zip(axes, ("ee", "base")):
        sub = [
            r
            for r in rows
            if r["site"] == site
            and r["arm"] == "C"
            and r["field"] == site + "_force"
            and r["phase"] == "all"
        ]
        x = np.arange(3)
        for k, color, sign, marker in (("rmse", EST, -1, "o"), ("mae", TRUTH, 1, "s")):
            per_axis = np.array([[float(r[k + "_" + j]) for j in "xyz"] for r in sub])
            ax.scatter(
                (x + sign * 0.09)[None, :] + np.linspace(-0.035, 0.035, 12)[:, None],
                per_axis,
                color=color,
                alpha=0.45,
                s=17,
            )
            ax.scatter(
                x + sign * 0.09,
                per_axis.mean(0),
                color=color,
                s=65,
                marker=marker,
                label=k.upper() + " mean",
            )
        ax.set(
            xticks=x,
            xticklabels=list("XYZ"),
            title=site.upper() + " disturbance",
            ylabel="Component error (N)",
        )
    axes[0].legend(fontsize=8)
    save(fig, "errors")
    fig, ax = plt.subplots(3, 2, figsize=(10, 6.5), layout="constrained")
    for a, (name, title, j) in zip(
        ax.flat,
        [
            ("goal_4101_B", "Fixed-goal push · B", 0),
            ("wall_5201_B", "Stationary wall · B", 0),
            ("raw_tether_100_B", "Fixed tow · B", 0),
            ("raw_walking_payload_100_B", "Walking payload · B", 2),
            ("mpc_3109_B", "Released cone · vertical B", 0),
            ("mpc_3109_C", "Failed release · matched C", 0),
        ],
    ):
        tr = read(name)
        p, g = world_comparison(name, tr)
        both(a, np.arange(len(p))[1:] * 0.02, g[1:, j], p[1:, j], "World " + "XYZ"[j] + " (N)")
        a.set_title(title)
    ax[0, 0].legend(["Interaction on robot", "Decoder mapped to world"])
    for a in ax[-1]:
        a.set_xlabel("Time in recording (s)")
    save(fig, "interaction")
    fig, ax = plt.subplots(5, 3, figsize=(12, 9), layout="constrained", sharex="col")
    for b, (case, comp) in enumerate(((3015, 0), (3109, 2), (3212, 0))):
        tr = read(f"mpc_{case}_B")
        t = np.arange(len(tr["ee"])) * 0.02
        p, g = world_comparison(f"mpc_{case}_B", tr)
        both(ax[1, b], t[1:], g[1:, comp], p[1:, comp], "World " + "XYZ"[comp] + " (N)")
        a = ax[0, b]
        start = 9 if case == 3212 else 6
        a.plot(t, tr["policy_command"][:, start + comp], color=VIRT, label="Issued virtual (yaw)")
        a.plot(t, np.zeros_like(t), "k:", label="Injected physical")
        a.set_ylabel("XYZ"[comp] + " (N)")
        a.set_title(["Box 3015 · B", "Cone 3109 · Bz", "Tow 3212 · B"][b])
        both(ax[2, b], t, tr["ee"][:, comp], tr["hat_ee"][:, comp], "Hand " + "XYZ"[comp] + " (m)")
        both(ax[3, b], t, tr["velocity"][:, 0], tr["hat_velocity"][:, 0], "Body vx (m/s)")
        q = tr["qpos"]
        tag = "Bz" if case == 3109 else "B"
        ep = Path(f"artifacts/final/{case}/311-known-{tag}")
        if case == 3109:
            progress = np.rad2deg(
                np.arccos(np.clip(1 - 2 * np.sum(q[:, -3:-1] ** 2, axis=1), -1, 1))
            )
            unit = "Cone tilt (deg)"
        else:
            import json

            info = json.loads((ep / "summary.json").read_text())
            goal = info.get("goal_xy_m", info.get("box_goal_xy_m"))
            if goal is None:
                goal = np.load(ep / "episode.npz")["goal_xy"]
            progress = norm(q[:, -7:-5] - goal)
            unit = "Goal error (m)"
        ax[4, b].plot(t + 0.02, progress, color=TRUTH)
        ax[4, b].set(ylabel=unit, xlabel="Recording time (s)")
    ax[0, 0].legend(fontsize=7)
    ax[1, 0].legend(["Reaction", "Mapped decoder"], fontsize=7)
    ax[2, 0].legend(fontsize=7)
    save(fig, "mpc")


def movies(ffmpeg):
    base = Path("docs/report_media").resolve()
    for name, scene, j in (
        ("held_ee_01_C", "artifacts/spot.mjb", 0),
        ("held_ee_09_C", "artifacts/spot.mjb", 2),
        ("mpc_3109_B", "artifacts/final/3109/311-known-Bz/scene.mjb", 0),
    ):
        tr = read(name)
        with TemporaryDirectory() as temp:
            tmp = Path(temp)
            code = (
                "import sys,numpy as np,mujoco;from pathlib import Path;import report_recordings as r;"
                "r.DEST=Path(sys.argv[1]);q=np.load(sys.argv[3])['qpos'];"
                "r.camera_strip(r.DEST,[q],[mujoco.MjModel.from_binary_path(sys.argv[2])],"
                "[sys.argv[4]],'camera',sys.argv[5])"
            )
            title = (
                "Walking finger pulse" if name.startswith("held") else "Cone 3109 · vertical force"
            )
            env = dict(os.environ, PYTHONPATH="tools:build", MUJOCO_GL="osmesa")
            subprocess.run(
                [
                    ".pixi/envs/default/bin/python",
                    "-c",
                    code,
                    temp,
                    scene,
                    f"artifacts/cse/raw/{name}.npz",
                    title,
                    ffmpeg,
                ],
                check=True,
                env=env,
            )
            t = np.arange(len(tr["ee"])) * 0.02
            if name.startswith("held"):
                p, g = tr["hat_force"][:, 0], tr["label"][:, 0]
                unit = "Finger buffer " + "XYZ"[j] + " (N)"
                reference = "Scheduled label"
            else:
                p, g = world_comparison(name, tr)
                unit = "World reaction X (N)"
                reference = "On hand"
            fig, ax = plt.subplots(2, 1, figsize=(5.12, 2.88), dpi=100, sharex=True)
            fig.subplots_adjust(left=0.18, right=0.97, top=0.92, bottom=0.16, hspace=0.35)
            both(ax[0], t[1:], g[1:, j], p[1:, j], unit)
            ax[0].legend([reference, "CSE"], loc="upper right", fontsize=7, ncol=2)
            both(ax[1], t, tr["ee"][:, 2], tr["hat_ee"][:, 2], "Hand Z (m)")
            ax[1].set_xlabel("Decision time (s)")
            lines = [a.axvline(0, color="#333", ls=":") for a in ax]
            cmd = [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-i",
                str(tmp / "camera.mp4"),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-s",
                "512x288",
                "-r",
                "25",
                "-i",
                "-",
                "-filter_complex",
                "[0:v][1:v]hstack=inputs=2",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(base / ("cse_" + name + ".mp4")),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
                for i in range(1, len(t), 2):
                    for line in lines:
                        line.set_xdata([(i + 1) * 0.02] * 2)
                    fig.canvas.draw()
                    pipe.stdin.write(fig.canvas.buffer_rgba())
                pipe.stdin.close()
                if pipe.wait():
                    raise RuntimeError("video assembly failed")
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movies", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    figures()
    if args.movies:
        movies(args.ffmpeg)
