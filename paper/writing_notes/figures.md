# Figure inventory

All plates listed here are in the compiled manuscript. Figure captions in the chapter sources give the task, units, frame or endpoint as applicable. The experimental charts use the archived vectors or their relabeled equivalents; the associated CSVs index the cases and summaries. Original waveform inputs are identified by the [report plot code](../../tools/report_figures.py), [report evidence register](../../docs/research_evidence.md) and [CSE evidence register](../../docs/cse_evaluation.md). Sources in the table are relative to the repository root unless marked as data. Data paths are relative to `docs/`.

| Position | Figure and purpose | Production and source |
|---|---|---|
| Chapter 3 opening | [Overview of MPPFC](../figures/mppfc_overview.png). Show how whole-body prediction connects task commands to the next observation. | Author-supplied schematic, included directly. |
| 3.2 opening | [Planning and execution in MPPFC](../figures/mppfc_pastel_tone.png). Follow a box push through steps 1–10. | Corrected PNG supplied by the author, included directly. The accompanying text follows a revised approach to a box through sampling, physical prediction, task-specific scoring and execution of the five-tick prefix. Implementation sources include `tools/cem.py`, `tools/box_mpc.py` and `native/world.h`. |
| 3.1.2 opening | [Training the whole-body position–force policy](../figures/policy_training.png). Follow the curriculum, parallel data collection and updates through to the frozen policy. | Author-supplied PNG. The force schedule follows `unifp_spot/envs/spot/spot_pos_force_cfg.py` and `unifp_spot/envs/unifp_env.py` in the policy source release. |
| 3.1.2 | [Tracking rewards during policy training](../figures/training.pdf). Distinguish learning before and during the force curriculum. | Original plot from the shared policy release, `pretrained/spot_unifp/training_curve.csv`, run e9zgikae. Plot track_lin_vel, track_ang_vel and track_ee_force against iteration through 5300. Shading spans 1500–4500. |
| 3.1.3 | [Policy inference and offline state estimation](../figures/policy_inference.jpg). Trace the current observation through the controller and follow the separate diagnostic branch. | Original JPEG supplied by the author. Module dimensions and wiring follow the Spot actor–critic, the production export in `tools/export_policy.py` and the archived diagnostic graph. |
| 3.2.2 | [Simulated Spot and its actuated joints](../figures/robot.tex). Identify the torso, legs, six arm joints and finger. | Annotated actual camera image from the ordinary panel of `docs/report_media/stand_100.mp4` at 1.2 s. The 260 by 198 pixel crop starts at (25, 28). Actuator groups follow the joint mapping in Section 3.1.3. |
| 3.2.1.1 | [Candidate construction and selection](../figures/cem_sampling.png). Follow sampled knots through interpolation, policy rollouts, scoring and elite fitting. | Author-supplied PNG. The text connects Gaussian knot sampling to policy rollouts and execution of the selected prefix. Sources include `tools/cem.py` and `tools/box_mpc.py`. |
| 3.2.1 | [Prediction horizon and executed prefix](../figures/timing.tex). Read physics, policy and planner periods on one time axis. | Original TikZ. docs/final_methods.md, native/rollouts.h |
| Appendix A | [Yaw-relative hand workspace](../figures/frames.tex). Locate the spherical hand workspace in the yaw frame. | Original TikZ. tools/kinematics.py, native/world.cpp |
| 3.2.1 | [Three encodings of a reach](../figures/matching.tex). Compare nominal requests and shared reachable reference. | Original TikZ. docs/final_fixed_goal.csv, docs/cone_force.md |
| 3.2.2 | [Persistent native rollout workers](../figures/pool.tex). Distinguish shared immutable models from per-candidate mutable state. | Original TikZ. native/rollouts.h, native/world.h |
| 3.2.2 | [History at a candidate fork](../figures/snapshot.tex). Identify which past observations travel to each candidate. | Original TikZ. native/rollouts.h, native/world.cpp |
| 3.2.2 | [Snapshot transfer between physical models](../figures/transfer.tex). Follow state, solver warm start and commands between two plants. | Original TikZ. native/world.cpp, docs/final_methods.md |
| 5.3 | [Paired endpoint errors and terminal holds](../figures/goal_settling.pdf) | Vector PDF from `docs/report_figures/goal_settling.pdf`. Data: final_fixed_goal.csv, supplement_push.csv, supplement_push_heavy.csv, report_data/push_pairs.csv |
| 5.3 | [Contact delivery and terminal speed](../figures/push_delivery.pdf) | Vector PDF from `docs/report_figures/push_delivery.pdf`. Data: supplement_push_pairs.csv and selected archived 4101 traces |
| 5.4 | [Velocity and tension during a fixed tow](../figures/fixed_tether.pdf) | Vector PDF from `docs/report_figures/fixed_tether.pdf`. Data: fixed_policy_load_trials.csv and connected/disconnected condition 100 traces |
| 5.5 | [Absolute height and load-induced sag](../figures/fixed_payload.pdf) | Vector PDF from `docs/report_figures/fixed_payload.pdf`. Data: fixed_policy_load_trials.csv and condition 100 unloaded twins |
| 5.6 | [Realized and decoded state in free motion](../figures/free.pdf) | Vector PDF from `docs/cse_figures/free.pdf`. Data: cse_data/free_motion.csv and decision-aligned free-motion traces |
| 5.6 | [Direction-dependent disturbance response](../figures/steps.pdf) | Vector PDF from `docs/cse_figures/steps.pdf`. Data: cse_data/response.csv, cse_data/force_conditions.csv and validation waveforms |
| 5.6 | [Mechanical contact and decoded disturbance](../figures/interaction.pdf) | Vector PDF from `docs/cse_figures/interaction.pdf`. Data: cse_data/interactions.csv, cse_data/contact_onsets.csv |
| 6.1 | [Approach and long oblique push](../figures/box-frames.jpg). Successful long oblique development push. | Archived camera frames at 1, 8, 15.6 s. `artifacts/general_box/baseline/general12/episode.mp4` |
| 6.1 | [An unsuccessful corrective push](../figures/miss-frames.jpg). Unsuccessful oblique push and reach saturation. | Archived camera frames at 1, 10, 20.7 s. `artifacts/general_box/baseline/general62/episode.mp4` |
| 6.2 | [Raising and releasing the cone](../figures/cone-frames.jpg). Contact, tipping and withdrawal at scene 3109. | Archived camera frames at 1, 5, 9.9 s. `docs/report_media/cse_mpc_3109_B.mp4` |
| 6.3 | [Transport using a physical tether](../figures/tow-frames.jpg). Cable geometry during steep transport. | Archived camera frames at 0.1, 2.5, 5.2 s. `artifacts/final/3212/311-known-A/dashboard.mp4` |
| 6.4 | [Lateral motion in loaded wall contact](../figures/slide-frames.jpg). Lateral travel along a loaded wall. | Archived camera frames at 1, 4, 7.8 s. `docs/report_media/sliding_91_67_B.mp4` |
| 6.5 | [Wall sliding and an unexpected torso load](../figures/secondary.pdf) | Vector PDF from `docs/report_figures/secondary.pdf`. Data: wall_sliding_trials.csv, report_data/policy_and_secondary.csv and selected slide/walking traces |
| 6.6 | [Frozen general-task outcomes](../figures/general_outcomes.pdf) | Vector PDF from `docs/report_figures/general_outcomes.pdf`. Data: final_trials.csv, final_pairs.csv, report_data/mpc_groups.csv |
| 6.7 | [Prediction errors along common command continuations](../figures/forecast_error.pdf) | Vector PDF from `docs/report_figures/forecast_error.pdf`. Data: uncertainty_prediction.csv and common-schedule prediction traces |
| 6.8 | [Command authority and selection in the two systems](../figures/systems.tex). Compare direct arm authority, policy-driven joints and schedule selection. | Original TikZ. tests/sumo_common.py, docs/reference_inventory.md, tools/cem.py |
| 6.8 | [Common-fixture endpoints at comparable planning time](../figures/system_endpoints.pdf) | Vector PDF from `docs/report_figures/system_endpoints.pdf`. Data: supplement_runtime.csv, report_data/runtime_paired_intervals.csv |
| 6.9 | [Heavy-object challenges and planning budgets](../figures/model_and_budget.pdf) | Vector PDF from `docs/report_figures/model_and_budget.pdf`. Data: final_groups.csv, final_pairs.csv, supplement_runtime_groups.csv, report_data/pooled_timing_ms.csv |
| B.3 | [Contact location, reach saturation and cable clearance](../figures/contact_failures.pdf) | Vector PDF from `docs/report_figures/contact_failures.pdf`. Data: cone_force_snapshots.csv and selected cone, oblique push and steep tow telemetry |
| C.1 | Payload support and finger disturbance, shown as two physical setups | Two archived camera crops. Sources and times are listed below. |
| C.1 | [Incremental response to a physical pulse](../figures/fixed_pulse.pdf) | Vector PDF from `docs/report_figures/fixed_pulse.pdf`. Data: final_pulse.csv, fixed_policy_load_trials.csv and loaded/unloaded traces |
| C.1 | [Intermittent stationary wall loading](../figures/fixed_wall.pdf) | Vector PDF from `docs/report_figures/fixed_wall.pdf`. Data: supplement_wall.csv and condition 5201 force/position trace |
| C.2 | [Virtual and physical interventions](../figures/discrimination.pdf) | Vector PDF from `docs/cse_figures/discrimination.pdf`. Data: cse_data/impulse.json, cse_data/paired.csv, cse_data/force_conditions.csv |
| C.2 | [Decoder outputs during executed manipulation](../figures/mpc.pdf) | Vector PDF from `docs/cse_figures/mpc.pdf`. Data: cse_data/forecasts.csv, cse_data/interactions.csv and executed MPC traces |

## Camera panels and remaining artwork

The camera images use the existing robot model. Video timestamps include any recorded warmup. Multi-panel strips use the same crop at each time. The stills in Appendix C use the right camera in `docs/report_media/stand_100.mp4` at 1.8 s and the left camera in `docs/report_media/cse_held_ee_09_C.mp4` at 2.1 s. The slide and both box sequences use the full camera panel. The cone and tow sequences use the replay camera area from their respective dashboards. Timing labels refer to the source video. The figure captions identify the selected conditions; frozen rates are shown separately.

All requested task families have an illustration or measured trace. No scientific artwork requires author assistance. Official cataloging and approval sheets are administrative inserts in the preliminary pages.

For `model_and_budget` and `system_endpoints`, the archive plotting routines and data were reused with the present controller label MPPFC. Only the manuscript copies were regenerated.

The [fixed-push sequence](../figures/push-frames.jpg) from placement 4101 is retained for possible later use. Chapter 1 currently opens without an illustration.
