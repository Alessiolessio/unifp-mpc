# Traceability from the scientific audit to the monograph

Row numbers follow the [audited claim matrix](../../docs/claim_evidence_matrix.md), which gives classifications, exact intervals and competing explanations. The [scientific review](../../docs/scientific_review.md) governs interpretation. Files below are relative to `docs/` unless specified. Chapter 4 gives experimental units and criteria before Chapters 5 and 6 report results. A/B/C/D denote ordinary, conditioned, matched and calibrated ordinary commands in the fixed push. The CSE intervention has its own five arms.

| Row | Manuscript location | Empirical check and scope | Original evidence |
|---|---|---|---|
| 1 | 3, 5.1, App. A | Stateful branching, source/export parity, nine exact prefix checks. Decisions within overlapping histories are dependent. | cse_data/parity.json, cse_data/forecasts.csv |
| 2 | 3.1.1, 3.2.1, 5.3 | Common reachable target and pre-action state, then different actions before contact. Both nominal and explicit force inputs change. | cone_force.md, supplement_push_pairs.csv |
| 3 | 5.2–5.3 | Original fixed goal, paired impulses, speed and final hold on 12 starts. | final_fixed_goal.csv, supplement_push.csv, report_data/push_pairs.csv |
| 4 | 5.3, 7, 8 | Fresh fixed-goal replication and paired mass transfer. B and D each held at some time on 7/12 fresh 1 kg starts. Terminal B/D counts 3/0. | supplement_push.csv, supplement_push_heavy.csv, report_data/push_pairs.csv |
| 5 | 5.4 | Slow loaded towing, connected and disconnected pairs, correction of ordinary speed. | fixed_policy_load_trials.csv, tow_velocity_correction.csv |
| 6 | 5.5, 6.4, App. C | Own-twin sag, pulses and intermittent wall load limit interpretation of mechanical stiffness. | fixed_policy_load_trials.csv, final_pulse.csv, supplement_wall.csv, wall_sliding_trials.csv |
| 7 | 6.1–6.3, 6.6 | Same actor, different task objectives, 39 general geometries, two search seeds. | final_trials.csv, final_methods.md |
| 8 | 6.1, 6.6, 7 | Box strict counts and endpoint errors move differently under independent replanning. | final_pairs.csv, report_data/paired_endpoint_differences.csv |
| 9 | 6.2, App. B | Local cone contact forks and ten repeats at scene 82. Direction of advantage changes at later contact. | cone_force_snapshots.csv, exploration_trials.csv |
| 10 | 6.6 | Vertical and XYZ commands each compared with their own matched controls. General Bz/Cz 20/18 of 24 with an interval spanning zero. | final_pairs.csv, cone_force_trials.csv |
| 11 | 6.3, 6.6 | Towing A/B solved the same assignments. Eligibility and cable clearance matter on steep bearings. | final_trials.csv, final_pairs.csv |
| 12 | 6.7, 7 | Targeted heavy plants gave no consistent rescue. Six box and six cone starts. | final_trials.csv, final_pairs.csv |
| 13 | 3, 6.7 | Informed deterministic prefixes and common future schedules separate model error from downstream task choice. | final_trials.csv, uncertainty_prediction.csv |
| 14 | 6.7 | Foot traction and torso mass/inertia perturbations reused starts. Outcome order depends on the plant. | supplement_mismatch.csv, supplemental_results.md |
| 15 | 4, 6.8 | Registered SUMO versus ordinary UniFP, common box settlement, cone upright, strict and clean hold. | final_trials.csv, supplement_release.csv, supplement_release_dev.csv |
| 16 | 6.8 | Runtime-calibrated comparison uses new SUMO runs on the same starts and reuses frozen UniFP. | supplement_runtime.csv, supplement_runtime_groups.csv, report_data/runtime_paired_intervals.csv |
| 17 | 6.8–6.9 | Equal scheduled evaluations and development-calibrated wall time yield different budgets and outcomes. | final_groups.csv, supplement_runtime_groups.csv |
| 18 | 6.9 | Eight-worker timing on one CPU. Evaluable deadlines refer to plans. Cone misses and the measured maximum are retained. | report_data/pooled_timing_ms.csv, ../artifacts/rollout_benchmark.csv |
| 19 | 5.6 | Decision-aligned hand state after spherical conversion and torso COM velocity over eight schedules. | cse_data/free_motion.csv |
| 20 | 5.6, App. C | Site- and axis-dependent response, gain and recovery under imposed loads. | cse_data/response.csv, cse_data/force_conditions.csv |
| 21 | 5.6, App. C | Common-state virtual-only versus physical-only interventions distinguish immediate feedthrough and delayed response. | cse_data/impulse.json, cse_data/paired.csv |
| 22 | 5.6, App. C | Decoded disturbances diverge from mechanical reactions in contact and release. | cse_data/interactions.csv, cse_data/contact_onsets.csv |
| 23 | 3, 5.6, 7 | Parallel actor and decoder heads. The present interventions do not establish a decoder-mediated settling effect. | cse_data/parity.json, cse_evaluation.md, ../tools/export_policy.py |
| 24 | 3, 6.7–6.9, 7–8 | Numerical reproducibility and the measured system comparison apply to these simulated plants, workloads and endpoints. | scientific_review.md, final_methods.md |

The bilingual summaries pool the two distinct 1 kg fixed-push cohorts for a descriptive count of terminal settling. For B versus A the counts are (5 + 3) versus (1 + 1) across 24 placements. The paired 1.5 kg repeat contributes no extra placement. The cone comparison uses Bz versus A, with 20 versus 18 whole-episode clean releases, and the towing comparison uses B versus A, with the same 17 deliveries in each arm. Each general task has 12 scenes and two optimizer seeds per arm. The extended resumo also gives general box B/A mean errors and strict counts across 15 scenes and two seeds. [Push scores](../../docs/supplement_push.csv) · [Task totals](../../docs/final_groups.csv) · [Paired outcomes](../../docs/final_pairs.csv)

Selected development sequences (short/long push, contact windows, cable crossing, stationary wall, sliding, loaded walking) are illustrated separately from held-out counts. Appendix B describes the task costs; Appendix C identifies the retained hashes and tables. The [evidence register](../../docs/research_evidence.md) also covers development experiments that informed command bounds, contact costs and search budgets.

The training setup in Section 3.1.2.1 uses the archived Isaac Lab 2.2 Spot release at revision `ba30e71`. The reward and randomization tables follow `unifp_spot/envs/spot/spot_pos_force_cfg.py` and the functions in `unifp_spot/envs/base/mdp/{rewards,events}.py`. The checkpoint record links that release to parent training run `e9zgikae`. The tabulated weights and ranges describe the configured training problem.

Section 3.1.2.2 draws the PPO settings from `unifp_spot/envs/spot/agents/rsl_rl_ppo_cfg.py` and the privileged frame dimensions from the Spot environment configuration at the same revision. The force curriculum combines the Spot amplitude overrides, the base configuration’s disturbance scaling and the linear ramp in `unifp_spot/envs/unifp_env.py`. The checkpoint README records the environment count, schedule landmarks and training hardware.
