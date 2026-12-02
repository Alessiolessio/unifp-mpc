# Article plan

## Proposed title

*Does Force Conditioning Improve Predictive Loco-Manipulation? A Matched-Target Study with UniFP-Spot*

**Central question.** If a pretrained whole-body actor receives the same reachable tracking goal through a virtual-force command or an ordinary position/velocity offset, when does that choice improve the physical outcome, and does the difference survive independent replanning?

**Thesis.** The two encodings produce measurably different joint actions and contact impulses. That difference repeatedly improved terminal settling in a short goal-directed push. Its value for MPC depends on how the planner approaches, loads and releases the object. The strongest reference controller depends on the task and success definition. The CSE diagnostic limits how we can explain those effects.

## Contributions to lead with

1. A stateful policy-in-the-loop MPC implementation for the pretrained UniFP-Spot controller. Prediction branches preserve robot state, observation history, prior action and delayed actuation. Attribute the sampling method to Judo, the hierarchy to Sumo and the original interface and policy to UniFP and UniFP-Spot.
2. A matched-effective-target comparison with two levels of intervention. Restoring the same state tests the immediate motor response. Independently optimizing each interface tests the practical controller. A calibrated ordinary reach checks whether a simple command bias accounts for the favorable push.
3. Paired evidence about the boundary of the benefit. A replicated terminal hold, small and mixed general MPC contrasts, negative heavy-object challenges and a runtime-comparable system comparison make a coherent result. A separate offline decoder study establishes which physical interpretations are justified. [Claims and supporting sources](claim_evidence_matrix.md) · [Prior art](reference_inventory.md)

## Abstract structure

Aim for 180–220 words. Give the result before enumerating the benchmark.

| Sentence group | Content |
|---|---|
| Question and prior | Sampling MPC can steer a pretrained policy. For UniFP a virtual force also offsets the rewarded tracking target, so comparing with an unshifted ordinary command confounds the interpretation. |
| Approach | Introduce the branchable MuJoCo controller, exact reachable match at a common pose, and separate fixed-schedule and independently replanned comparisons. Identify the work as simulation. |
| Primary result | At a prespecified 50 mm box goal, B/C end-settled counts were 5/0 of 12 original and 3/0 of 12 fresh placements. Ordinary calibration nearly recovered mean endpoint accuracy. Mention the terminal speed requirement. |
| Scope of transfer | In the frozen suite, Bz/Cz released 20/18 of 24 general cone assignments on 12 scenes, but neither released any of 12 blind heavy outward-cone assignments. Identify the 538 assignments as 51 scenes. |
| External and mechanistic limits | At comparable runtime, ReLIC settled more boxes and ordinary UniFP released more cones on the shared suite. The decoder localized the hand accurately but its delayed, directional disturbance readout provides insufficient evidence for mechanical force feedback. |

## Section and page budget

Target **10 pages including references**, with figures and tables included in their section allocations. An 8-page version can move the auxiliary CSE panel and detailed work counts to the supplement. Up to 12 pages allows more space for paired plots and the methods needed to interpret them.

| Section | Pages | Argument and evidence |
|---|---:|---|
| Abstract and introduction | 0.85 | Open with the two ways to request the same 60 mm displacement. Explain the distinction between *reaching* and *remaining settled*. Pose the fixed-command and closed-loop questions. |
| Related work | 0.65 | One paragraph each on Sumo/Judo and predictive steering, and on learned position–force control and estimation. Distinguish the published hardware systems from the Spot checkpoint under evaluation. |
| Controller and treatments | 1.45 | Fig. 1. Specify 32×79 history, 64 latent, 19 drives, 50/200 Hz, 100 ms prefix, stochastic CEM selection and separate model transfer. Give the EE/base offset equations, projection, frames and deadband. Define A/B/C/D and the scope of a matched target. State planner access to simulation state. |
| Tasks and inference | 0.85 | Define strict box, cone, clean and tether holds before showing rates. Give physical-scene counts, tiers, paired optimizer seeds, cohort reuse and scene-level intervals. Identify any-time MPC success versus end-of-schedule fixed pushing. |
| Result I — the fixed push | 1.45 | Fig. 2 and Table 1. Start with paired terminal outcomes. Connect pre-contact action and finger divergence to impulse, overshoot and terminal speed. Then show how much an ordinary calibration and a different scoring time recover. |
| Result II — independent planning and model error | 1.40 | Fig. 3 and Table 2. Compare frozen box, vertical/XYZ cone and tether arms, then heavy blind/informed twins. Contrast a small forecast error on a stalled cone with a productive release. Mention robot/ground perturbations in one paragraph. |
| Result III — system comparison and compute | 1.10 | Table 3. Native, equal scheduled work and approximate equal planning time answer different questions. Give strict/clean results, native orientation, p95 and overruns. Explain why reward and arm authority constrain attribution. |
| Estimator diagnostic and interpretation | 0.85 | Fig. 4. Contrast actual hand, desired hand and decoded hand. Give buffer-axis gain and delay, weak torso response and one unloaded residual. Explain the bypassed decoder and why a physical contact cost uses the solver. |
| Discussion, limits and conclusion | 0.65 | Link the positive fixed result to the mixed planner result. Present replanning compensation, finite search and geometry as hypotheses. State the strongest unresolved transfer question. |
| References | 0.75 | Use the selective verified inventory. |
| **Total** | **10.00** | |

## Principal figures

| Figure | Panels, unit of observation and editorial choice |
|---|---|
| **1. Execution and intervention** | Adapt the existing architecture figure. Mark each candidate's copy of the 32-frame history and delay ring, the path from latent to action, and the single executed prefix. Add a small inset illustrating +12 N versus +60 mm at a shared root pose. Label decoder output as an offline readout and solved object reaction as physical. [Architecture](report_figures/architecture.svg) |
| **2. A fixed destination reveals a settling difference** | Use the paired original/fresh placement lines and terminal hold counts. Provide a short B/C trace showing measured impulse or box speed and the final speed window. Label each mass transfer as the same fresh placements. A caption can give the 7/12 versus 7/12 any-time holds for B and D. [Settling](report_figures/goal_settling.svg) · [Selected delivery trace](report_figures/push_delivery.svg) |
| **3. How far the advantage transfers** | Use scene-level paired contrasts for ordinary, conditioned and matched control on the general tasks. Include the six heavy outward-cone scenes alongside general cones with explicit different distributions. Choose selected 3109/311 and reversal 3410/311 only as small illustrations if space permits. Plotting a point for every optimizer repeat as independent would misstate uncertainty. [General outcomes](report_figures/general_outcomes.svg) · [Heavy challenges](report_figures/model_and_budget.svg) · [Selected traces](report_figures/task_traces.svg) |
| **4. What the history encoder makes observable** | One free hand-position panel, a finger-buffer-Z versus torso pulse panel, and one loaded/unloaded contact trace. Captions identify the scheduled buffer, world reaction sign, virtual input, and pre-action clock. State that high-amplitude pulses coincide with walking. Keep the full axis grid in the supplement. [Free motion](cse_figures/free.svg) · [Steps](cse_figures/steps.svg) · [Mechanical reactions](cse_figures/interaction.svg) |

## Principal tables

- **Table 1 — Fixed-goal push.** Rows are original 1 kg, fresh 1 kg, and the same fresh placements at 1.5 kg. Columns give A/B/C/D end-settled counts and all-endpoint mean errors, with B−C discordant counts and descriptive paired intervals. Explain D selection on six development starts and the final 25-tick position/five-tick speed gates. Report the fresh B−D error interval. [Source rows](supplement_push.csv) · [Transfer](supplement_push_heavy.csv) · [Effects](report_data/push_pairs.csv)
- **Table 2 — Within-policy MPC.** Panels for 15 general boxes, 12 general cones, 12 tethers and the two six-scene challenges. List two seeds per scene, strict count, mean endpoint error, B-only/C-only and interval on the paired rate difference. Use distinct units for XY and tilt. Pair each blind and informed result on the same physical plant and initial scene. Give the shared A cone comparator once. [Groups](final_groups.csv) · [Pairs](final_pairs.csv)
- **Table 3 — Whole systems on common fixtures.** Rows are UniFP A, native ReLIC, equal-work ReLIC and runtime-comparable ReLIC. Show box strict/clean, cone upright/strict/clean, policy evaluations/update, frequency, plan p95 and misses per native period. Note the two versus four integration substeps, approximate runtime match and missing UniFP cone cycle timing. Report the supplemental paired intervals in the text. [Frozen work](final_groups.csv) · [Runtime work](supplement_runtime_groups.csv) · [Paired intervals](report_data/runtime_paired_intervals.csv)

## Supplement and thesis material

Keep full joint/actuator maps, source-version parity, contact-frame checks, per-scene assignments and seeds, solver warm-start behavior, snapshot tests, latency distributions, all paired endpoints, and independent reproduction details accessible. Include the earlier axis forks, optimizer random-stream control, signed free pushes, towing calibrations, payloads, pulse twins, wall holds/slides, loaded walking, robot/ground mismatch matrices and reward ablation. Place waveform details, all five CSE arms, output ranges, contact-onset and mismatch branch analyses there. Link selected success and failure videos by scene, seed, model knowledge and criterion. The thesis can develop these as implementation and validation chapters. The technical report remains the experiment-by-experiment reference. [Evidence guide](research_evidence.md) · [CSE report](cse_evaluation.md) · [Video gallery](video_gallery.md)

## Limitations and future work

One checkpoint, one simulated robot and one CPU platform bound the evidence. Geometry and controller development preceded the freeze. Seeds repeat within scenes, the two fresh box masses share placements, and runtime comparisons reuse frozen episodes. Prediction uses privileged state and frictional rigid-body dynamics. Contact impulses, simulation deadlines and hardware safety have different validation requirements. CSE evidence includes one robot/floor, selected interaction replays and an amplitude–gait confound. Cite a positive result and its limiting comparator together.

A future test of general cone advantage would need new outward and inward geometries with prespecified release and contact-location outcomes. A future claim of contact sensing would need independent physical-force references, unloaded negatives and response-time validation across poses and gaits. Neither question is essential to this manuscript. [Scientific assessment](scientific_review.md)
