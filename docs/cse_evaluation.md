# What UniFP’s concurrent state estimator measures in MuJoCo

The iteration-5300 decoder estimated torso velocity and hand position accurately during free motion. Accuracy for physical disturbances depended strongly on the injection site and axis. The finger Z **training-buffer** component had a mean incremental gain of 0.72 and a half-amplitude delay of 0.34–0.38 s. Finger X and Y gains were 0.075 and 0.108. The torso estimate performed about as well as predicting zero. These axis labels matter physically. In one walking pose a +18 N finger-buffer Z command applied approximately **−17.8 N along world X**.

The decoder also responded during wall and cone contact, with substantial underestimation of loads and residual output after contact. This supports using it as an auxiliary signal about sustained loading. The measurements do not support substituting it for integrated physical contact in force-tracking costs, collision checks or release decisions. All new results below form a separate estimator study. The 538 frozen MPC episodes retain their original outcomes. [Numerical tables](cse_data/) · [Three annotated recordings](video_gallery.md#concurrent-state-estimation) · [Machine-verifiable evidence inventory](cse_data/evidence.sha256)

## What the original checkpoint learned

The encoder maps 32 oldest-first frames of 79 float32 entries through 512, 256 and 128 hidden units to 64 latent values. The actor concatenates the **current 79 entries and the latent**, then uses 512, 256 and 128 hidden units to produce 19 joint actions. A separate decoder maps the **same latent** through 128 and 64 hidden units to 12 supervised outputs. Hidden layers use ELUs and output layers are linear. The critic consumes 459 privileged values during training. PPO backpropagates through the actor and encoder. After each mini-batch a separate Adam update at 10⁻⁵ trains encoder and decoder using one mean-square loss per group. Multiplying both prediction and target by 0.2, 0.2, 1 and 1 gives squared-error factors of 0.04, 0.04, 1 and 1 in the already scaled target coordinates. The production ONNX uses the encoder and actor. Decoder outputs are available for offline study and never enter the action path. [ActorCritic](../../unifp-spot/unifp_spot/learning/ppo_cse_pf/actor_critic.py) · [Adaptation update](../../unifp-spot/unifp_spot/learning/ppo_cse_pf/ppo.py) · [Production export](../tools/export_policy.py)

| Decoder indices (zero-based) | Supervision supplied at a decision | Physical interpretation after undoing scale |
|---|---|---|
| 0–2 | 2 × root linear velocity in body axes | Torso **COM** velocity in full body axes, m/s. Native computation rotates free-joint translational velocity into the body frame and adds angular velocity crossed with the torso COM offset. |
| 3–5 | Finger radius, elevation, azimuth, scale 1 | m, rad, rad. Finger-link origin relative to the hand-command center at root position plus yaw rotation of (0.35, 0, 0.12) m. Axes rotate only with yaw. Cartesian results below convert the three outputs through spherical forward kinematics. |
| 6–8 | 0.01 × hidden gripper external-force buffer | N, signed XYZ in the training buffer convention. This is the independently scheduled finger disturbance. |
| 9–11 | 0.01 × hidden base external-force buffer | N, same buffer convention for the torso. |

The executable target builder reads the two external buffers directly. Neither solved object reaction nor a spring proxy calculated from hand tracking supplies these labels. The current physical velocity and position and the disturbance that acted over the preceding integration interval form one time-aligned target. The runner pairs the latest returned target with the stacked observation before sampling the next action. Its initial target placeholder is all zeros. We exclude reset decision zero from supervised disturbance scores and report its physical state-estimation error separately. [Environment and target builder](../../unifp-spot/unifp_spot/envs/unifp_env.py) · [Observation definitions](../../unifp-spot/unifp_spot/envs/base/mdp/observations.py) · [Runner](../../unifp-spot/unifp_spot/learning/ppo_cse_pf/on_policy_runner.py) · [Root-link and COM accessors](../../IsaacLab/source/isaaclab/isaaclab/assets/articulation/articulation_data.py)

Four independently timed streams supplied virtual and external forces at the two sites. At full curriculum the gripper's virtual/external limits were ±40/25 N per component. The base limits were ±30/25 N, with the **external** Z component scaled by 0.1 to ±2.5 N. Each external vector was sampled componentwise, held for 1–3 s, then set to zero. Off intervals were 3.5–9 s at the gripper and 6–12 s at the base. Training delayed the force curriculum to step 36,000 and increased it over 72,000 steps. Virtual commands entered the policy observation scaled by 0.01. The training reward also adds combined virtual and external hand forces divided by 200 N/m to the nominal hand target. The planar velocity shift divides the combined horizontal base forces by 200 N·s/m, with the low-speed walking deadband. Base Z has no planar target shift. [Spot overrides](../../unifp-spot/unifp_spot/envs/spot/spot_pos_force_cfg.py) · [Stream timers and scaling](../../unifp-spot/unifp_spot/envs/base/base_cfg.py) · [Training rewards](../../unifp-spot/unifp_spot/envs/base/mdp/rewards.py)

**Physical force convention.** The training environment first yaw-rotates the buffer, then submits those components to a **link-local** wrench API. The older training implementation used that API's local default. The port explicitly sets the local convention. Thus for buffer **f**, the world force at substep **s** is **Rlink(s) Ryaw(t) f**, applied at the finger or torso COM with zero specified torque about that COM. A lever arm to other joints still generates a moment. Our diagnostic records the buffer, each of four world vectors and the world application points at 200 Hz. The norm and first-substep transformation were checked on every scheduled tick. In a separate airborne trial with initial yaw 0.74 rad, change in whole-robot momentum agreed with integrated world impulse within 0.0027 N·s per component for the finger and 0.0003 N·s for the torso. [Test-only wrench observer](../tests/cse_probe.h) · [Airborne check](cse_data/impulse.json)

**Earlier evidence.** Francisco Affonso's local source history includes the original evaluator at revision `ba30e71` and the port at `dd97c6a`. It skips the initial placeholder and reports per-tick mean *vector error norm*. The recorded seed-0 evaluation used 256 environments, 1,500 ticks, training randomization and all four force streams enabled at full amplitude. The reported forces-on/off values were 0.051/0.046 m/s for velocity, 5.6/1.7 N for gripper disturbance and 2.5/0.3 N for torso disturbance. The original table does not give per-axis active-load gain, half-response time or a decoded EE-position score. Its metrics and load duty differ from the present study. Two additional retained source recordings include actual latent and decoder traces that we used to verify numerical parity. [Original evaluator](../../unifp-spot/scripts/evaluate.py) · [Original results](../../unifp-spot/README.md) · [Source recording protocol](../../unifp-spot/docs/policy_validation.md)

## Diagnostic export and causal replay

We strictly loaded every parameter of the original model from iteration 5300, including decoder weights. A separate CPU ONNX graph exposes 64 latent values, 12 raw predictions and 19 actions. The diagnostic reads the exact native history after the policy step. At that point the buffer still contains the **pre-action** frame used by inference. We save the initial history and each newest frame, check all 31 overlapping frames against the native snapshot at every step, then reconstruct full windows offline. Each frame contains roll/pitch, scaled angular and joint velocities, relative joint angles, previous action, gait sin/cos and issued commands. The first call appends one current frame to 31 zero frames. Recording reads state after inference and decoding runs outside the simulator. Production graph SHA-256 remains `4b1f0b65467b3f85cef03f97a77f79988da138cc627d2219f909a87100a2c060`. [Checkpoint and graph identities](cse_data/parity.json) · [Collector](../tests/cse_collect.py) · [Strict export and verification](../tests/cse_decode.py)

| Inputs | Number of decisions | Max absolute latent difference | Raw decoder difference | Actor difference |
|---|---:|---:|---:|---:|
| Seeded synthetic histories, including zero padding, PyTorch vs diagnostic ONNX | 12 | 4.77×10⁻⁶ | 1.91×10⁻⁶ | 4.77×10⁻⁶ |
| Native histories across this study, PyTorch vs diagnostic ONNX | 41,755 | 9.54×10⁻⁷ | 7.15×10⁻⁷ | 2.86×10⁻⁶ |
| Archived source walking and wall histories, ONNX vs retained source arrays | 650 | 7.16×10⁻⁷ | 3.84×10⁻⁷ | Within 10⁻⁵ absolute/relative tolerance |

All 41,755 diagnostic ONNX actions matched the executed native action and the production ONNX action **exactly**. This count includes shared prefixes, forecast branches and development checks. It is a numerical validation count. In zero-load development comparisons the instrumented and ordinary native runs gave identical issued commands, actions, joint poses, velocities and hand positions. Selected replays verified the archived state/action arrays where retained. The archived finger pulse retained only hand height for this check. Native same-model branching and historical replay regressions also passed. [Parity results](cse_data/parity.json) · [Replay regression](../tests/check_replay.py) · [Branch regression](../tests/check_branching.py)

## Independent schedules and scoring

After two development conditions per site we froze **12 validation conditions per injection site**, each with five paired treatments, for 120 disturbance trajectories. Case index fixes axis, sign, amplitude, hand reach and locomotion. Each axis has positive and negative low/high loads. Finger and horizontal torso magnitudes are 9 and 18 N. Torso Z uses 1 and 2.25 N. Low-amplitude cases stand. High-amplitude cases walk at (0.25, −0.065) m/s. Target Cartesian coordinates are relative to the hand-command center. Signed virtual interventions are 12 N at the finger and 16 N at the torso, with the sign relationship varied by case. The 4.4 s trials use a 1.5 s rectangular load starting at 1.40 s. The high-level command is fixed within each phase while the policy runs closed-loop throughout. The same robot and floor are used across schedules. Twelve schedules per site do not represent twelve robot models. [Predeclared scoring protocol](cse_data/protocol.md) · [Development conditions](cse_data/development.json) · [Exact validation settings](cse_data/validation.json)

| Arm | Virtual command | Physical disturbance | Ordinary position/velocity |
|---|---|---|---|
| A | Zero | Zero | Nominal |
| B | Active | Zero | Nominal |
| C | Zero | Active | Nominal |
| D | Active | Active | Nominal |
| E | Zero | Same as D | Adjusted to D's reachable effective target |

These letters apply **only to the controlled disturbance study**. Archived manipulation episodes retain their established A ordinary, B conditioned, C matched naming. In the five-arm design, D and E share the same time-dependent force-adjusted training target in command coordinates, including the common hidden load. We verified the hand offset or velocity shift and walking deadband numerically. For base Z the matched velocity stays nominal. Divergent subsequent robot poses can lead to different world targets. At the switch, paired histories agree through the preceding decision and all non-command fields agree in the current frame.

Decision time is 0.02t seconds. The command at decision 70 first acts on interval [1.40, 1.42) s. The first nonzero supervised label belongs to decision 71. The first zero label after removal belongs to decision 146. For decision 70 the decoder can see a contemporaneously issued virtual intervention but cannot observe a future physical effect. Position, velocity and decoder output are compared at the decision time. Ground-truth load always comes from the preceding integrated interval. We apply no fitted delay, gain, sign correction or smoothing to improve scores.

We calculate one set of metrics per case and arm before averaging. Vector RMSE is the square root of mean squared Euclidean error. Vector MAE is mean error norm. Bias is estimate minus truth per component. Reported p95 values average within-case percentiles. Intervals resample whole validation conditions with replacement (4,000 draws, seed 5300). They quantify sensitivity to this small, balanced design. Correlated ticks, identical warmups and five branches from one condition supply no independent evidence for generalization. Higher load and walking are confounded by design. [Per-case errors](cse_data/force_conditions.csv) · [Condition summaries and intervals](cse_data/condition_summary.csv)

## Free-motion state estimation

Eight schedules covered standing, forward/backward walking, left/right translation, yaw, reaching and simultaneous reaching/turning/walking. Base rates ramped from the neutral state after decision 32 to (0.32, 0, 0), (−0.25, 0, 0), (0, ±0.24–0.25, 0), (0, 0, 0.6), or (0.24, 0.10, −0.35) in m/s and rad/s. The two reaching schedules moved the yaw-relative target from (0.35, 0, 0.10) to (0.41, 0.13, −0.01) m. No hand object or external wrench was present.

| Steady-state quantity, from 1.40 s | Mean vector RMSE [95% interval] | Mean vector MAE | Mean per-axis RMSE X / Y / Z | Signed bias X / Y / Z | Mean within-case p95 |
|---|---:|---:|---|---|---:|
| Torso COM velocity (m/s) | 0.029 [0.028, 0.031] | 0.027 | 0.021 / 0.011 / 0.017 | −0.018 / −0.002 / +0.008 | 0.046 |
| Cartesian finger position (m) | 0.010 [0.009, 0.012] | 0.009 | 0.006 / 0.005 / 0.005 | +0.002 / −0.001 / −0.001 | 0.016 |
| Finger disturbance, zero true load (N) | 1.195 [1.041, 1.344] | 1.122 | 0.260 / 0.189 / 1.147 | +0.121 / −0.095 / +1.054 | 1.783 |
| Torso disturbance, zero true load (N) | 0.190 [0.149, 0.239] | 0.180 | 0.109 / 0.143 / 0.031 | +0.009 / +0.123 / −0.005 | 0.277 |

The first reset decision had 60.4 mm hand-position error and 0.021 m/s velocity error. Across the shared first 32 decisions the corresponding RMS errors were 16.1 mm and 0.041 m/s. Steady errors in the directly trained hand coordinates averaged 0.007 m radius, 0.012 rad elevation and 0.011 rad azimuth RMS. The policy's **command-tracking** errors over the same steady windows were 0.059 m in hand position and 0.030 m/s in planar velocity. The policy often knew where its hand was even when the hand missed the commanded target. With physical force zero, finger estimates exceeded 1 N on 55.6% of steady decisions on average, with a maximum of 2.67 N. The torso estimate never exceeded 1 N (maximum 0.43 N). A small finger reading alone is weak contact evidence. [Component MAE, bias, percentiles and maxima](cse_data/free_motion.csv)

![Three components of estimated and measured hand position and torso velocity during combined reaching and turning.](cse_figures/free.svg)

*Figure 1. Combined free-motion condition 7. Both traces use the same decision state. Torso velocity follows body axes and hand position follows yaw-relative axes.* [Trajectory](../artifacts/cse/raw/free_7.npz) · [Decoded values](../artifacts/cse/decoded/free_7.npz)

## Estimating independently applied disturbances

| Primary physical-only arm C, 12 conditions per site | Whole-episode RMSE [95% interval], N | Zero-predictor RMSE, N | MAE, N | X / Y / Z RMSE, N | X / Y / Z bias, N | Mean p95 / observed maximum, N |
|---|---:|---:|---:|---|---|---|
| Finger | 6.31 [4.90, 7.82] | 7.90 | 4.32 | 2.66 / 2.56 / 2.08 | +0.08 / −0.16 / +0.81 | 11.76 / 19.00 |
| Torso | 5.56 [3.42, 7.91] | 5.58 | 3.35 | 2.68 / 2.70 / 0.33 | +0.04 / +0.09 / −0.003 | 9.55 / 18.20 |

Finger decoding beat the zero reference on all 12 schedules. The torso did so on six. Lower torso Z error reflects a much smaller training and test range. During the first 0.5 s of loading, finger/torso RMSE rose to 11.58/9.52 N. Late in the pulse it was 9.52/9.49 N against 13.50/9.54 N for zero. During the first 0.5 s after removal it was 2.64/0.13 N. Coexisting state-estimation errors remained relatively small. Whole-episode velocity/hand RMSE averaged 0.033 m/s and 10 mm under finger loads, and 0.035 m/s and 9 mm under torso loads. In these primary arms the minimum root height was 0.499 m and maximum tilt 9.5°. All assigned runs completed. [Errors for all phases and arms](cse_data/force_conditions.csv) · [Per-condition response and posture](cse_data/response.csv)

| Injected buffer axis | Late incremental gain | Off-axis incremental RMS, N | Mean angular error | Cases reaching half amplitude |
|---|---:|---:|---:|---:|
| Finger X | 0.075 | 0.35 | 44.7° | 0/4 |
| Finger Y | 0.108 | 0.73 | 31.5° | 0/4 |
| Finger Z | 0.721 | 0.25 | 2.5° | 4/4 |
| Torso X | 0.007 | 0.016 | 53.8° | 0/4 |
| Torso Y | 0.006 | 0.030 | 67.2° | 0/4 |
| Torso Z | <0.001 in absolute mean | 0.001 | 90.2° | 0/4 |

Gain subtracts the paired unloaded response, then projects onto the signed injected buffer component and divides by its magnitude. Angular error compares the absolute estimate with the applied buffer. The four detectable finger-Z onsets began 0.34, 0.36, 0.36 and 0.38 s after switching. Recovery to within 25% of amplitude began 0.30–0.34 s after removal. Onset requires three consecutive samples, recovery five. Times give the **first** qualifying sample. Other axes never reached half amplitude during the pulse. A small residual after unloading in these cases does not demonstrate recovery from a detected pulse. Some loads also moved the other site's estimate. For torso X injection, incremental finger output changed by 0.97 N RMS on average while torso axial gain was just 0.007. Direction estimates of near-zero vectors have little practical value. [Axis, sign, amplitude, latency and coupling](cse_data/response.csv)

![Physical disturbance buffer and decoder along each injected axis for higher-amplitude walking trials.](cse_figures/steps.svg)

*Figure 2. Six positive walking pulses, one per site and axis. Plots use the supervised buffer units. The torso Z pulse is 2.25 N. Each other pulse is 18 N. Both signs and lower magnitudes enter the tables.* [Schedules](cse_data/validation.json) · [Raw and decoded series](../artifacts/cse/)

![Condition-level RMS and mean absolute errors for all force components.](cse_figures/errors.svg)

*Figure 3. Each small point is one physical-only condition, including its unloaded decisions. Large symbols average the twelve condition summaries. Horizontal offsets separate overlapping observations.* [Source rows](cse_data/force_conditions.csv)

## Does a virtual command look like a physical disturbance?

At the first intervention decision the physical-only intervention C−A changed neither latent, action nor any estimate. The virtual-only intervention B−A changed all three even though joint state, previous frames and current proprioception were identical. For finger interventions the mean latent L2 change was 0.027 and action L2 change 0.283 actor units. Decoded finger force changed only 0.024 N, for a 12 N command. For the base these changes were 0.032, 0.113 and 0.006 N, for a 16 N command. This measures direct command feedthrough. Later differences also include motion, tracking and accumulated history.

| Late mean paired L2 distance | Finger D−C | Finger D−E | Torso D−C | Torso D−E |
|---|---:|---:|---:|---:|
| Estimated force at injected site (N) | 0.294 | 0.266 | 0.031 | 0.016 |
| Encoder latent (network units) | 0.305 | 0.196 | 0.255 | 0.137 |
| Joint actions (actor units) | 0.565 | 0.428 | 0.195 | 0.166 |
| Decoded / actual hand position (m) | 0.0523 / 0.0523 | 0.0118 / 0.0104 | 0.0051 / 0.0051 | 0.0047 / 0.0047 |
| Decoded / actual body velocity (m/s) | 0.0092 / 0.0095 | 0.0073 / 0.0080 | 0.0462 / 0.0441 | 0.0122 / 0.0136 |

With the same physical pulses, finger force RMSE for C/D/E was 6.309/6.315/6.298 N. Torso RMSE was 5.564/5.563/5.563 N. Under A/B with no physical load, the corresponding false-output RMS was 1.133/1.154 N and 0.147/0.152 N. The decoder is weakly sensitive to the visible command itself. It also responds to later physical motion. For physical-only torso trials, the applied pulse changed late actual body velocity by 0.045 m/s on average relative to the unloaded twin. Its estimated body velocity changed by 0.029 m/s, while its estimated torso load changed by only 0.061 N. For the torso, weak sensitivity to virtual inputs coexists with very poor physical-load gain, so it offers little practical discrimination. Changes in the 64-dimensional latent and actor at matched targets supply no causal attribution to any individual latent unit or to the separate 12-value readout. [Paired intervention distances](cse_data/paired.csv)

![Signed-axis gains across held conditions and five treatments for one finger and torso X pulse.](cse_figures/discrimination.svg)

*Figure 4. Upper panels show four primary conditions per axis. Lower panels show the five predeclared arms on walking case 01. Shading marks the scheduled intervention window. The identical pre-intervention segments overlap.* [Response table](cse_data/response.csv) · [Treatment manifest](cse_data/validation.json)

## Contact, cable and payload generalization

Object contact, tendon tension and attached mass were absent from the supervised force buffers. To check for equivalent-load behavior we map the decoded vector back to world axes using the prior interval's initial link attitude and yaw. This approximates the substep transformation when the link rotates during an interval. The comparison uses force **on the robot**. Box, cone and wall reactions negate native mean hand-on-object force, which includes wrist/finger contact. Tether force uses mean solved tension times the direction from hitch to eye, using the end-of-interval cable direction. The hitch can also apply a moment. For the 0.876 kg rigid finger payload, the translational force estimate is m(g−a) using centered differences of COM position at 50 Hz. It includes dynamic acceleration, omits rotational moment and loses both boundary samples. World-axis finger and torso pulses instead use their actual prescribed physical loads. Virtual command, external injection, mechanical reaction and learned estimate are retained or reconstructible separately. [Native contact convention](episode_telemetry.md) · [Force transformations and scoring](../tests/cse_scores.py)

| Illustrative archived B episodes | Loaded decisions (>1 N) | Mean physical / decoded magnitude, N | Vector RMSE, N | Mean direction cosine |
|---|---:|---:|---:|---:|
| Fixed push 100, +12 N virtual | 18 | 4.37 / 1.38 | 4.19 | 0.89 |
| Fixed 50 mm goal 4101, +12 N | 20 | 4.21 / 1.39 | 4.49 | 0.88 |
| Wall 5201, ramp to +10 N | 81 | 13.38 / 4.81 | 11.78 | 0.95 |
| Fixed tow 100, −16 N | 120 | 3.00 / 0.16 | 3.33 | −0.75 |
| Standing / walking payload 100, +2 N | 148 / 148 | 8.60 / 0.95 and 8.60 / 0.85 | 8.07 / 8.17 | 0.80 / 0.77 |
| Synchronized finger pulse 4201, +2 N virtual Z | 20 | 10.89 / 0.72 | 10.66 | 0.39 |
| MPC box 3015, goal-axis B | 85 | 12.81 / 6.79 | 12.35 | 0.48 |
| MPC cone 3109, vertical B | 156 | 23.79 / 6.79 | 23.35 | 0.65 |
| MPC tether 3212, horizontal B | 195 | 5.52 / 0.18 | 6.03 | −0.69 |
| MPC locomotion, unexpected torso pulse | 30 | 23.41 / 0.34 | 23.19 | 0.65 |

The table selects conditioned examples to show physical scale. The CSV includes ordinary and matched arms, all/loaded/low intervals, per-axis correlations, bias, magnitude and state-estimation error. Removing low-force intervals alone makes agreement appear better. In 68 low-load wall decisions, actual reaction averaged 0.007 N and the decoder still averaged 3.39 N. Loaded wall direction agreement was high but world-X force correlation within loaded decisions was only 0.12. On four cone-B contact onsets preceded by five quiet decisions, mean physical force projected along the first reaction direction was 45.0 N. The decoder increment over its preceding mean was 0.21 N. At +100 ms these were 4.01 and 1.07 N. Repeated events within this example are descriptive observations. No time shift or event selection based on decoder response was used. [All intervals, treatments and correlations](cse_data/interactions.csv) · [Contact-onset profiles](cse_data/contact_onsets.csv)

On the selected fixed-goal push, ordinary/conditioned/matched endpoints were 26.6/6.2/24.2 mm from goal. Only the conditioned branch settled. Their loaded mean decoder magnitudes were 1.12/1.39/1.31 N against 4.09/4.21/4.24 N physically. The existing evidence for altered joint actions, contact duration and impulse remains the basis for the settling result. Decoder calibration does not explain the advantage. A persistent directed reaction during wall contact is the clearest example here of partial contact generalization. Cable and payload trials show that sustained loading alone is insufficient. [Fixed-goal outcomes](final_fixed_goal.csv) · [Original mechanism study](supplemental_results.md)

![World reaction and equivalent decoded load on selected push, wall, tow, payload, successful cone and failed cone.](cse_figures/interaction.svg)

*Figure 5. Six illustrative episodes from distinct tasks or branches. The signal is the indicated signed world component. The sliding estimate of payload acceleration uses neighboring physical samples only to construct its offline reference. All policy inputs and decoder outputs remain causal.* [Series and paired controls](../artifacts/cse/raw/) · [Converted metrics](cse_data/interactions.csv)

## Selected plans and execution under mismatch

We replayed archived issued commands for **12 MPC episodes**. Three controllers each ran on common box 3015, cone 3109 and tether 3212 (optimizer 311), and the earlier held torso-pulse episode (optimizer 43). Strict A/B/C results were success/failure/success for the box, success/success/failure for the cone and three successes for the tether. All three completed the loaded walking assignment. Cone B reached strict release at 9.1 s. Its loaded decisions with decreasing tilt faster than 10°/s showed 7.39 N mean decoded versus 23.62 N actual reaction (103 decisions). Remaining loaded decisions showed 5.63 versus 24.11 N (53 decisions). C ended at 102.45° with an invalid planning batch and no loaded decisions during control. This single contrast shows how contact geometry and motion can affect the estimate. It cannot identify a readout that predicts productive contact or release. Archived prefixes and zero-contact periods were retained. [Frozen scores](final_trials.csv) · [Interaction strata](cse_data/interactions.csv)

![Executed virtual commands, measured reaction and mapped estimates, hand position, torso velocity and task progress on selected MPC assignments.](cse_figures/mpc.svg)

*Figure 6. Three conditioned executions. The top row separates the issued yaw-frame command and the independent injected load (zero). The second row compares learned and mechanical reaction in world axes. Hand position is relative to the yaw frame's command origin, and vx is full-body-frame COM velocity. Task progress is post-step and uses its physical timestamp. Box and cone include the original 1 s warmup. Tether time starts after warmup.* [Recorded schedules](../artifacts/cse/raw/) · [Decoded histories](../artifacts/cse/decoded/)

At the central archived replan of each box, cone and tether run we restored the executed snapshot, replayed its *entire* winning policy-command horizon, then returned to the live state. The retained forecast poses and velocities agreed exactly. On all nine 100 ms executed prefixes the issued commands, actions, poses, velocities, latent, estimated force, hand position and base velocity also agreed exactly. Later forecast samples describe the continuation of that particular plan. They are not compared to subsequently replanned commands. [Prefix results](cse_data/forecasts.csv)

One additional branch separates model error from estimator error. On heavy cone 3410, seed 311, matched vertical position, we selected the first winner predicting >10 N hand contact. From execution tick 155 the nominal 3.36 kg cone model and actual 4.20 kg plant executed the same **50 issued policy commands**. The nominal branch reproduced the archived winning trajectory and force. At the final decision, 0.98 s into the forecast, the physical EE positions differed by 3.70 mm. The decoded positions differed by 2.63 mm. Within their own plants the hand estimate errors were 20.1 and 21.2 mm. At that decision the predicted and executed physical interval reaction differed by 4.09 N, while the two decoded force buffers differed by only 0.38 N. These are three distinct comparisons. This single deliberately selected forecast does not estimate mismatch sensitivity across scenes. [Branch identity](cse_data/mismatch_branch.json) · [All decision times](cse_data/mismatch.csv)

## Implications and limits

The hand and velocity readouts are useful for checking whole-body state at the policy clock. A slow disturbance aligned with the finger's favorable **buffer** axis is a plausible source of qualitative load information. Even there, gain and delay depend on pose and on the imposed force convention. A torso readout near zero can coexist with appreciable physical loading and locomotion changes. The actor consumes the larger latent, so the weak torso decoder does not prove that the actor cannot respond to loading. Conversely, successful manipulation or high direction cosine is insufficient evidence of a calibrated contact sensor.

For future predictive control the evidence supports combining state estimates with independently validated physical interaction measurements. It does not justify using the decoder alone for an instantaneous wall-force error, a cable-tension limit, a contact impulse, or deciding that a cone has been released. The axis-isolated pulses differ from the training mixture of simultaneous components and sparse multiple streams. The free-motion cohort uses a single compiled robot, and the contact replays deliberately select a few interacting and failed episodes. The linear readout has no enforced physical force range. All six estimated components stayed within their training disturbance bounds on the 120 five-arm validation trajectories. Across the twelve selected executed MPC traces the finger Z estimate exceeded ±25 N on 33 of 5,570 decisions, reaching 35.46 N in absolute value. We applied no clipping to the predictions. [Unclipped output ranges per trajectory](cse_data/output_ranges.csv) Observed decoded radial positions across all records spanned 0.214–0.563 m, including realized positions beyond the command radius. Actuator saturation was not profiled anew. Nothing here identifies a stiffness law, a real-world sensor calibration or a new MPC success rate.

## Reproduction and data contract

From the project root, use the existing native build and the original export environment. The scripts write to a dedicated diagnostic directory. Rendering and decoding are offline. Run the hash check against retained files before regenerating them on the archived machine.

```bash
sha256sum --quiet -c docs/cse_data/evidence.sha256
export PATH="$PWD/.pixi/envs/default/bin:$PATH"
export PYTHONPATH=build:tools
ninja -C build native_probe
.pixi/envs/default/bin/python tests/cse_impulse.py
.pixi/envs/default/bin/python tests/cse_collect.py dev
../unifp-spot/.venv/bin/python -B tests/cse_decode.py 'dev*'
.pixi/envs/default/bin/python tests/cse_collect.py held
.pixi/envs/default/bin/python tests/cse_collect.py archive
.pixi/envs/default/bin/python tests/cse_mismatch.py
../unifp-spot/.venv/bin/python -B tests/cse_decode.py
.pixi/envs/default/bin/python tests/check_replay.py
.pixi/envs/default/bin/python tests/check_branching.py
```

In the report/plotting Python environment (NumPy, Matplotlib, Python-Markdown and imageio-ffmpeg), from a fresh shell:

```bash
export OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/cse-mpl
python tests/cse_scores.py
ffmpeg_bin=$(python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
python tests/cse_figures.py --movies --ffmpeg "$ffmpeg_bin"
python tools/report_html.py --verify-media --ffmpeg "$ffmpeg_bin"
```

The 192 raw records and paired decoded files include 20 development arms, 120 validation arms, eight free schedules, 21 archived fixed-command executions, 12 executed MPC histories, nine same-model forecasts and two branches of one mismatched plan. Source recordings used for parity are separate. Within each raw NPZ, row t contains the pre-action frame, decision-state truth, frame transformation and issued command, together with the action and its **following** integrated trace (qpos/qvel, applied force or mechanical contacts as applicable). `initial_history` holds the previous complete buffer, `load_buffer` is the following interval's scheduled hidden vector, `applied_world` and `application_com` index four 5 ms substeps at finger/torso, and `applied_constant_world` stores the world-fixed disturbances in archived pulse runs. A zero training buffer during a contact replay leaves the measured mechanical reaction intact. Decoded NPZs contain the aligned 64-latent and 12 raw outputs. Source-only checkouts require the ignored local fixtures, recordings and original checkpoint to reproduce the archive. [Raw records](../artifacts/cse/raw/) · [Decoded records](../artifacts/cse/decoded/) · [Separate diagnostic ONNX](../artifacts/cse/diagnostic.onnx) · [Figures in SVG, PDF and PNG](cse_figures/) · [Statistics and protocol](cse_data/) · [Archived fixtures and software](research_evidence.md)
