# Structure and style

Tommaselli’s System Design source introduces the deployed architecture with an inference diagram before developing its component algorithms. Its results section places setup, baselines and failure-sensitive measurements close together. We adopted the inference-first sequence: one executed prefix, the policy that realizes it, the physical measurement and the optimizer. The chapter opens with the author’s high-level system diagram. The more detailed control cycle introduces Section 3.2, where the reader already knows the policy interface. The policy section introduces impedance-inspired targets, training and inference. The planner section follows candidate generation, physical prediction and task-specific scoring in execution order. Blue identifies planning, violet identifies the policy and green identifies native rollout workers in the supporting diagrams.

Gianluca’s English introduction puts an overview image before the specific objectives. Its development source moves between subsystem diagrams, equations and tests at different scales. Chapter 1 opens in prose, using a blocked passage to connect anticipation, contact loading and whole-body coordination. The pipeline overview leads into the objective and four specific aims. Its USPSC class, A4 proportions, numbered hierarchy, Latin Modern typography and chapter organization inform the institutional layout. This electronic working copy uses single-sided pages and open chapter starts. A signed or corrected version label belongs to the author and course.

The Go1 project has separate controller, experimental-procedure and results files. This distinction matters particularly here because the same word “success” can denote several endpoints. Chapter 4 defines the timing and physical criteria before Chapters 5 and 6 use them. Theory appears where it explains a decision or a comparator. We did not import the examples' prose, personal records or bibliographies.

## Chapter outline

| Chapter | Reader's question |
|---|---|
| Introduction | When do force commands improve manipulation over hand-position and base-velocity commands alone? |
| Related Work | How do learning, predictive control and their combination coordinate a quadrupedal manipulator? How do classical and learned controllers specify the relation between force and motion? |
| System design | What travels into each forecast and what returns to execution? |
| Experimental methodology | What is paired, what is fixed and when is a task scored? |
| Policy characterization | At common initial states, which responses change and how do they affect the object? |
| Predictive results | Which capabilities persist under independent search, model error and a shared physical score? |
| Discussion and future work | Which explanations survive calibration and what evidence would distinguish the remainder? |
| Conclusion | Which engineering and scientific objectives were achieved within simulation? |

## Conventions

Use SI units and zero-based indices. Use yaw-relative axes for hand commands, full body axes for torso velocity and explicit link/world frames for physical disturbances. Identify the body on which a reaction acts. A/B/C/D are defined for the relevant experiment; spell out the five decoder branches because their letters differ. Reserve “release” for the physical hold. Pair a selected scene with a distribution or a reverse example. Captions give enough information to interpret the printed panel without a video. Put longer mappings, diagnostic traces and archive paths in appendices. Use linked inline citations in square brackets, including a comma and space between numbers, as in Tommaselli. The bibliography uses the USPSC English numerical style. Administrative exceptions and version provenance are in the institutional note.

The revised heading hierarchy uses the body’s Latin Modern Roman family, with weight and size distinguishing levels. The campus example and Gianluca’s source both enable the optional uppercase chapter setting. Gianluca also switches the heading family to Roman. Tommaselli uses the article class. Numbered sections and subsections use English title case, including major words after a hyphen. Short articles, conjunctions and prepositions follow the author's examples. Opening prose uses the normal first-line indent, including after a heading. Captions, keywords and the bibliographic lines above the abstracts have their own alignment.
