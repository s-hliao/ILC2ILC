# DistILC: related work

Every reference collected for the paper (2026-10-07 to 2026-10-10), grouped by how it relates to DistILC, closest
prior art first; within each section, the most relevant and best-known entries first. Each entry
appears once; detailed notes and the contrast with our method follow the entries we read.

**Status of each entry**
- **[READ]**: full text (or the stated part) read.
- **[abstract]**: abstract / metadata only.
- **[web]**: a web search confirmed it exists; not read in full.
- **[DBLP]**: bibliographic record only.
- **[memory]**: cited from memory, NOT verified -- check authors / venue / year before citing.

## Positioning (the one-paragraph answer to "how is this different?")

Neural-network ILC (Section 1) runs ILC per reference to (near) convergence, distills the converged FEEDFORWARD into a
network that generalizes across references, keeps a fixed hand-designed feedback loop, and works on smooth tracking of
stable plants. Guided policy search (Section 2) distills trajectory optimization, on hardware through dynamics fitted
from robot samples. DistILC trains a goal-conditioned FEEDBACK policy by regressing onto ONE approximate-model ILC
step per trial (no goal is ever converged), and reuses that same update on the real system -- Jacobians from the
nominal simulator, the measured outcome -- so every real trial updates a network shared across goals: a few trials
adapt it, including goals never flown. Hybrid, contact-rich agile motion (quadruped jumps onto boxes, drifting car)
against sim-to-real RL baselines (PPO+DR, RMA, FADA), also trained on the real systems with privileged data.

What NOT to claim: that a network generalizing ILC across references is new (Arif 2002; Zhang, Wang & Tomizuka 2021;
Chen & Wen 2021), or that fast goal-conditioned iterative correction under a reality gap is new (Chi et al. 2022).
Main exposure: Chen & Wen (same pipeline shape), Ma et al. (generalization + their feedforward-only stability
argument, which our structure probe partly supports -- address it head-on), guided policy search (the conceptual
parent: say why a cheap approximate-Jacobian ILC teacher is preferable to a full trajectory optimizer with fitted
dynamics).

## 1. Neural networks that carry ILC across references (closest prior art)

- [READ via HTML] **Chen & Wen**, "Industrial Robot Trajectory Tracking (Control) Using Multi-Layer Neural Networks
  Trained by Iterative Learning Control", Robotics (MDPI) 10(1):50, 2021; arXiv 1903.00082. https://arxiv.org/abs/1903.00082
  - Network: one MLP per joint (2 x 100 ReLU), an approximate inverse of the robot's inner loop, FEEDFORWARD: a
    non-causal window of the desired trajectory (50 samples, 0.1 s at 4 ms) -> 25 command samples. ABB IRB6640-180.
  - Data: gradient-descent ILC (line search) in the RobotStudio simulator on many smooth trajectories -> (desired,
    refined command) pairs; offline training. Sim-to-real: ILC on the physical robot on 20 trajectories, only the output
    layer fine-tuned. No learned feedback ("no closed-loop action, the system is always stable"). Joint 1, 8 rad/s
    sinusoid: l2 error 58.7 deg -> 14.0 (sim-trained) -> 13.7 (after transfer). Needs a high-fidelity simulator.
  - CONTRAST (closest pipeline shape: sim ILC -> network -> real ILC fine-tune): feedforward inverse vs goal-conditioned
    feedback policy; imitation of per-trajectory ILC solutions vs one-step online regression; real fine-tuning from ILC
    on 20 trajectories vs our 24 jumps (or 2-10 laps) per robot with the same Gauss-Newton update as the sim stage,
    every trial updating all goals; high-fidelity vs deliberately nominal simulator; smooth joint tracking vs hybrid
    contact; no RL / DR baselines.
- [READ] **Ma, Büchler, Schölkopf & Muehlebach**, "A Learning-based Iterative Control Framework for Controlling a Robot
  Arm with Pneumatic Artificial Muscles", RSS 2022. https://www.roboticsproceedings.org/rss18/p029.pdf
  - Network: per-DoF CNN (6 conv + 4 FC, tanh) = FEEDFORWARD; input a non-causal window (+-1 s) of the reference + a
    linear-regression channel; output u_ff[k].
  - Data: ILC run to convergence (40 iterations) ON THE REAL ARM for each of 44 references (lifted model from
    frequency-domain system ID + Kalman disturbance estimate); trained on 31, validated on 13; ~1,760 real trials.
  - Feedback: a FIXED H-inf PID, deliberately not learned (feedforward cannot destabilize an ISS system). CNN + PID
    beats ILC on unseen references (< 0.04 m). No simulation stage.
  - CONTRAST: we learn the closed-loop FEEDBACK policy (they argue against it; our structure probe partly agrees: the
    learned feedback amplified late-push disturbances -- say so); converged per-reference ILC distilled offline vs one
    step per trial online; ~1,760 real trials vs 24 per robot after a nominal-sim stage; smooth tracking vs contact-rich
    jumps; no sim-to-real, no RL / DR comparison.
- [abstract] **Zhang, Wang & Tomizuka**, "Neural-Network-Based Iterative Learning Control for Multiple Tasks", IEEE
  TNNLS, 2021, doi 10.1109/TNNLS.2020.3017158. https://ieeexplore.ieee.org/document/9186361/
  - Position-based ILC compensates each task; the ILC outputs over many tasks are written as a function of the
    reference (position, velocity, acceleration): a linear part + a nonlinear part from complementary networks (general
    + switching). New references get a compensation without new ILC. Robot arm experiments.
  - CONTRAST: distills converged per-task FEEDFORWARD compensation; ours is a feedback policy trained by one ILC step
    per trial, the same update reused on a new robot.
- [DBLP] **Arif, Ishihara & Inooka**, "Generalization of Iterative Learning Control for Multiple Desired Trajectories in
  Robotic Systems", PRICAI 2002, pp. 295-304; also "Experience-Based Iterative Learning Controllers for Robotic
  Systems", J. Intelligent & Robotic Systems 35(4):381-396, 2002. UNREAD (DBLP record only).
  - Per the reviewer: a network stores ILC experience and initializes ILC on new trajectories. Cite as the earliest
    "a network carries ILC across references" precedent.
- [memory] **Li, Zhou & Schoellig**, "Deep neural networks for improved, impromptu trajectory tracking of quadrotors",
  ICRA 2017.
- [memory] **Pereida, Helwa & Schoellig**, "Data-efficient multirobot, multitask transfer learning for trajectory
  tracking", RA-L 2018.
- [memory] **Schoellig et al.**, optimization-based iterative learning for quadrocopter trajectory tracking (ILC
  background).
- [abstract] **Lakshmidevinivas et al.**, "Neural Network Augmented Intelligent ILC for a Nonlinear System", IJCNN 2020,
  doi 10.1109/IJCNN48605.2020.9207260.
  - A network trained offline on logged ILC histories approximates the CONVERGED ILC; its output is the first iterate
    of a new ILC run. CONTRAST: a warm start for per-condition ILC; ours is the policy, no per-goal ILC run follows.
- [abstract] **Patan & Patan**: "Design and convergence of ILC based on neural networks" (ECC 2018); "Neural-network-based
  high-order ILC" (ACC 2019); "Robustness of neural-network-based nonlinear ILC" (ICARCV 2020).
  - The network IS the ILC learning operator (and a model) for ONE repetitive process (pneumatic servo, maglev).
    CONTRAST: the network implements the per-task ILC iteration; ours is the deployed multi-goal policy, ILC its
    training rule. (Taken acronym: "GILC" = generalized ILC, ISNN 2006.)
- [web] "Realization of a neural network controller by using iterative learning control", Korean conference, 1992 --
  ILC generates the training data for a neural controller.
  https://koreascience.or.kr/article/CFKO199211919699902.page?lang=en
- [title only, UNREAD] **Erens**, "Interpolation and neural network based ILC for coping with new references without
  relearning", MSc thesis, TU Eindhoven, 2021 (PDF 0997909_Erens.pdf on research.tue.nl).

## 2. Trajectory optimization distilled into one network

- [web] **Levine & Koltun**, "Guided Policy Search", ICML 2013. https://graphics.stanford.edu/projects/gpspaper/gps_full.pdf
  - The conceptual parent: alternate trajectory-level optimization and supervised learning of a neural feedback
    policy. Hardware variants fit local dynamics from robot trials. CONTRAST: our teacher is one damped Gauss-Newton
    step on the measured outcome through the NOMINAL simulator's Jacobians -- no fitted dynamics, no system ID, no
    solve to optimality; one policy shared across goals, starting from a sim stage. TODO: verify the real-robot sample
    counts of the hardware GPS papers before arguing "fewer trials" against them.
- [memory] **Levine, Finn, Darrell & Abbeel**, "End-to-End Training of Deep Visuomotor Policies", JMLR 2016 (GPS on a
  real robot).
- [READ via HTML] **Goikoetxea & Palacián**, "GCImOpt: Learning efficient goal-conditioned policies by imitating optimal
  trajectories", L4DC 2026, PMLR 331:574-588; arXiv 2604.22724. https://proceedings.mlr.press/v331/goikoetxea26a.html
  - Behaviour cloning of a goal-conditioned MLP (state, goal -> control) on 20,000 FATROP-optimal trajectories per task;
    intermediate states relabelled as goals (~11-15 M samples). Cart-pole, planar / 3D quadrotor, Panda reaching.
  - ALL SIMULATED; they assume an accurate model and full state; sim-to-real and adaptation are future work.
  - CONTRAST: offline optimal demonstrations under an exact model vs error-driven closed-loop ILC targets under a wrong
    model, plus a hardware stage. SAME VENUE as our target: cite and position directly.
- [memory] **Mordatch & Todorov**, "Combining the benefits of function approximation and trajectory optimization", RSS 2014.
- Closed-loop pitfalls of distillation (support our structure-probe finding):
  - [web] "Closed-loop optimisation of neural networks for the design of feedback policies under uncertainty",
    ScienceDirect 2023 -- a network fit to MPC solutions can have near-zero training error yet poor closed-loop
    performance; train in closed loop. https://www.sciencedirect.com/science/article/pii/S0959152423002329
  - [web] "Closed-loop training of static output feedback neural network controllers for large systems: A distillation
    case study", arXiv 2402.19309. https://arxiv.org/html/2402.19309v1
  - [web] "Learning Lipschitz Feedback Policies from Expert Demonstrations: Closed-Loop Guarantees, Generalization and
    Robustness", arXiv 2103.16629. https://arxiv.org/pdf/2103.16629
- [web, search summary] **Panichi et al.**, 2025 journal article: dual-layer coarse-to-refine trajectory optimization +
  variable-impedance landing, distilled into a network by behaviour cloning (quadruped jumping). Title / venue to find.
- [web] "Online Trajectory Planning Through Combined Trajectory Optimization and Function Approximation: Application to
  the Exoskeleton Atalante", arXiv 1910.00514. https://arxiv.org/pdf/1910.00514

## 3. Few real trials with an approximate model (precedent for the hardware stage)

- [READ] **Abbeel, Quigley & Ng**, "Using Inaccurate Models in Reinforcement Learning", ICML 2006, doi
  10.1145/1143844.1143845. https://ai.stanford.edu/~ang/papers/icml06-usinginaccuratemodelsinrl.pdf
  - Start from the model's DDP-optimal policy; fly it; add a time-dependent bias so the corrected model reproduces the
    real trajectory (derivatives along the TRUE trajectory); direction = DDP run to completion in the corrected model
    minus the current policy; step by a LINE SEARCH ON THE REAL SYSTEM. Theorem: converges to a region
    ||grad U||^2 <= 2 K^2 eps^2 scaled by the derivative error. Flight sim +76 % in ~5 real trials; real RC car
    +97 / 88 / 63 % after 5-10 iterations. One maneuver per controller. They call it "an instance of ILC".
  - CONTRAST: they optimize a utility (approximate gradient -> biased stationary region); we root-find a measured
    residual (approximate Jacobian -> exact fixed point under positivity). One damped step, a goal-conditioned network,
    a sim stage, noisy robots. Tested as an arm (hw_abbeel: 36 % vs our 33-35 %, a tie; their derivative point alone,
    --jac-at real, 25 %).
- [READ, pasted 2026-12-04] **Pan, Xing, Reiter, Zhai, Aljalbout & Scaramuzza**, "Learning on the Fly: Rapid Policy
  Adaptation via Differentiable Simulation", IEEE RA-L (accepted Dec 2025); arXiv 2508.21065. https://rpg.ifi.uzh.ch/lotf/
  - Online, no trials: an ensemble of 3 MLPs learns a residual ACCELERATION from a 2-5 s rolling buffer (every 3 s); the
    policy is retrained every 5 s by BPTT in a hybrid sim (point-mass + residual forward, gradient through the
    point-mass ONLY). Quadrotor hover / circle / fig-8 / star, constant or reversing acceleration disturbances, added
    mass + fan. Baselines DATT (PPO + DR + L1) and L1-MPC; hover 0.105 m vs 0.231 / 0.552 under OOD disturbance.
  - Their ablation (Fig. 6): backprop through the residual net adds 30 % time and gives no better policy, i.e.
    accurate forward + simplified-model gradient is enough -- the same split as ours (measured e, f-hat only in G).
  - CONTRAST: their forward pass is still a LEARNED model, so the fixed point is the hybrid model's optimum (they list
    residual bias / noise as the limitation); ours measures e on the deployment system, so no residual is fitted.
    Smooth flight, no contacts; first-order policy gradient, not a GN step on action labels; per-task policy.

- [READ via HTML v2, 2026-12-04] **Ren, Zhu, Xing & Scaramuzza**, "Learning Agile Quadrotor Flight in the Real World",
  RSS 2026; arXiv 2602.10111.
  - LOTF's pipeline (online residual MLP on a sliding buffer, BPTT in nominal + residual model) plus rollouts anchored at
    the latest real state, and an "adaptive temporal scaling" scalar alpha whose gradient uses a closed-loop sensitivity
    S_{k+1} = A_k S_k + B_k du_k/dalpha with the learned model's Jacobians evaluated ON THE REAL ROLLOUT (closest
    overlap with our G, but for one scalar, not the action sequence). Real flight only: shuttle 2.0 -> 7.3 m/s and
    fig-8 2.2 -> 7.2 m/s in ~100 s; payload / clipped props / wind. No ILC, GN, distillation or contacts.
  - CONTRAST: same as LOTF -- the forward model is learned (they list under-modelled boundary regions as a limitation);
    we fit no model and regress onto one GN step on the measured error; hybrid / contact tasks; goal-conditioned net.

- [READ via HTML] **Chi, Burchfiel, Cousineau, Feng & Song**, "Iterative Residual Policy for Goal-Conditioned Dynamic
  Manipulation of Deformable Objects", RSS 2022 (best paper); arXiv 2203.00663. https://irp.cs.columbia.edu/
  - Learns DELTA DYNAMICS: (observed trajectory image, delta action) -> new trajectory image (DeepLabV3+), from 54 M
    simulated rope trajectories; at test time samples 128 delta actions per trial and executes the best; <= 10 real
    trials; actions are 3 (rope) / 4 (cloth) parameters. The network is NOT updated on hardware.
  - CONTRAST: trial-to-trial search over a few open-loop parameters with a frozen learned model, per goal and repeated
    every time; ours updates a closed-loop policy's weights (persists, transfers to unflown goals), uses the nominal
    simulator's Jacobians instead of a learned delta model, ~10^3-10^4 sim episodes instead of 5x10^7.
- [memory] **Deisenroth & Rasmussen**, "PILCO", ICML 2011 -- sample-efficient model-based policy search.
- [abstract] **Suresh & Atkeson**, "Learning Dynamic Rope Manipulation Using Task-Level Iterative Learning Control",
  arXiv 2602.21302, 2026. https://arxiv.org/abs/2602.21302
  - Task-level ILC inverting a simplified robot + rope model (QP); one demonstration; learns directly on hardware;
    100 % within 10 trials on 7 ropes. CONTRAST: supports our thesis (approximate model + real trials); per task, no
    policy, no generalization across goals, no sim stage.
- [READ pp. 1-6] **Pereida, Kooijman, Duivenvoorden & Schoellig**, "Transfer Learning for High-Precision Trajectory
  Tracking Through L1 Adaptive Feedback and Iterative Learning", Int. J. Adaptive Control & Signal Processing, 2018;
  arXiv 1807.05289.
  - An L1 adaptive inner loop forces a reference model; ILC learns the reference input per trajectory; that input
    transfers between quadrotors. Assumes SISO, minimum-phase, PI-stabilizable plants. CONTRAST: transfer by MAKING the
    dynamics equal vs CORRECTING a policy with grounded updates; per trajectory vs a goal-conditioned network; their
    assumptions fail through contact / flight phases.
- [memory, NOT READ -- verify before citing] **Kolter & Ng**, "Policy Search via the Signed Derivative", RSS 2009.
  - Policy search on the real system where the derivative of future states w.r.t. the controls is replaced by its SIGN
    pattern (hand-specified from domain knowledge) -- the update is a descent direction as long as the approximation
    keeps a positive inner product with the true gradient. The extreme of Abbeel 2006's "inaccurate model" line.
  - CONTRAST: the same question as our hardware stage (how little model does a real-trial update direction need?) and
    the same kind of answer as our positivity analysis (an approximate Jacobian works while J_true^T J_approx stays
    positive). Ours: the nominal simulator's full time-varying Jacobian (no hand-specified signs), a Gauss-Newton
    root-find on a measured residual, a goal-conditioned network that a sim stage trains first. Possible ablation arm:
    our stage with sign(J) in place of J.
- [web] **Kolter**, "Learning and Control with Inaccurate Models", PhD thesis, Stanford, 2010.
  https://zicokolter.com/publications/kolter2010thesis.pdf
- [web] **Chatzilygeroudis et al.**, "A survey on policy search algorithms for learning robot controllers in a handful of
  trials", arXiv 1807.02303.
- [web] **Poot, Portegies & Oomen**, "On the Role of Models in Learning Control: Actor-Critic Iterative Learning Control",
  IFAC World Congress 2020; arXiv 2007.00430 -- model-free actor-critic over feedforward basis functions; relevant to our
  value-gradient / residual-critic arms. https://arxiv.org/abs/2007.00430v2
- [web] "Bridging Reinforcement Learning and Iterative Learning Control: Autonomous Motion Learning for Unknown,
  Nonlinear Dynamics" -- a GP dynamics model, feedforward optimized per trial (balancing robot).
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9315427/
- [web] "What Matters for Sim-to-Online Reinforcement Learning on Real Robots", arXiv 2602.20220, 2026 -- reusing data
  from a few preceding real trials helps.

## 4. ILC on legged robots, and quadruped jumping

- [memory: see reference_nguyen_ilc_jumping] **Nguyen et al.**, arXiv 2408.02619 -- the per-goal JumpILC our baseline
  follows (PD landing).
- [READ: method + experiments] **Gori, Degiacomo, Pierallini, Angelini & Garabini**, "Contact-Implicit Optimal Planning
  and Iterative Learning Control for Quadrupedal Robots", IEEE Trans. Industrial Electronics, 2026, doi
  10.1109/TIE.2025.3645471.
  - 2D single-rigid-body contact-implicit trajectory optimization -> IK -> joint references; PD + a model-free P/D-type
    ILC feedforward torque, tau_ff_k = tau_ff_{k-1} + Kp' e_{k-1} + Kd' de_{k-1}. Solo-12, periodic pronking / bounding
    learned "while doing" over 15-20 iterations; +25 % payload, mixed terrain, grass. Metric: joint RMSE. No network.
  - CONTRAST: per-gait joint-tracking feedforward vs a task-level (landing / path) Gauss-Newton step through model
    Jacobians into one goal-conditioned network; single aperiodic jumps; held-out goals.
- [web] **Ding et al.**, "Robust Jumping with an Articulated Soft Quadruped via Trajectory Optimization and Iterative
  Learning" (TO + ILC pronking, per-task reference).
  https://research.tudelft.nl/en/publications/robust-jumping-with-an-articulated-soft-quadruped-via-trajectory-
- [web] **Cheng, Alqaham, Gan & Sanyal**, "Iteratively Learning Muscle Memory for Legged Robots to Master Adaptive and
  High Precision Locomotion", arXiv 2507.13662, 2025 -- ILC + a torque library; joint tracking errors down 85 %. CHECK
  how the library generalizes across tasks. https://arxiv.org/abs/2507.13662v1
- [web] Same group, "Practice Makes Perfect: an iterative approach to achieve precise tracking for legged robots",
  arXiv 2211.11922.
- [web] **Atanassov, Ding et al.**, "Curriculum-Based Reinforcement Learning for Quadrupedal Jumping: A Reference-free
  Design", arXiv 2401.16337, 2024 -- goal-conditioned DRL jumping (landing target, obstacle).
- [web] "Continuous Versatile Jumping Using Learned Action Residuals", arXiv 2304.08663.
- [web] **Apostolides et al.**, "Explosive Jumping with Rigid and Articulated Soft Quadrupeds via Example Guided
  Reinforcement Learning", arXiv 2503.16197, 2025.
- [web] "Impedance Matching: Enabling an RL-Based Running Jump in a Quadruped Robot", arXiv 2404.15096.
- [web] "Learning Task-Specific Dynamics to Improve Whole-Body Control", arXiv 1803.01978 -- iterative learning of
  task-space accelerations; cross-task transfer left as future work.
- [web] "Learning a Structured Neural Network Policy for a Hopping Task", arXiv 1710.00022.

## 5. Sim-to-real baselines and adaptation

- [web] **Peng et al.**, "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization", arXiv 1710.06537 (DR).
- [memory] **Kumar et al.**, "RMA: Rapid Motor Adaptation for Legged Robots", RSS 2021 -- our RMA baseline (and the
  cross-trial variant).
- [web] "FADA: Few-Shot Domain Adaptation via Dynamics Alignment for Humanoid Control", arXiv 2606.28476 -- likely the
  FADA our planner + inverse-dynamics + LoRA baseline follows; CHECK.
- [memory] **Ross, Gordon & Bagnell**, "DAgger", AISTATS 2011 -- the cross-trial RMA student's data collection.
- [web] **Zhao, Queralta & Westerlund**, "Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey",
  arXiv 2009.13303.
- [web] "Simulator Adaptation for Sim-to-Real Learning of Legged Locomotion via Proprioceptive Distribution Matching",
  arXiv 2604.11090 -- < 5 min of hardware data (Go2) to adapt the simulator (contrast: we estimate no parameters).
- [web] "Robot trains robot: Automatic real-world policy adaptation and learning for humanoids", arXiv 2508.12252.
- [web] "Learning Deployable Locomotion Control via Differentiable Simulation", arXiv 2404.02887 (SHAC, quadruped).
- [web, abs+HTML read 2026-12-14; Sec. IV-V only via summary] **Jung, AL-Sunni, Alvarez-Padilla, Manchester, Liu &
  Dolan**, "LLA-MPPI: Rapidly Adaptive Whole-body Control of Legged Robots with GPU-Accelerated Parallel Simulations",
  arXiv 2610.10465 (Oct 2026). Go2; whole-body MPPI plus online selection from a bank of K MJWarp simulators (hypotheses
  enumerated at design time, windowed prediction residual, hysteresis). Hardware: 2.3 kg one-side payload, rear-left leg
  disabled, box delivery, all going to a goal. Sim: 97.5% success vs 25.5% nominal MPPI. Contrast: within-episode
  model selection among pre-listed mismatches, no trials; we learn from repeated trials with one nominal model and
  enumerate nothing. Note: their PPO-DR baselines also handle the side payload (sim).

## 6. Ablations we tested (NOT part of DistILC)

Ideas we implemented, measured and dropped; the final recipe uses none of them. Cite these only alongside the ablation
they support -- together they back the claim that the nominal model's Jacobians plus the measured outcome are enough,
and that learning a critic, the feedback structure or the sensitivity from data does not help.

- [READ pp. 1-9] **Gurumurthy, Kolter & Manchester**, "Deep Off-Policy Iterative Learning Control", L4DC 2023, PMLR 211;
  code github.com/RoboticExplorationLab/Deep-ILC. https://proceedings.mlr.press/v211/gurumurthy23b/gurumurthy23b.pdf
  VG-SAC: a value-gradient loss (the Bellman residual's gradient through APPROXIMATE simulator Jacobians evaluated
  along real rollouts, "just like ILC") added to SAC; 2-3x sample efficiency on cartpole, acrobot, quadrotor, airplane,
  dflex HalfCheetah / Hopper; nominal = simplified / perturbed model. ASSUMPTIONS (relevant to our theory): the
  simulator and reward are "assumed differentiable in most regions of the state action space"; non-smooth / contact
  dynamics are handled "by simply skipping or clipping the gradient updates on transitions with such discontinuities"
  and by hinge losses on the value-gradient terms (ill-conditioned Jacobians); no mode identification, no convergence
  theorem. The critic we started
  from. Audit against exact closed-loop gradients on the GPU sim: its target (next action held fixed) is the OPEN-loop
  gradient, uncorrelated with the closed-loop truth for a feedback policy (r = 0.00); teaching it closed-loop co-states
  diverges (the co-states depend on the actor's gains, which follow the critic). Replaced by regressing onto the ILC's
  own step (`log/dilc/deploy/NOTES.md`, finding 1).
- [memory] **Heess et al.**, "Learning Continuous Control Policies by Stochastic Value Gradients", NeurIPS 2015. The
  learned value gradient, retested in the goal-plane trainer with a fixed critic (vg1; vg2 adds critic-only targets at
  replayed states): steps ~0.8 cosine to the exact ILC step; zero-shot transfer 32 % (vg1) / 21 % (vg2) vs 34 % for
  the exact co-states. A learned gradient only adds error when the exact one is available.
- [memory] **Czarnecki et al.**, "Sobolev Training for Neural Networks", NeurIPS 2017. Our `plane_train.py --k-match`
  fits the network's feedback (d action / d error along each flown jump) to the iLQR gains of the landing cost
  (Riccati on the jump's own finite-difference Jacobians) -- derivative matching in Sobolev training's spirit, though
  only the feedback gains, to a local LQR solution. Motivated by the structure probe (learned feedback 2-4x iLQR's,
  amplifying late in the push). It aligns the gains (cos 0.2-0.85 -> 0.78-0.86) but not transfer (22 % vs 31 % control
  at one weight, 36 % = control at another): not adopted.
- [memory] **Broyden's method** (rank-1 secant update; Broyden 1965). Our `deploy.py --secant` / `--sens-adapt
  goal|shared`: the nominal sim's landing sensitivity S corrected from consecutive real jumps at a goal,
  C += w (de - (S + C) da) da' / |da|^2 (per goal, or shared across goals) -- adapting the sensitivity without
  estimating model parameters. No arm beat the plain model sensitivity (33-34 % vs 33-35 % at 24 jumps); every
  estimated sensitivity predicted the next landing change poorly (cos 0.31-0.47), since one jump's trial noise is
  about one step's effect. (Abbeel et al.'s corrected-model direction, Section 3, was tested the same way: a tie.)

## 6b. Hybrid dynamics, discontinuities and mode cells (for the theory: src/paper/theory)

How the field treats the non-smoothness our convergence analysis has to assume away (distilc_theory.tex, Section
"Mode cells"; continuity_assumptions.md).

- [web] **Burden, Sastry, Koditschek & Revzen**, "Event-Selected Vector Field Discontinuities Yield Piecewise-
  Differentiable Flows", SIAM J. Applied Dynamical Systems 15(2):1227-1267, 2016; arXiv 1407.1775.
  https://arxiv.org/abs/1407.1775 -- discontinuities confined to finitely many smooth surfaces, the field transverse to
  them -> a Lipschitz, PIECEWISE-DIFFERENTIABLE flow with a continuous piecewise-linear (Bouligand) derivative; excludes
  sliding modes / branching. THE reference for our semismooth restatement (kinks, not jumps, within a mode cell).
  Follow-up computing the B-derivative: Council, Revzen & Burden, ASME JCND 2022 (verify).
- [web] **Kong, Council & Johnson**, "iLQR for Piecewise-Smooth Hybrid Dynamical Systems", IEEE CDC 2021; arXiv
  2103.14584. https://arxiv.org/abs/2103.14584 -- mode changes in the forward pass, the SALTATION matrix in the backward
  pass, a reference extension for mode mismatch; "the optimal sequence and timing of these modes are typically not known
  ahead of time". Our straight-through touchdown terms (pogo) are a crude saltation.
- [web] **Suh, Simchowitz, Zhang & Tedrake**, "Do Differentiable Simulators Give Better Policy Gradients?", ICML 2022,
  PMLR 162. https://arxiv.org/abs/2202.00817 -- stiffness / discontinuities BIAS first-order gradient estimates; the
  alpha-order estimator mixes first and zeroth order. Directly relevant: our model-derivative steps across a mode
  boundary are the biased case; RL's zeroth-order estimates = randomized smoothing.
- [web] **Pang, Suh, Yang & Tedrake**, "Global Planning for Contact-Rich Manipulation via Local Smoothing of
  Quasi-dynamic Contact Models", IEEE T-RO 2023; arXiv 2206.10787. https://arxiv.org/abs/2206.10787 -- stochastic
  (RL) and analytic smoothing equivalent on simple systems; plan through smoothed contact modes.
- [web, bibliography only] **Saccon, van de Wouw & Nijmeijer**, "Sensitivity analysis of hybrid systems with state jumps
  with application to trajectory tracking", IEEE CDC 2014; arXiv 1406.2811. https://arxiv.org/abs/1406.2811
- [web, bibliography only -- verify] **Rijnen, Saccon & Nijmeijer**, "Reference Spreading: Tracking Performance for
  Impact Trajectories of a 1DoF Setup", IEEE TCST 28(3):1124-1131, 2020 -- ante- and post-impact references overlapping
  around the nominal impact time, so the tracking error stays meaningful when the impact moves (the analogue of our
  car's arc-length-indexed errors; what a pogo / quadruped error should do). Later: van Steen, van de Wouw & Saccon,
  time-invariant reference spreading (arXiv 2206.04852, 2411.09870).
- [web] **Levine & Abbeel**, "Learning Neural Network Policies with Guided Policy Search under Unknown Dynamics",
  NeurIPS 2014. https://papers.nips.cc/paper_files/paper/2014/hash/6766aa2750c19aad2fa1b32f36ed4aee-Abstract.html --
  time-varying linear-Gaussian dynamics fitted per iteration, a GMM prior ("soft piecewise-linear dynamics") and a KL
  trust region to keep the local fit valid; "numerous contact discontinuities". Mode locality by step size, not
  identified. Our fitted-dynamics arm (src/ilc_pogo runs/hw/gps): 0-9 % at <= 192 trials vs ours 80-87 % at 24-48.
- [memory -- verify] **Westervelt, Grizzle, Chevallereau, Choi & Morris**, "Feedback Control of Dynamic Bipedal Robot
  Locomotion", CRC Press 2007 -- hybrid zero dynamics: the mode sequence is fixed by design and stabilized.
- [memory -- verify] **Todorov**, "Convex and analytically-invertible dynamics with contacts and constraints: theory and
  implementation in MuJoCo", ICRA 2014 -- soft contact: smooth by construction (our quadruped's Jacobian source).

## 7. The car platform

- [web] LLA-MPC-onboard (the car's onboard stack: OptiTrack node, EKF, VESC current control; our hardware layer ports
  it). https://github.com/LLA-Control/LLA-MPC-onboard
- [memory] F1TENTH platform (O'Kelly et al., F1TENTH: an open-source autonomous cyber-physical platform; check venue).
- [memory] Fiala brush tire model (Fiala 1954; as used in Pacejka, "Tire and Vehicle Dynamics") -- the car's nominal sim.

## Also surfaced (less relevant)

- [web] **Xie et al.**, "Iterative Reinforcement Learning Based Design of Dynamic Locomotion Skills for Cassie", arXiv
  1903.09537 -- expert policies distilled into one.
- [web] Hypernetwork distillation for universal morphology control, arXiv 2402.06570.
- [web] Hierarchical learning control inspired by the CNS (teacher-student + DAgger), arXiv 2408.03525.

## Open items

- Verify every [memory] entry (authors / venue / year), first the GPS papers' real-robot sample counts.
- Read Arif et al. 2002 (only the DBLP record so far) and Cheng et al. 2025 (how the torque library generalizes).
- Searches still to run: "iterative learning control" + "policy gradient" / "neural network" in IEEE TCST, Automatica,
  CDC / ACC 2022-2026; Schoellig-lab multi-task / transfer ILC; GPS on legged robots / agile motions.
- Names: "ILC2Real" (the old name) -- no prior use found (2026-10-08); "DistILC" -- no prior use found (web search,
  2026-10-10).
