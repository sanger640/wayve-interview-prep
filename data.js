// Wayve Labs MEGA Interview Prep — Curated Data for Alikasim Budhwani
window.PREP_DATA = {
  alexQuestions: [
    {
      q: "Why do you want to join Wayve Labs / MEGA instead of staying in a traditional robotics startup or pure academic lab?",
      a: "At Autonomique I've seen firsthand how much engineering goes into getting a single-task dual-arm humanoid policy from 90% to 96% in production—and how brittle task-specific pipelines are when layouts or objects change. In my MASc research, I've seen that self-supervised, zero-label world models and play-trained critics can generalize across unseen geometries and policies. MEGA is one of the very few teams combining foundation-model scaling with real-world manipulation embodiments—and I want to build the generalizable intelligence layer rather than hand-tuning one factory cell at a time."
    },
    {
      q: "From deploying ACT and Diffusion Policy in live automotive production, what actually broke between 90% and 96%+?",
      a: "Three concrete things: (1) Subtle covariate shift & contact-rich insertion timing—millimeter pose/calibration drift causes jamming or toppling right at contact; (2) Teleop data quality over raw quantity—inconsistent operator demonstrations create multimodal hesitation in Diffusion/ACT; (3) Latency & action-chunking jitter—keeping inference deterministic at 50 Hz on Jetson AGX Orin while coordinating PLC I/O, grippers, and visual servoing. That's actually why I'm so passionate about test-time safety filtering and world-model verification."
    },
    {
      q: "How do you bridge high-level multimodal reasoning (VLMs) with 50 Hz contact-rich low-level control?",
      a: "Decoupled asynchronous hierarchies with clean interfaces: a slower (2–10 Hz) VLM/VLA backbone outputs semantic subgoals, latent action tokens, or coarse trajectory priors, while a fast (50 Hz) reactive visuomotor policy (flow/diffusion/ACT) closes the loop on proprioception, wrist cameras, and contact cues—optionally gated by a lightweight safety critic/world-model verifier when clearances are tight."
    },
    {
      q: "What's the hardest technical lesson you learned in your MASc research recently?",
      a: "Never trust an offline metric or a single architecture assumption without diagnostic 'killing checks.' When we first replaced simulator copies with a learned world model, naive collision-mesh sampling hid 48% of points on internal cut planes, Procrustes rotation choked gradients, and MSE damped knife-edge topples to ~15°. Fixing those systematically—ending with trajectory-coherent residual flow matching and a 1-camera point-cloud model with 0.0008 viewpoint gap—taught me that representation geometry and temporally coherent uncertainty matter more than just throwing parameters at the problem."
    },
    {
      q: "Where do you see yourself contributing most in the first 6 months as a founding Roboticist on MEGA?",
      a: "Building the physical foundation and feedback loop that lets MEGA's researchers iterate fast on real hardware in Sunnyvale: (1) bringing up and hardening dual-arm, dexterous-hand, mobile-manipulator, and humanoid rigs with clean hardware-agnostic adapters; (2) scaling low-latency teleoperation (VR/WebXR, SpaceMouse, leader-follower) and automated data-quality/calibration checks for the flywheel; (3) deploying VLA, imitation-learning, and RL policies at 50 Hz, tracing failures across hardware, software, and ML, and building rigorous real-world evals and regression tests."
    },
    {
      q: "How do you handle 0→1 ambiguity when hardware, software, and the model are all changing at once?",
      a: "By building clean abstraction boundaries and fast diagnostic 'killing checks.' At Autonomique I separated the production workflow from per-state policy strategies and hardware adapters so we could swap embodiments or policies without rewriting the cell. In my thesis, whenever a learned world model underperformed, I ran targeted autopsies (e.g., isolating hidden collision-mesh points or a 34 mm stereo camera offset) before touching architecture. That discipline keeps a 0→1 lab moving fast without drowning in mystery bugs."
    }
  ],

  questionsForAlex: [
    "How is MEGA thinking about the pre-training data mix right now—how much leverage comes from cross-embodiment robot teleop vs. web video / human manipulation data vs. simulation?",
    "In your experience going from SayCan and MM1 to manipulation foundation models at Wayve Labs, what is the single biggest bottleneck right now: data diversity, post-training/RL, or real-world evaluation?",
    "How does MEGA think about test-time compute or world-model verification for contact-rich manipulation—is safety/reliability handled inside the policy or via a separate verifier/critic?",
    "What embodiments and real-world benchmarks is the Sunnyvale team prioritizing over the next 6–12 months?",
    "What distinguishes the researchers and engineers who thrive most on this team in their first year?"
  ],

  pytorchDrills: [
    {
      id: "pt1",
      title: "Silent Broadcasting in Action-Chunk MSE Loss",
      level: "Core",
      topic: "Shapes & Broadcasting",
      symptom: "Loss decreases smoothly during training, no errors are raised, but the policy predicts the exact same constant action regardless of observation.",
      code: `import torch
import torch.nn as nn

class ActionMLP(nn.Module):
    def __init__(self, obs_dim=16, act_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.ReLU(),
            nn.Linear(64, act_dim)
        )
    def forward(self, x):
        return self.net(x)  # shape: (B, 1)

model = ActionMLP()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

for step in range(200):
    obs = torch.randn(32, 16)
    target = obs[:, 0] * 2.0  # shape: (32,)
    pred = model(obs)         # shape: (32, 1)
    loss = criterion(pred, target)
    opt.zero_grad()
    loss.backward()
    opt.step()`,
      hints: [
        "Print pred.shape and target.shape right before criterion(pred, target).",
        "What does (32, 1) - (32,) broadcast to in PyTorch? Every prediction is compared against EVERY sample in the batch!"
      ],
      explanation: "`pred` has shape `(32, 1)` while `target` has shape `(32,)`. PyTorch silently broadcasts `(32, 1) - (32,)` to `(32, 32)`, computing the pairwise MSE between every prediction and every target in the batch! The optimal solution for pairwise MSE is to predict the batch mean `E[target]` (a constant).",
      fix: `pred = model(obs).squeeze(-1)  # shape: (32,) matching target
assert pred.shape == target.shape, f"{pred.shape} != {target.shape}"
loss = criterion(pred, target)`
    },
    {
      id: "pt2",
      title: "Double Softmax & Wrong Dim in Classification / Discrete Action Head",
      level: "Core",
      topic: "Loss & Numerical Stability",
      symptom: "Training accuracy plateaus near random chance and gradients are tiny even when overfitting a single batch.",
      code: `import torch
import torch.nn as nn
import torch.nn.functional as F

class GripperHead(nn.Module):
    def __init__(self, d=64, num_classes=3):
        super().__init__()
        self.fc = nn.Linear(d, num_classes)

    def forward(self, h):
        logits = self.fc(h)
        return F.softmax(logits, dim=0)

model = GripperHead()
criterion = nn.CrossEntropyLoss()
h = torch.randn(16, 64)
y = torch.randint(0, 3, (16,))
out = model(h)
loss = criterion(out, y)`,
      hints: [
        "There are TWO bugs here: check what nn.CrossEntropyLoss expects as input, and check the `dim` argument of softmax.",
        "CrossEntropyLoss internally applies log_softmax. Passing probabilities causes double-softmax; dim=0 normalizes across the batch instead of classes."
      ],
      explanation: "Two classic bugs stacked together: (1) `nn.CrossEntropyLoss` expects **raw unnormalized logits**, not probabilities—applying `F.softmax` before it compresses the dynamic range into `[0,1]` and kills gradients; (2) `dim=0` applied softmax across the batch dimension instead of the class dimension (`dim=-1`).",
      fix: `class GripperHead(nn.Module):
    def __init__(self, d=64, num_classes=3):
        super().__init__()
        self.fc = nn.Linear(d, num_classes)

    def forward(self, h):
        return self.fc(h)  # return raw logits (B, C) for CrossEntropyLoss`
    },
    {
      id: "pt3",
      title: "Missing zero_grad() & Broken Autograd via .item() / detach()",
      level: "Core",
      topic: "Autograd & Training Loop",
      symptom: "Loss oscillates wildly on one branch, and on the auxiliary penalty term `param.grad` is completely unaffected by the penalty.",
      code: `for obs, act in loader:
    pred = policy(obs)
    mse = ((pred - act) ** 2).mean()
    # Add smoothness penalty on action magnitude
    reg = 0.1 * (pred.detach().abs().mean())
    loss = mse + reg
    loss.backward()
    opt.step()`,
      hints: [
        "Look at two things: what happens to gradients from the previous iteration, and what does `.detach()` do inside `reg`?",
        "Without `opt.zero_grad()`, gradients accumulate across steps. With `.detach()`, `reg` has no gradient path back to `policy`."
      ],
      explanation: "(1) `opt.zero_grad(set_to_none=True)` is missing, so gradients accumulate indefinitely across batches. (2) Calling `.detach()` on `pred` inside `reg` severs the computation graph, so the regularization term contributes 0 gradient to the weights (it only inflates the logged loss scalar).",
      fix: `for obs, act in loader:
    opt.zero_grad(set_to_none=True)
    pred = policy(obs)
    mse = ((pred - act) ** 2).mean()
    reg = 0.1 * pred.abs().mean()
    loss = mse + reg
    loss.backward()
    opt.step()`
    },
    {
      id: "pt4",
      title: "Train/Eval Mode & BatchNorm Running Stats Bug",
      level: "Core",
      topic: "Inference & Evaluation",
      symptom: "Validation accuracy is great on batch size 64, but single-frame robot inference (batch size 1) outputs garbage and sometimes crashes.",
      code: `def evaluate_on_robot(model, single_obs):
    # single_obs: (1, 3, 224, 224)
    # model contains BatchNorm2d and Dropout
    pred = model(single_obs)
    return pred.cpu().numpy()`,
      hints: [
        "What mode is `model` in by default after training? What happens to BatchNorm2d with batch size 1 in train mode?",
        "Also check memory/graph tracking and whether `.numpy()` works if `pred` still requires grad."
      ],
      explanation: "Three bugs in 3 lines: (1) `model.eval()` was never called, so Dropout stays active (random noise at 50 Hz!) and BatchNorm tries to compute batch variance on `B=1` (raises ValueError or corrupts running stats). (2) Missing `with torch.inference_mode():` (or `torch.no_grad()`) leaks activation memory and slows inference. (3) Calling `.numpy()` on a tensor with `requires_grad=True` throws a RuntimeError.",
      fix: `@torch.inference_mode()
def evaluate_on_robot(model, single_obs):
    model.eval()
    pred = model(single_obs)
    return pred.detach().cpu().numpy()`
    },
    {
      id: "pt5",
      title: "Unregistered Submodules in Python List",
      level: "Core",
      topic: "nn.Module Mechanics",
      symptom: "Model runs forward pass on CPU without error, crashes with device mismatch on GPU, and optimizer barely updates anything.",
      code: `class MultiLayerEncoder(nn.Module):
    def __init__(self, dim=128, depth=4):
        super().__init__()
        self.layers = [nn.Linear(dim, dim) for _ in range(depth)]
        self.out = nn.Linear(dim, 32)

    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))
        return self.out(x)

model = MultiLayerEncoder().cuda()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)`,
      hints: [
        "Inspect `list(model.named_parameters())`—are the 4 linear layers actually registered?",
        "Plain Python `list` hides `nn.Module` children from `.parameters()`, `.to(device)`, and `state_dict()`."
      ],
      explanation: "Storing `nn.Linear` modules inside a plain Python `list` prevents PyTorch from registering them. Thus `.cuda()` never moves them to GPU (causing CPU/CUDA mismatch), `model.parameters()` omits them (they never train!), and `state_dict()` won't save them.",
      fix: `self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(depth)])`
    },
    {
      id: "pt6",
      title: "Causal Attention Mask Sign / Boolean Convention Bug",
      level: "Intermediate",
      topic: "Transformers / ACT",
      symptom: "Autoregressive action transformer cheats during training (near-zero train loss) and completely collapses during autoregressive rollout.",
      code: `import torch
import torch.nn as nn

T, B, D = 16, 8, 128
layer = nn.TransformerEncoderLayer(d_model=D, nhead=4, batch_first=True)
x = torch.randn(B, T, D)

# Attempt to create causal mask (prevent attending to future tokens)
mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
out = layer(x, src_mask=mask)`,
      hints: [
        "In PyTorch `nn.MultiheadAttention` / `TransformerEncoderLayer`, does `True` in a boolean `attn_mask` mean ALLOW or BLOCK?",
        "`torch.tril` sets lower-triangle (past+present) to True and upper-triangle (future) to False!"
      ],
      explanation: "In PyTorch's `nn.TransformerEncoderLayer` (`src_mask`), a boolean value of `True` means **this position is NOT allowed to attend (masked out)**! Using `torch.tril` masks out the past and lets every token attend ONLY to the future—causing total train-time leakage and rollout collapse. Use `torch.triu(..., diagonal=1)` for boolean masks (or `-inf` in upper triangle for float masks).",
      fix: `# True = masked out (future tokens j > i)
mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
out = layer(x, src_mask=mask)`
    },
    {
      id: "pt7",
      title: "Conditional Flow-Matching / Diffusion Target & Broadcast Bug",
      level: "Robotics/WM",
      topic: "Flow Matching / Diffusion Policy",
      symptom: "Flow-matching world model trains to low loss, but ODE sampling drifts wildly away from the data distribution.",
      code: `def flow_matching_loss(net, cond, x1):
    # x1: (B, N, 6) clean target residual
    B = x1.shape[0]
    x0 = torch.randn_like(x1)
    t = torch.rand(B, device=x1.device)
    xt = (1 - t) * x0 + t * x1
    v_pred = net(xt, cond, t)
    v_target = x0 - x1
    return ((v_pred - v_target) ** 2).mean()`,
      hints: [
        "Check TWO things: (1) shape of `t` when multiplying `(B, N, 6)`, and (2) the sign of the velocity `d/dt [(1-t)x0 + t*x1]`!",
        "d/dt [(1-t)x0 + t*x1] = x1 - x0, NOT x0 - x1! And `t` needs shape `(B, 1, 1)`."
      ],
      explanation: "Two subtle bugs: (1) `t` has shape `(B,)` so `(1 - t) * x0` fails to broadcast with `(B, N, 6)` unless reshaped to `(B, 1, 1)`. (2) For linear interpolation `x_t = (1 - t) x_0 + t x_1` from noise `x_0` to data `x_1`, the exact velocity field is `dx_t/dt = x_1 - x_0`, NOT `x_0 - x_1`. Reversing the sign pushes ODE integration away from the data!",
      fix: `t = torch.rand(B, 1, 1, device=x1.device)
xt = (1.0 - t) * x0 + t * x1
v_pred = net(xt, cond, t.squeeze(-1).squeeze(-1))
v_target = x1 - x0  # dx_t / dt
return ((v_pred - v_target) ** 2).mean()`
    },
    {
      id: "pt8",
      title: "In-Place Operation Breaking Autograd in Residual Block",
      level: "Intermediate",
      topic: "Autograd Internals",
      symptom: "Forward pass works, `loss.backward()` crashes with: `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`.",
      code: `class ResMLP(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h += x          # residual add
        h = self.fc2(h)
        h.relu_()       # in-place ReLU
        return h`,
      hints: [
        "Look at `h += x` right after `torch.relu(...)` and `h.relu_()` right after `self.fc2(h)`.",
        "ReLU backward needs the post-ReLU output `h` to compute the mask `(h > 0)`, so modifying `h` in-place via `h += x` overwrites the tensor saved by `torch.relu`!"
      ],
      explanation: "`torch.relu` saves its output `h` to compute the backward mask `(h > 0)`. Doing `h += x` mutates `h` in-place, corrupting the saved tensor needed for ReLU's backward pass. Always use out-of-place `h = h + x` and `F.relu(h)` unless you explicitly verify autograd safety.",
      fix: `def forward(self, x):
    h = torch.relu(self.fc1(x))
    h = h + x
    h = torch.relu(self.fc2(h))
    return h`
    },
    {
      id: "pt9",
      title: "Twin-Q Safety Critic Target & Polyak EMA Bug",
      level: "Robotics/WM",
      topic: "RL / Safety Critics",
      symptom: "Critic Q-values explode to +1000 or collapse to -1, and the target network appears identical to the online network on step 1.",
      code: `def update_critic(q1, q2, q1_targ, q2_targ, s, a, margin, s_next, a_next, gamma=0.95, tau=0.01):
    # Safety Bellman target: (1-gamma)*margin + gamma*min(margin, V(s'))
    v_next = torch.min(q1_targ(s_next, a_next), q2_targ(s_next, a_next))
    target = (1 - gamma) * margin + gamma * torch.min(margin, v_next)

    loss = ((q1(s, a) - target) ** 2).mean() + ((q2(s, a) - target) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    # Polyak EMA update
    for p, pt in zip(q1.parameters(), q1_targ.parameters()):
        pt.data = tau * p.data + (1 - tau) * pt.data`,
      hints: [
        "Is `target` wrapped in `torch.no_grad()`? And check the shapes of `margin` vs `v_next`, plus whether `q2_targ` is even updated!",
        "Also `pt.data = ...` replaces the Tensor object instead of updating in-place with `pt.data.lerp_` / `copy_`."
      ],
      explanation: "Three classic RL/critic bugs: (1) Computing `target` without `with torch.no_grad():` backpropagates gradients into `q1_targ`/`q2_targ` (semi-gradient TD requires a detached target!). (2) `q2_targ` was never Polyak-updated. (3) Reassigning `pt.data = ...` is bad practice; use `with torch.no_grad(): pt.mul_(1 - tau).add_(p, alpha=tau)`.",
      fix: `with torch.no_grad():
    v_next = torch.minimum(q1_targ(s_next, a_next), q2_targ(s_next, a_next))
    target = (1.0 - gamma) * margin + gamma * torch.minimum(margin, v_next)

loss = F.mse_loss(q1(s, a), target) + F.mse_loss(q2(s, a), target)
opt.zero_grad(set_to_none=True)
loss.backward()
opt.step()

with torch.no_grad():
    for net, targ in [(q1, q1_targ), (q2, q2_targ)]:
        for p, pt in zip(net.parameters(), targ.parameters()):
            pt.mul_(1.0 - tau).add_(p, alpha=tau)`
    },
    {
      id: "pt10",
      title: "Quaternion Sign Ambiguity & Normalization NaN in 3D Pose Loss",
      level: "Robotics/WM",
      topic: "3D Geometry & Rotation",
      symptom: "Object rotation loss spikes randomly to NaN or oscillates violently on objects rotating past 180°, even though predicted orientation looks visually identical.",
      code: `def quat_geodesic_loss(q_pred, q_true):
    # q_pred, q_true: (B, 4)
    q_pred = q_pred / q_pred.norm(dim=-1, keepdim=True)
    dot = (q_pred * q_true).sum(dim=-1)
    angle = 2.0 * torch.acos(dot)
    return angle.mean()`,
      hints: [
        "Remember two facts about unit quaternions: `q` and `-q` represent the EXACT same 3D rotation, and what is the derivative of `acos(x)` at `x = ±1.0`?",
        "At `dot = 1.0`, `d/dx acos(x) = -1/sqrt(1 - x^2) = -inf` → instant NaN! And `dot < 0` penalizes `-q` as a 360° error."
      ],
      explanation: "Three classic 3D-robotics PyTorch bugs: (1) `q` and `-q` are the same rotation, so you must take `dot.abs()` (double-cover). (2) `d/dx acos(x)` is infinite at `x = ±1` (exact match!), causing immediate NaN gradients unless you clamp to `1 - 1e-6` or use `1 - dot^2` / `atan2` loss. (3) Division by `norm` needs `eps=1e-8` (or `F.normalize`).",
      fix: `def quat_geodesic_loss(q_pred, q_true):
    q_pred = F.normalize(q_pred, dim=-1, eps=1e-8)
    q_true = F.normalize(q_true, dim=-1, eps=1e-8)
    dot = (q_pred * q_true).sum(dim=-1).abs().clamp(max=1.0 - 1e-6)
    # Smooth, NaN-free alternative: (1.0 - dot).mean() or 2 * acos(dot)
    return (2.0 * torch.acos(dot)).mean()`
    },
    {
      id: "pt11",
      title: "AMP GradScaler + Gradient Clipping Order Bug",
      level: "Intermediate",
      topic: "Mixed Precision & Stability",
      symptom: "With fp16 AMP enabled on H100, gradient clipping threshold `max_norm=1.0` effectively stops the model from learning at all.",
      code: `scaler = torch.cuda.amp.GradScaler()

for batch in loader:
    opt.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.float16):
        loss = compute_loss(model, batch)
    scaler.scale(loss).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(opt)
    scaler.update()`,
      hints: [
        "What is the magnitude of `param.grad` right after `scaler.scale(loss).backward()`?",
        "Gradients are multiplied by the scale factor (e.g., 65536)! Clipping before unscaling clips everything down by 65536×."
      ],
      explanation: "`GradScaler` multiplies the loss by a huge scale factor (default 65536) to avoid fp16 underflow. Calling `clip_grad_norm_` *before* `scaler.unscale_(opt)` clips the *scaled* gradients to 1.0, shrinking true gradients to `~1e-5`! You must call `scaler.unscale_(opt)` first (or use `bfloat16` on H100 where `GradScaler` isn't even needed).",
      fix: `scaler.scale(loss).backward()
scaler.unscale_(opt)  # unscale BEFORE clipping!
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(opt)
scaler.update()`
    },
    {
      id: "pt12",
      title: "Dataset Train/Val Leakage & Image Channel Order Bug",
      level: "Robotics/WM",
      topic: "Data Pipelines & Vision",
      symptom: "Offline validation loss looks unrealistically low (0.002), but closed-loop policy fails completely on unseen episodes.",
      code: `# episodes: list of 100 robot episodes, each 200 timesteps
all_frames = [frame for ep in episodes for frame in ep]  # 20,000 frames
perm = torch.randperm(len(all_frames))
train_set = [all_frames[i] for i in perm[:18000]]
val_set   = [all_frames[i] for i in perm[18000:]]

# Image preprocessing from OpenCV (H, W, 3) uint8 BGR -> tensor
img_t = torch.from_numpy(cv2_img).float().view(3, 224, 224) / 255.0`,
      hints: [
        "Check TWO bugs: (1) how train/val was split on sequential robot episodes, and (2) what `.view(3, 224, 224)` does to an `(H, W, 3)` image!",
        "Randomly splitting frames leaks adjacent 20ms frames between train & val! And `.view` scrambles pixels—you need `.permute(2, 0, 1)` (plus BGR→RGB)."
      ],
      explanation: "Two devastating robotics-ML bugs: (1) **Episode leakage**—splitting individual frames randomly puts frame `t` in train and `t+1` (20 ms later) in val, making val loss meaningless; always split by **episode / scene**. (2) **`.view(3, 224, 224)` scrambles spatial layout** instead of transposing channels—use `cv2.cvtColor(..., COLOR_BGR2RGB)` and `.permute(2, 0, 1).contiguous()`.",
      fix: `# 1. Split strictly by episode / scene
train_eps, val_eps = episodes[:90], episodes[90:]

# 2. Proper BGR->RGB and HWC->CHW
rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
img_t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float() / 255.0`
    },
    {
      id: "pt13",
      title: "Action-Chunk Temporal Ensembling & Relative-Frame Delta Bug",
      level: "Robotics/WM",
      topic: "Policy Deployment (ACT / VLA)",
      symptom: "Policy works in open-loop replay, but on the real robot at 50 Hz the arm drifts sideways whenever the wrist rotates 90° and jitters between chunks.",
      code: `import torch

# policy outputs delta_pos_eef in END-EFFECTOR frame: (H, 3)
# current_pos_base: (3,), R_base_from_eef: (3, 3)
def apply_action_chunk(current_pos_base, R_base_from_eef, delta_pos_eef):
    # Bug 1: adding EEF-frame delta directly in base frame!
    target_pos_base = current_pos_base + delta_pos_eef[0]
    return target_pos_base

# Bug 2: Temporal ensembling weights (k > 0 should weight OLDER or NEWER chunks?)
def ensemble_actions(preds_list, k=0.01):
    # preds_list: list of predicted actions for current timestep t, oldest first
    weights = torch.exp(-k * torch.arange(len(preds_list), dtype=torch.float32))
    # forgot to normalize weights!
    stacked = torch.stack(preds_list, dim=0)
    return (weights[:, None] * stacked).sum(dim=0)`,
      hints: [
        "Check the coordinate frame of `delta_pos_eef` vs `current_pos_base` (how do you rotate a vector from EEF frame into base frame?).",
        "In `ensemble_actions`, what happens when you sum `weights * stacked` without dividing by `weights.sum()`?"
      ],
      explanation: "Two classic real-robot deployment bugs: (1) Adding an EEF-frame delta directly to a base-frame position ignores wrist rotation—you must rotate it via `R_base_from_eef @ delta_pos_eef[0]`. (2) Summing unnormalized exponential weights scales the action magnitude by the number of overlapping chunks (e.g., 10×!), causing violent saturation/jitter; always divide by `weights.sum()`.",
      fix: `def apply_action_chunk(current_pos_base, R_base_from_eef, delta_pos_eef):
    delta_base = R_base_from_eef @ delta_pos_eef[0]
    return current_pos_base + delta_base

def ensemble_actions(preds_list, k=0.01):
    weights = torch.exp(-k * torch.arange(len(preds_list), dtype=torch.float32))
    weights = weights / weights.sum()
    stacked = torch.stack(preds_list, dim=0)
    return (weights[:, None] * stacked).sum(dim=0)`
    },
    {
      id: "pt14",
      title: "Variable-Embodiment Token Padding Without Attention Mask",
      level: "Robotics/WM",
      topic: "Multi-Embodiment VLA",
      symptom: "Cross-embodiment model trains fine on 14-DoF dual-arm data, but accuracy collapses on 7-DoF single-arm robots whose unused joint/camera tokens are zero-padded.",
      code: `import torch
import torch.nn as nn

class EmbodimentEncoder(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.enc = nn.TransformerEncoderLayer(d_model=d, nhead=4, batch_first=True)

    def forward(self, tokens, valid_mask):
        # tokens: (B, N, D), valid_mask: (B, N) bool where True = valid token
        h = self.enc(tokens)              # Bug 1: no key_padding_mask!
        return h.mean(dim=1)              # Bug 2: averages over padded tokens!`,
      hints: [
        "Two bugs: (1) padded tokens participate in self-attention, and (2) `h.mean(dim=1)` divides by `N` instead of the number of valid tokens!",
        "Remember PyTorch's convention: `src_key_padding_mask` expects `True` for PADDED (ignored) positions, which is `~valid_mask`."
      ],
      explanation: "(1) Without `src_key_padding_mask=~valid_mask`, valid robot tokens attend to zero-padded dummy tokens, corrupting representations for lower-DoF embodiments. (2) Taking `h.mean(dim=1)` averages in the padded outputs and shrinks the pooled vector norm by `valid_count / N`. Use masked mean pooling!",
      fix: `def forward(self, tokens, valid_mask):
    # PyTorch src_key_padding_mask: True = ignore/pad
    h = self.enc(tokens, src_key_padding_mask=~valid_mask)
    m = valid_mask.unsqueeze(-1).float()
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)`
    }
  ],

  systemDesigns: [
    {
      id: "sd1",
      title: "Deploy a Generalist Manipulation Policy (VLA + Low-Level Flow/Diffusion) on a Dual-Arm Humanoid at 50 Hz",
      tag: "Real-Time Control & Edge Inference",
      prompt: "Design the onboard runtime architecture to deploy a multimodal foundation model (VLA, ~5 Hz) paired with a learned manipulation action head (50 Hz) on a dual-arm humanoid performing contact-rich assembly/pick-and-place.",
      rubric: [
        {
          step: "1. Clarify Requirements & Budgets",
          points: [
            "Latency budget: 20 ms per control tick (50 Hz) on Jetson AGX Orin / onboard GPU; end-to-end camera-to-torque jitter < 5 ms.",
            "Action representation: Dual-arm 6-DoF EEF or joint-space chunking (e.g., H=16–50 steps) + gripper states.",
            "Safety & uptime: E-stop, joint/torque limits, workspace fences, deterministic watchdog if inference stalls."
          ]
        },
        {
          step: "2. Asynchronous Dual-Rate Architecture",
          points: [
            "Slow loop (2–5 Hz): High-level VLM/VLA consumes head/wrist RGB + language instruction → outputs latent goal embedding or sub-task token.",
            "Fast loop (50 Hz): Lightweight Flow/Diffusion/ACT action expert conditions on latest latent goal + fresh wrist RGB + 50 Hz proprioception → outputs action chunk.",
            "Temporal ensembling / receding-horizon execution smooths chunk boundaries and absorbs inference latency."
          ]
        },
        {
          step: "3. Hardware Abstraction & Cross-Embodiment Portability",
          points: [
            "Anchor on your Autonomique design: layered autonomy stack separating workflow/state-machine from per-state policy strategies and robot-specific hardware adapters (CAN-FD, grippers, PLC I/O).",
            "Canonicalize observations/actions in robot-base or EEF frame so the same policy interface transfers across dual-arm rigs."
          ]
        },
        {
          step: "4. Safety, Fallbacks & Monitoring",
          points: [
            "Hard layer (1 kHz): Joint position/velocity/torque clamps, self-collision checks, CAN-FD heartbeat watchdog.",
            "Soft/Predictive layer: Play-trained reachability critic gating a lightweight world-model verifier when near clutter.",
            "Telemetry: Ring-buffer logging of synchronized RGB, proprio, action chunks, and intervention flags for failure autopsy."
          ]
        }
      ]
    },
    {
      id: "sd2",
      title: "End-to-End Teleoperation Data Flywheel & Post-Training Pipeline for 100 Robots",
      tag: "Data Scaling & Flywheel",
      prompt: "Design the data collection, curation, storage, and post-training/DAgger pipeline to scale manipulation data across 100 heterogeneous robots (dual-arm, mobile manipulators, humanoids).",
      rubric: [
        {
          step: "1. Synchronized Capture & Calibration",
          points: [
            "Hardware-synced timestamps (PTP/hardware trigger) across multi-view RGB-D, proprioception, tactile/F-T, and VR/SpaceMouse teleop commands.",
            "Automated pre-shift calibration checks (hand-eye extrinsics, camera drop-frame detector, gripper zeroing) so bad calibration never pollutes the lake."
          ]
        },
        {
          step: "2. Data Quality & Multimodal Filtering",
          points: [
            "Lesson from Autonomique: operator hesitation/idle frames ruin Diffusion/ACT. Auto-trim dead time, flag jerky velocities, score grasp smoothness.",
            "Schema: Embodiment-tagged Parquet/WebDataset/LeRobot-style episodes with versioned camera intrinsics/extrinsics and success/failure metadata."
          ]
        },
        {
          step: "3. Pre-Training vs. Post-Training Loop",
          points: [
            "Pre-training: Cross-embodiment self-supervised / behavior cloning over unified observation-action tokens.",
            "Post-training (DAgger / RL / On-Deployment): Surface high-uncertainty or safety-filter-flagged states from fleet rollouts → prioritize targeted human interventions or imagination-based RL."
          ]
        },
        {
          step: "4. Evaluation & Regression Gates",
          points: [
            "Never deploy a checkpoint based on offline MSE alone! Gate releases on: (a) MuJoCo/Isaac Sim regression suite, (b) shadow-mode replay on held-out real episodes, (c) staged canary rollout on 2–5 physical robots."
          ]
        }
      ]
    },
    {
      id: "sd3",
      title: "Deploy a Real-Time World-Model Safety Filter on a Physical Robot with 1-Camera Depth",
      tag: "Directly Maps to Your Thesis!",
      prompt: "Design the production system to run your 'Second Thoughts' safety filter (critic gate + 1-camera point-cloud flow world model + trust-region edit) on a physical robot without simulator state.",
      rubric: [
        {
          step: "1. Perception Front-End (No Privileged State)",
          points: [
            "1-camera RGB-D (e.g., RealSense/Zed) → fast instance segmentation (SAM2/FastSAM tracked across frames) → back-project masked depth to robot-frame point clouds → FPS sample NK=24 visible pts/object.",
            "Handle depth holes, wrist occlusion, and stereo/mono calibration offsets cleanly (cite your 34 mm MuJoCo stereo bug!)."
          ]
        },
        {
          step: "2. Latency Budget & Metacontrol Gating",
          points: [
            "Policy runs at 50 Hz; safety filter checks every mΔt (e.g., 5–10 Hz).",
            "Play-trained WM critic runs in <1 ms on every check. Only on ~15–25% flagged checks do we spawn K=4–8 batched coherent-flow rollouts in parallel on GPU (TensorRT/torch.compile, ~15–30 ms)."
          ]
        },
        {
          step: "3. Trust-Region Action Editing & Fallbacks",
          points: [
            "Batched evaluation of critic-gradient + Adam candidate offsets within trust-region radius r.",
            "If time budget expires or no safe edit exists within r: hold/slow smoothly rather than issuing an unverified jump; log the state for DAgger."
          ]
        },
        {
          step: "4. Online Physics Adaptation",
          points: [
            "Maintain a rolling ring buffer of recent 0.4 s body-frame contact clips per tracked object; feed into the unfrozen ICL cross-attention module so hidden mass/COM/friction adapts automatically after first contact."
          ]
        }
      ]
    },
    {
      id: "sd4",
      title: "Sim-to-Real Evaluation Harness for General-Purpose Manipulation Foundation Models",
      tag: "Simulation & Evaluation",
      prompt: "Design an automated evaluation platform in MuJoCo/Isaac Sim that reliably predicts real-world performance of candidate VLA/manipulation checkpoints across diverse scenes and embodiments.",
      rubric: [
        {
          step: "1. Benchmark Taxonomy (Paired & Stratified)",
          points: [
            "Stratify by generalization axis: (a) seen objects/new poses, (b) unseen scanned GSO meshes, (c) clutter/shelf/tote constraints, (d) hidden physics perturbations (mass/COM/friction), (e) sensor & execution noise.",
            "Always run paired seeds across candidate vs. baseline checkpoints for statistical power (McNemar / binomial tests)."
          ]
        },
        {
          step: "2. Closing the Sim-to-Real Correlation Gap",
          points: [
            "Match real robot empirically measured execution noise (e.g., 2.5 mm RMS tracking snippets), camera noise/FOV, and contact parameters.",
            "Track correlation (Spearman/Pearson R) between sim rankings and a small weekly real-robot eval set; audit any divergence (like your killing checks!)."
          ]
        },
        {
          step: "3. Metrics Beyond Binary Task Success",
          points: [
            "Report task success AND irreversible side-effect rate (topples, drops, excessive contact force), cycle time, smoothness/jerk, and recovery rate."
          ]
        },
        {
          step: "4. Cluster Orchestration & Reproducibility",
          points: [
            "Containerized (Docker/Apptainer) headless GPU workers (SLURM/Ray), deterministic seeds, JSONL per-episode logs + auto-rendered failure autopsy videos for the worst 5% episodes."
          ]
        }
      ]
    },
    {
      id: "sd5",
      title: "Cross-Embodiment Action & Observation Interface for Mobile Manipulators + Humanoids",
      tag: "Cross-Embodiment / MEGA Core",
      prompt: "MEGA wants one foundation model to control a single-arm mobile manipulator, a tabletop dual-arm rig, and a full humanoid. How do you design the observation/action interface and control stack?",
      rubric: [
        {
          step: "1. Unified Observation Space",
          points: [
            "Multi-view RGB (+ optional depth/point-cloud tokens) tagged with camera extrinsics/intrinsics embeddings (head, left wrist, right wrist).",
            "Embodiment-normalized proprioception: canonical EEF poses (SE(3) in base frame), gripper width, base velocity, plus embodiment token."
          ]
        },
        {
          step: "2. Unified Action Space & Decoupled Whole-Body Control",
          points: [
            "Foundation model outputs task-space relative EEF deltas (6-DoF + gripper) + base velocity / torso height targets.",
            "Embodiment-specific whole-body IK / QP / MPC controller maps task-space targets to joint torques while enforcing balance, joint limits, and self-collision avoidance."
          ]
        },
        {
          step: "3. Normalization & Action Chunking",
          points: [
            "Per-embodiment quantile/std action normalization so different arm scales and speeds don't dominate loss gradients.",
            "Consistent control frequency (e.g., 20–50 Hz chunk targets) with time-indexed interpolation."
          ]
        }
      ]
    },
    {
      id: "sd6",
      title: "Debugging a Sudden Real-World Regression After a Model Upgrade",
      tag: "Practical Engineering / Production",
      prompt: "A new manipulation checkpoint improves offline validation loss by 18% and sim success by 6%, but on the real dual-arm robot its insertion success drops from 96% to 74%. Walk through your exact investigation.",
      rubric: [
        {
          step: "1. Freeze & Reproduce (Rule Out Hardware/Infra First)",
          points: [
            "Verify zero changes in camera exposure/intrinsics, hand-eye calibration, gripper pressure, PLC timing, or inference latency (50 Hz jitter).",
            "A/B roll back to the 96% checkpoint on the exact same physical rig to confirm it's a model/software regression."
          ]
        },
        {
          step: "2. Replay & Compare on Logged Failure Episodes",
          points: [
            "Overlay new vs. old predicted action chunks on the failing real trajectories: is the error in approach, grasp alignment, contact insertion, or release?",
            "Check normalization stats, RGB/BGR channel order, image crop/resize, and eval-mode flags."
          ]
        },
        {
          step: "3. Isolate Data / Distribution Shift",
          points: [
            "Did the new training mix dilute high-precision insertion demos with noisier data? Did action-chunk horizon or flow/diffusion sampling steps change?",
            "Add targeted failure-mode replay tests to the sim/shadow suite so this regression can never ship again."
          ]
        }
      ]
    },
    {
      id: "sd7",
      title: "0→1 Hardware Bring-Up & Teleoperation Stack for a New Dual-Arm / Dexterous-Hand Platform",
      tag: "Core JD Mandate · Robotics Breadth",
      prompt: "A brand-new dual-arm platform with dexterous hands just arrived in the Sunnyvale lab. Design the 0→1 bring-up, calibration, teleoperation, and safety/validation pipeline to go from crates to clean ML training episodes.",
      rubric: [
        {
          step: "1. Mechanical, Electrical & Low-Level Bring-Up",
          points: [
            "Power/E-stop chain verification, bus bring-up (CAN-FD / EtherCAT), real-time Linux kernel tuning (PREEMPT_RT), firmware & zero-offset homing.",
            "Validate URDF/kinematics against physical tape-measure & FK/IK sanity checks; verify joint torque/velocity limits and self-collision spheres."
          ]
        },
        {
          step: "2. Sensing, Time-Sync & Calibration",
          points: [
            "Mount head + dual wrist RGB-D cameras; enforce hardware trigger or PTP clock sync so image-to-proprio skew is <5 ms.",
            "Automated hand-eye calibration (eye-in-hand & eye-to-hand) with reprojection-error acceptance threshold (<1–2 mm) run as a pre-shift health check."
          ]
        },
        {
          step: "3. Low-Latency Teleoperation & Retargeting",
          points: [
            "VR (Meta Quest/WebXR) / leader-follower / glove retargeting for dexterous hands: solve IK with singularity damping, workspace clamping, and smooth velocity filters over CAN-FD at 50–100 Hz.",
            "Operator ergonomics & live HUD (camera feed, joint-limit warnings, episode start/stop/discard pedal) to maximize demo throughput and cleanliness."
          ]
        },
        {
          step: "4. Hardware-in-the-Loop Validation & Regression Tests",
          points: [
            "Before collecting 1,000 demos, run automated bring-up acceptance tests: sine-wave tracking error RMS, dropped-frame rate, timestamp monotonicity, and 10-episode replay verification."
          ]
        }
      ]
    },
    {
      id: "sd8",
      title: "Real-World Evaluation & Regression Testing Protocol for Robot Foundation Models",
      tag: "Core JD Mandate · Experiment Design",
      prompt: "Researchers on MEGA ship 5 new VLA/RL checkpoints a week. Design the real-world lab evaluation and regression testing system that reliably separates real progress from noise without burning all lab time.",
      rubric: [
        {
          step: "1. Standardized Physical Benchmark & Reset Protocol",
          points: [
            "Define a small set of canonical tasks spanning manipulation primitives (pick-place, insertion, cluttered shelf/tote, bimanual handover) with laser-etched/fiducial initial-pose templates or randomized pose distributions.",
            "Blind/interleaved A/B rollouts (alternate Checkpoint A and B on paired initial states) to cancel lighting, wear, and operator-reset drift."
          ]
        },
        {
          step: "2. Statistical Power & Stopping Rules",
          points: [
            "Compute minimum trial count (e.g., 20–30 paired trials per task) + McNemar/binomial significance so researchers don't overfit to 3-trial luck.",
            "Report rich metrics: partial-stage completion, cycle time, irreversible side effects (topples/drops), and intervention counts—not just binary pass/fail."
          ]
        },
        {
          step: "3. Pre-Deployment Automated Gates (CI for Robots)",
          points: [
            "Gate every checkpoint before touching hardware: (a) ONNX/TensorRT 50 Hz latency & memory check on target GPU, (b) open-loop replay sanity on held-out real episodes, (c) MuJoCo/Isaac Sim safety/regression suite."
          ]
        },
        {
          step: "4. Failure Autopsy & Data Flywheel Close-Loop",
          points: [
            "Auto-upload synchronized episode videos + proprio/action logs with one-click failure tagging (perception, grasp slip, contact jam, OOD layout) straight back to researchers and teleop queues."
          ]
        }
      ]
    }
  ],

  researchQA: [
    {
      cat: "Stage 1 · Core Method",
      q: "Why do you need BOTH a play-trained critic AND imagination? Couldn't you just use the critic alone or imagine every step?",
      a: "We tested both in H2 (Fig. compute): editing directly from critic flags without imagination gives 267 failures/1k—literally identical to the unfiltered policy (265)—because the critic conservatively flags lowering motions near neighbors, and blindly editing causes new topples. Conversely, imagining every step drops failures only modestly further (47 vs 61) at 3.4× the rollout cost. The critic decides WHEN to think (metacontrol); imagination decides WHETHER it's safe."
    },
    {
      cat: "Stage 1 · Core Method",
      q: "How does your Bellman equation handle irreversible failures without human labels or task rewards?",
      a: "We use a discounted reachability safety Bellman target: Q(s,a) = (1-γ)ℓ(s) + γ min{ℓ(s), V(s')}, where ℓ(s) is -1 if any of K noisy copies introduces a newly failed object (neighbor topple or object off support surface) and +1 otherwise. Crucially, it's trained purely on task-free play (random pushes/hovers across 10 procedural layouts)—zero task rewards, zero demonstrations, zero human annotations."
    },
    {
      cat: "Stage 1 · Core Method",
      q: "Why does your trust-region edit avoid switching to a fallback/backup controller like Sim2CBF?",
      a: "Hand-crafted backup controllers (like 'retract straight up') often fail or cause collisions inside shelves/totes, and they interrupt task progress. Instead, we perturb the task policy's own command within a trust-region radius r using critic gradients ∇_a Q + a short Adam step, accepting edits only when the failing-copy count n(a) strictly drops. That's why our filter reduces failures by 72–82% while actually INCREASING task success in every single benchmark."
    },
    {
      cat: "Stage 1 · Robustness",
      q: "Why is imagination sensitivity asymmetric for object height errors (−20% vs +20%)?",
      a: "Overestimating object height by 20% is conservative (retains 58% failure reduction). Underestimating height by 20% is 'optimistic'—it creates phantom clearance in imagination, so imagined copies pass cleanly right where the real robot collides and topples the neighbor (dropping reduction to 28%). Similarly, 1 cm neighbor position noise drops reduction to 42%, proving sub-cm geometric fidelity is critical."
    },
    {
      cat: "Stage 2 · Flow World Model",
      q: "Why did deterministic MSE world models fail on toppling, and why did naive per-step stochastic flow also fail?",
      a: "Toppling is a knife-edge bifurcation. In KC3, 69% of missed scanned-mesh failures already tilted >10°, but MSE regression averages the 'falls' and 'recovers' modes down to ~15° (below the 45° topple threshold). When we first added per-step stochastic flow (KC7, temp=1.0), 10 independent N(0,I) noise draws compounded into 50–70% false alarms. The breakthrough (KC7b) was trajectory-coherent residual flow: sampling ONE latent noise vector z_k shared across all 10 steps per copy, because physical contact uncertainty is coherent across a 2 s event—jumping AUROC to 0.864 on 200 scenes and 0.9015 at 400k H100 steps."
    },
    {
      cat: "Stage 2 · Flow World Model",
      q: "What were the biggest architectural bugs you caught in your killing checks (KC1–KC4)?",
      a: "Three huge ones: (1) Collision-mesh sampling put 48.4% of points (>2 mm) inside hidden internal cut planes between convex pieces → switched to 24 exterior FPS keypoints + 3-pose swept gripper + pairwise contact bias; (2) 6-step Newton-Schulz Procrustes choked rotation gradients (median predicted tilt 7.8° vs 21.3°) → switched to direct aa_to_quat; (3) Failure-enriched batches + W_MOVE=5 double-weighted failures and exploded FA → kinematic regime balancing (KC4) replaced failure targeting completely with zero failure labels."
    },
    {
      cat: "Stage 2 · WM Critic",
      q: "How did wm_critic_80k achieve your all-time 900-episode record (218/900 fails, R=0.730) with zero MuJoCo calls?",
      a: "Previously, our 400k-step ExtKptFlowWM still used the Stage-1 box critic, which was blind to scanned-mesh shapes and had negative R (−0.522) on k05. We trained a 156k-param twin-Q + actor critic 100% inside frozen ExtKptFlowWM imagination (80k steps on H100, zero simulator calls). It eliminated false-lost flags on safe states (0.0%), cut k05 failures from 51 to 35 (p=0.0069), halved edits/ep on hard sites, boosted task success to 87.2% (785/900), and became our first filter with positive R > 0 on all 9/9 held-out sites."
    },
    {
      cat: "Stage 2 · WM Critic",
      q: "You also tried replacing critic-gradient editing with CEM inside the learned world model—why did CEM fail?",
      a: "In our paired 20-ep probe (WM_CEM=1), unguided 6D Gaussian CEM was strictly worse on both k05 (16/20 vs 10/20 fails) and h35 (7/20 vs 12/20 success). Under a coarse binary 0..8 failing-copy count, unguided 6D sampling lacks directional signal, whereas the critic's gradient ∇_a Q provides smooth long-horizon directional guidance inside the trust region."
    },
    {
      cat: "Stage 2 · In-Context Physics",
      q: "How do you prove your in-context world model (icl_extkpt) is truly inferring hidden physics rather than memorizing the layout?",
      a: "We designed a strict 'wrong_draw' control on 60 completely unseen test layouts (leave-one-episode-out): same exact unseen scene geometry, different hidden draw of per-object COM (±35% Z, 0–25% XY), mass (0.6–1.8×), and friction (0.6–1.6×). Matched contact clips beat wrong_draw on 42/60 unseen instances (p=0.0027), recovered 95% win / 85% obj recall of the hidden-to-oracle gap with zero physics supervision, and unified with coherent flow (KC8) jumped +5.62 pts AUROC."
    },
    {
      cat: "Stage 2 · In-Context Physics",
      q: "Why did static per-rollout cross-attention (KC5) beat step-level re-querying (KC6)?",
      a: "Hidden object COM, mass, and friction are time-invariant over a 2 s rollout. Re-querying contact clips at every rollout step using predicted states introduced rollout drift and slowed training by 23%, dropping recall below KC5. Computing a single steady per-object physics code once per rollout only adds 2.5% compute and matches the true physics structure."
    },
    {
      cat: "Stage 2 · 1-Cam Point Clouds",
      q: "How does PurePointCloudFlowWM work without object poses, velocities, or full meshes—and how did it get a 0.0008 viewpoint gap?",
      a: "It takes only 1-camera noisy depth (NK=24 visible points/object in robot frame via segmentation mask) + robot proprioception/commands—zero object poses, velocities, meshes, mass/friction/COM, or failure labels. Training on randomized horizontal front-facing depth views gave 0.8376 AUROC on cam_fr and 0.8368 on the opposite unseen camera cam_fl (0.0008 gap), beating the 600k-step full-state ctx0 baseline on every recall metric at 25% lower FA. Crucially, we caught two geometry bugs: 3D dot-product visibility clipped bottom rims (fixed with horizontal XY visibility to <0.8 mm) and MuJoCo's 34 mm stereo eye offset."
    },
    {
      cat: "Limitations & Next",
      q: "What are the biggest remaining gaps to running this on a real robot or integrating it with a MEGA generalist policy?",
      a: "Four honest gaps: (1) Closing the loop with PurePointCloudFlowWM + a point-cloud WM critic (so far 1-cam PC WM is validated offline on real MuJoCo depth); (2) Robustness to noisy real-world segmentation masks (SAM2) and heavy wrist occlusions; (3) Extending edits from 3D Cartesian + gripper hold to full 6-DoF / dual-arm action chunks within a 50 Hz async latency budget; (4) Paired real-robot trials on a physical Franka / dual-arm rig."
    }
  ],

  roadmap: [
    {
      week: "Week 1 (Dec 8–14)",
      focus: "Alex Toshev Intro Call + Narrative Polish",
      tasks: [
        "Practice 60-sec pitch out loud (record yourself once; tighten to <75s)",
        "Review Alex Toshev's background (SayCan, MM1, MEGA Sunnyvale) & pick 3 questions to ask him",
        "Write 3 bullet war stories from Autonomique (90%→96% gap, 50 Hz Orin latency, teleop quality)",
        "Do 3 Core PyTorch drills (PT1–PT3) to warm up"
      ]
    },
    {
      week: "Week 2 (Dec 15–21)",
      focus: "PyTorch Debugging Gym (Daily 30–45 min)",
      tasks: [
        "Complete PyTorch drills PT4–PT8 under a 15-min timer each (no peeking at hints first!)",
        "Complete PyTorch drills PT9–PT12 (RL critic, quaternion NaN, AMP, episode leakage)",
        "Take one of your own scripts (e.g. wm_pc_pt.py), break 3 lines, and practice narrating your debugging ritual out loud",
        "Memorize the 4-step debugging ritual: Shapes → Overfit 1 batch → Grad norms → Train/Eval"
      ]
    },
    {
      week: "Week 3 (Dec 22–28)",
      focus: "Robotics / System Design Whiteboard Drills",
      tasks: [
        "Whiteboard Prompt SD1 (50 Hz Dual-Arm VLA+Flow Runtime) on paper in 40 mins",
        "Whiteboard Prompt SD2 (100-Robot Teleop Data Flywheel) & SD3 (Real-Time 1-Cam WM Safety Filter)",
        "Whiteboard Prompt SD4 (Sim-to-Real Eval Harness) & SD5 (Cross-Embodiment Interface)",
        "Practice Prompt SD6 (Debugging a 96%→74% Real-Robot Regression) out loud"
      ]
    },
    {
      week: "Week 4 (Dec 29–Jan Interview)",
      focus: "Research Deep Dive Rehearsal & Full Mock",
      tasks: [
        "Run through slides.html end-to-end with a 15-min timer using Speaker Notes (N)",
        "Export slides.html to PDF and check every figure & number",
        "Drill all 12 Research Deep Dive Q&A flashcards until every answer is crisp & <90s",
        "Do 1 final timed PyTorch drill + 1 System Design recap the day before (then rest!)"
      ]
    }
  ]
};
