# 🥫HungerNet: Smart Food Redistribution Using AI

> *Two trucks. Five donors. Five shelters. 200 timesteps. Zero tolerance for wasted food.*

A **Reinforcement Learning system** that routes food rescue vehicles across a city grid — deciding in real time which donor to collect from, which shelter to deliver to, and how to stop food from becoming landfill. Built as part of a college MLOps course, aligned with **UN SDGs 2, 11, and 12**.

📖 **Read the story behind the project:** [I Built an AI to Fight Food Waste. A Simple Rule Beat It. Here's What Happened Next.](MEDIUM_LINK_HERE)

---

## The Problem (in one paragraph)

Every day, surplus food sits at restaurants, grocery stores, and farms while shelters run short. Human dispatchers can't optimize across multiple vehicles, changing food shelf lives, fluctuating shelter demand, and traffic — simultaneously, in real time. This project trains RL agents to tackle exactly that: minimize spoilage, maximize delivery, and keep shelters fed — and benchmarks them honestly against a hand-written heuristic.

---

## Agents Implemented

| Agent | Type | Best Scenario | Notes |
|---|---|---|---|
| `RandomPolicy` | Baseline | — | Uniform random actions. The floor. |
| `GreedyPolicy` | Baseline | weekday (+1337) | Urgency- and priority-weighted donor/shelter scoring with fleet deconfliction. **Current best.** |
| `QLearningAgent` | Tabular RL | weekday | Discretized obs, ε-greedy, 1500 episodes |
| `SARSAAgent` | Tabular RL | weekday | On-policy variant, same table structure |
| `DQNAgent` | Deep RL | weekday | MLP Q-network, replay buffer, target net, action masking (v5). **Best learned agent.** |

---

## Results

Weekday scenario, averaged over 5 held-out evaluation episodes. Units are food, so they're comparable across runs even when reward weights differ.

| Agent | Delivered ↑ | Spoiled ↓ |
|---|---:|---:|
| Random | 6 | 312 |
| SARSA (`sarsa_v1`) | 51 | 236 |
| DQN v1 | 67 | 239 |
| Q-Learning (`qlearning_v1`) | 72 | 244 |
| DQN v3 (normalized reward) | 79 | 217 |
| DQN v4 (dense pickup reward) | 75 | 197 |
| **DQN v5 (action masking)** | **116** | **137** |
| **Greedy heuristic** | **167** | **88** |

**The greedy heuristic still beats every learned agent.** The biggest single improvement came from action masking in DQN v5 (+49 units delivered over v4 with all other hyperparameters held constant). Multi-seed results (5 training seeds per agent) are in `experiments/multi_seed/` and `experiments/figures/sprint6_comparison.md`.

On `holiday_rush`, DQN (`dqn_v2_holiday`) delivered 119 units with ~1,167 spoiled. That scenario remains open.

> ⚠️ Don't compare raw `eval_mean_reward` across DQN versions: v3 onward use reward weights scaled down 10×, so their reward numbers are on a different scale from v1 and the baselines. Use delivered/spoiled units instead.

---

## Architecture at a Glance

```
┌──────────────────────────────────────────────────────┐
│                  FoodRescueEnv (Gym)                 │
│  10×10 grid · 5 donors · 5 shelters · 2 vehicles    │
│  Obs: 31 floats   Action: Discrete(11)               │
│  Episode: 200 timesteps · Round-robin vehicle control│
└───────────────────────────┬──────────────────────────┘
                            │
              ┌─────────────▼─────────────┐
              │         Agents            │
              │  Q-Learning / SARSA / DQN │
              └─────────────┬─────────────┘
                            │
        ┌───────────────────▼──────────────────┐
        │            MLflow Tracking            │
        │  Params · Metrics · Artifacts · Registry│
        └───────────────────┬──────────────────┘
                            │
              ┌─────────────▼─────────────┐
              │       FastAPI Server       │
              │  POST /predict · /health  │
              │  Drift monitoring · Logs  │
              └───────────────────────────┘
```

---

## Reward Function

Every timestep, each vehicle earns:

```
R = α · food_delivered
  + pickup · food_picked_up            (v4+)
  + priority_bonus · priority_deliveries
  − β · food_spoiled
  − γ · distance_traveled
  − δ · unmet_demand
  − oversupply_penalty · excess_delivered
```

| Weight | Symbol | Default (v1, baselines) | Scaled (DQN v3+) | What it controls |
|---|---|---|---|---|
| `delivery` | α | 10.0 | 1.0 | Primary incentive — get food to shelters |
| `pickup` | — | — | 0.2 (v4+) | Reward for collecting food, not just delivering it |
| `spoilage` | β | 5.0 | 0.5 | Penalise letting food rot |
| `distance` | γ | 0.1 | 0.01 | Gentle fuel/emissions cost |
| `unmet_demand` | δ | 1.0 | 0.1 | Equity — don't leave shelters empty |
| `priority_bonus` | — | 0.5 | 0.05 | Extra for high-priority shelter deliveries |
| `oversupply_penalty` | — | 0.3 | 0.03 | Don't dump excess on one shelter |

From DQN v3 onward, all weights are scaled down 10× so a delivery is worth +1 instead of +10, which keeps TD targets bounded. All weights are YAML-configurable and swept via Optuna.

---

## Scenarios

| Scenario | Supply/Episode | Difficulty |
|---|---|---|
| `weekday` | ~440 units | Easy — supply ≈ fleet capacity |
| `weekend` | ~620 units | Medium — slight oversupply |
| `holiday_rush` | ~920 units | Hard — supply saturates fleet; triage required |

`holiday_rush` was designed so that simple heuristics would struggle. So far, no agent (learned or hand-written) handles it well — it's the main open problem for future work.

---

## Observation Space (31 floats)

```
[ vehicle_x, vehicle_y, vehicle_load_pct, vehicle_idle_flag,   ← 4 per vehicle × 2
  donor_0_qty, donor_0_shelf_life, donor_0_dist,               ← 3 per donor × 5
  shelter_0_demand_pct, shelter_0_dist,                        ← 2 per shelter × 5
  normalized_time, current_vehicle_idx ]                       ← 2 global
```

All values normalized to [0, 1]. Tabular agents further discretize position, load, and demand into buckets.

---

## Action Masking

`FoodRescueEnv.action_mask()` returns the valid actions for the current vehicle: an empty truck can only head to donors with pending food, a loaded truck can only head to shelters with demand, and idle is always valid. DQN v5 uses the mask in three places:

- **Exploration:** ε-greedy samples only valid actions
- **Bellman target:** `max Q(s', a')` is taken only over actions valid in `s'`
- **Replay buffer:** each transition stores the next state's mask

This was the single most effective change in the project.

---

## Repo Structure

```
HungerNet-Smart-Food-Redistribution-Using-AI/
├── agents/
│   ├── baseline.py        # Policy ABC, RandomPolicy, GreedyPolicy
│   ├── q_learning.py      # QLearningAgent + state discretization
│   ├── sarsa.py           # On-policy SARSA (inherits Q-learning table)
│   └── dqn.py             # DQNAgent, QNetwork, ReplayBuffer (with action masks)
├── sim/
│   ├── entities.py        # FoodBatch, Donor, Shelter, Vehicle
│   ├── city.py            # City, Scenario, ScenarioLoader
│   ├── environment.py     # FoodRescueEnv (Gymnasium), EnvConfig, RewardWeights
│   └── render.py          # FrameRenderer, EpisodeAnimator (MP4 / GIF)
├── api/                   # FastAPI serving endpoint + prediction log
├── monitoring/            # Drift detector + dashboard
├── configs/               # 11 experiment YAMLs
├── data/
│   ├── raw/               # weekday / weekend / holiday_rush CSVs
│   ├── processed/         # outputs of data_prep.py
│   └── VERSIONS.md        # data changelog
├── scripts/
│   ├── compare_runs.py          # MLflow leaderboard printer
│   ├── compare_dqn_configs.py   # side-by-side DQN config comparison
│   ├── register_models.py       # MLflow Model Registry
│   ├── register_tuned_models.py # register Optuna-tuned models
│   └── sprint6_summary.py       # multi-seed comparison table + figure
├── k8s/                   # Kubernetes manifests (MLflow, API, training job)
├── tests/                 # 175+ tests
├── experiments/           # committed: trained policies, results, videos, figures
├── .github/workflows/     # CI (ci.yml) + CD (cd.yml)
├── train.py               # main entrypoint
├── tune.py                # Optuna hyperparameter sweeps
├── multi_seed_eval.py     # train + evaluate across several seeds
├── data_prep.py           # validation + feature engineering
├── configs_loader.py      # YAML → dataclasses
└── mlops_tracking.py      # MLflow helpers
```

---

## Quickstart

```bash
# 1. Clone and set up
git clone https://github.com/MrPhantom2325/HungerNet-Smart-Food-Redistribution-Using-AI.git
cd HungerNet-Smart-Food-Redistribution-Using-AI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Prepare data
python data_prep.py

# 3. Train an agent
python train.py --config configs/qlearning_v1.yaml    # tabular Q-learning
python train.py --config configs/dqn_v5_masked.yaml   # best DQN (action masking)

# 4. Compare runs
python scripts/compare_runs.py

# 5. Serve predictions (loads experiments/policies/dqn_v5_masked.pt by default)
uvicorn api.main:app --reload
# → POST http://localhost:8000/predict
```

---

## Experiment Configs

| Config file | Agent | Scenario | Episodes | What changed |
|---|---|---|---|---|
| `qlearning_v1.yaml` | Q-Learning | weekday | 1500 | Baseline tabular agent |
| `qlearning_v2_explored.yaml` | Q-Learning | weekday | 1500 | More exploration |
| `q_learning_tuned.yaml` | Q-Learning | weekday | 1500 | Optuna-tuned |
| `sarsa_v1.yaml` | SARSA | weekday | 1500 | On-policy baseline |
| `sarsa_tuned.yaml` | SARSA | weekday | 1500 | Optuna-tuned |
| `dqn_v1.yaml` | DQN | weekday | 800 | First DQN |
| `dqn_v2_holiday.yaml` | DQN | holiday_rush | 800 | DQN on the hard scenario |
| `dqn_tuned.yaml` | DQN | weekday | 800 | Optuna-tuned |
| `dqn_v3_normalized.yaml` | DQN | weekday | 1500 | Reward weights ÷10, γ = 0.99, slower ε decay |
| `dqn_v4_dense.yaml` | DQN | weekday | 1500 | Adds pickup reward |
| `dqn_v5_masked.yaml` | DQN | weekday | 1500 | Training-time action masking — **best DQN** |

---

## MLflow Tracking

Every run logs:
- **Params:** all agent hyperparameters + reward weights + scenario name
- **Metrics:** reward per episode, delivered units, spoilage rate, unmet demand
- **Artifacts:** trained policy file (`.pkl` or `.pt`) + eval summary JSON

```bash
mlflow ui          # → http://localhost:5000
python scripts/compare_runs.py   # terminal leaderboard
python scripts/register_models.py  # promote best run to Model Registry
```

---

## Docker

```bash
# Build both images
docker compose build

# Run MLflow UI only
docker compose up mlflow

# Train inside Docker (CPU mode, fully reproducible)
docker compose --profile train run -e CONFIG=configs/dqn_v5_masked.yaml train

# Serve the API
docker compose --profile serve up
# → http://localhost:8000/docs
```

Training inside Docker uses CPU (MPS unavailable in containers). Identical results, slower clock — use it for CI reproducibility, not iteration speed.

---

## API

```bash
POST /predict
Content-Type: application/json

{
  "observation": [0.5, 0.3, 0.8, 0.0, ...]   # 31 floats
}

→ {
    "action": 3,
    "action_kind": "donor",
    "action_target_index": 3,
    "q_values": [...],          # DQN only
    "model_name": "...",
    "model_version": "...",
    "request_id": "...",
    "timestamp_iso": "..."
  }
```

```bash
GET /health     # liveness probe
GET /info       # loaded model: agent kind, obs dim, action count, source
GET /metrics    # prediction count, drift alerts
```

---

## Tests

```bash
pytest                        # all 175+ tests
pytest tests/test_dqn.py -v  # specific module
pytest --cov=. --cov-report=term-missing  # with coverage
```

Tests cover entity logic, environment step semantics, reward computation, agent save/load, MLflow cast boundaries, API response schema, and animation rendering.

---

## What's Next

- **Imitation learning from greedy:** pretrain the DQN to copy the greedy policy, then fine-tune with RL
- **Residual RL:** let greedy make the default choice and train an agent to override it
- **Bigger cities:** more vehicles, donors, traffic and demand uncertainty — where hand-written rules should start to break down
- **PPO with action masking** for better multi-vehicle coordination
- **Crack `holiday_rush`**

---

## Tech Stack

| Layer | Library | Version |
|---|---|---|
| RL environment | Gymnasium | 0.29.1 |
| Deep learning | PyTorch | 2.2.0 |
| Experiment tracking | MLflow | 2.10.0 |
| Hyperparam sweep | Optuna | 3.5.0 |
| API serving | FastAPI + Uvicorn | 0.109 / 0.27 |
| Data | NumPy + Pandas | 1.26.4 / 2.2.0 |
| Visualization | Matplotlib + Seaborn | 3.8.2 / 0.13.2 |
| Testing | pytest | 8.0.0 |
| Linting | ruff | 0.2.0 |

---

## UN SDG Alignment

- **SDG 2 — Zero Hunger:** Routes food to shelters efficiently; prioritizes high-need sites
- **SDG 11 — Sustainable Cities:** Reduces unnecessary vehicle distance; models urban last-mile logistics
- **SDG 12 — Responsible Consumption:** Directly minimizes food spoilage in the reward signal

---

## Branch Strategy

```
main          ← stable, squash-merged sprints only
dev           ← integration branch, always green
feature/xyz   ← one branch per sprint, PR into dev
```

All merges go through PRs. No direct pushes to `main`. Sprint history in `CONTRIBUTING.md`.

---

## MLOps Course Rubric Coverage

| Requirement | Where |
|---|---|
| Multiple models | Q-Learning, SARSA, DQN + 2 baselines |
| Hyperparam tuning | Optuna sweeps via `tune.py` + `configs/` YAMLs |
| Multi-seed evaluation | `multi_seed_eval.py` → `experiments/multi_seed/` |
| MLflow tracking | `mlops_tracking.py` + `mlruns/` |
| Model Registry | `scripts/register_models.py` |
| Reproducible script | `train.py --config` |
| FastAPI endpoint | `api/` |
| Drift monitoring | `monitoring/drift_detector.py` + `/metrics` |
| Docker + compose | `Dockerfile.train`, `Dockerfile.serve`, `docker-compose.yml` |
| Kubernetes | `k8s/` manifests |
| CI/CD | `.github/workflows/ci.yml`, `cd.yml` (GitHub Actions) |
| Git branching | main / dev / feature/* |
| Config-as-code | all experiment params in YAML |
| Data versioning | `data/VERSIONS.md` changelog |

---

*Built with too much caffeine and genuine concern about food waste.*
