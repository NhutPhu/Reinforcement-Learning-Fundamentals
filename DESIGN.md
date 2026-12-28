# DESIGN.md: Reinforcement Learning Fundamentals

## 1. Kiến trúc hệ thống

### 1.1. Tổng quan

Dự án giải hai bài toán điều khiển liên tục `CartPole-v1` và `MountainCar-v0` của Gymnasium theo quy trình học tăng cường dựa trên mô hình (Model-based RL). Hệ thống chia thành 6 module độc lập (M01 đến M06), dùng chung cấu hình tối ưu trong `src/config.py` và điều phối qua `run_pipeline.py`.

```text
M01: Environment (Gymnasium wrapper + EnvInfo)
        |
        v
M02: RandomAgent (Baseline 100 ep + 200,000 continuous transitions)
        |
        v
M03: StateDiscretizer (Cắt biên + chia lưới -> discrete transitions)
        |
        v
M04: MDPModel (Ước lượng MLE -> EstimatedMDP dạng đặc, cache .npz)
        |
        v
M05: ValueIteration & PolicyIteration (Bellman -> DPResult, lưu models/)
        |
        v
M06: PolicyEvaluator (Đánh giá 100 paired seeds trên M01 + FailureStats)
```

M01 và M03 được truyền thẳng sang M06 để đánh giá chính sách rời rạc trên môi trường liên tục thật. M04 cũng cung cấp `EstimatedMDP` cho M06 để thống kê tỷ lệ bước chưa gặp (`unseen`) và tỷ lệ bước rơi vào cặp `(s, a)` có từ 30 mẫu trở lên.

### 1.2. Nguyên tắc tổ chức

- Toàn bộ logic thuật toán nằm trong `src/`, tổ chức theo class với đầu vào và đầu ra rõ ràng.
- File `run_pipeline.py` điều phối luồng chạy chính, hỗ trợ nạp/lưu cache MDP ở `data/processed/`, lưu/nạp model DP ở `models/`, xuất JSON tóm tắt và xuất hoạt ảnh GIF.
- File `notebooks/RL_Fundamentals_Report.ipynb` là báo cáo chi tiết dạng notebook, gộp phần benchmark và chạy từng module M01 đến M06 kèm biểu đồ `matplotlib`.
- File `results/report.html` trình bày báo cáo tương tác dạng tab (mở trực tiếp bằng trình duyệt).

## 2. Cấu trúc thư mục

```text
Reinforcement-Learning-Fundamentals/
├── DEFINE.md                                # Định nghĩa bài toán và tiêu chí đánh giá
├── DESIGN.md                                # Kiến trúc hệ thống và giao diện module
├── README.md                                # Hướng dẫn cài đặt và chạy
├── requirements.txt                         # Thư viện Python cần thiết
├── run_pipeline.py                          # Điều phối luồng M01 -> M06 (cache, model, JSON, GIF)
├── data/
│   └── processed/                           # Cache EstimatedMDP (.npz) của M04
├── models/                                  # Model V* và policy* đã lưu (.npz) của M05
├── src/
│   ├── config.py                            # Cấu hình tối ưu đã chốt cho 2 môi trường
│   ├── environment/
│   │   └── environment.py                   # M01: Environment, EnvInfo
│   ├── agent/
│   │   └── random_agent.py                  # M02: RandomAgent, Transition, AgentStats
│   ├── discretization/
│   │   └── state_discretizer.py             # M03: StateDiscretizer
│   ├── mdp/
│   │   └── mdp_model.py                     # M04: MDPModel, EstimatedMDP
│   ├── dynamic_programming/
│   │   ├── value_iteration.py               # M05.1: ValueIteration, DPResult
│   │   └── policy_iteration.py              # M05.2: PolicyIteration
│   └── evaluation/
│       └── metrics.py                       # M06: PolicyEvaluator, EvalResult, FailureStats
├── scripts/                                 # Bộ prompt code M01 -> M06
├── notebooks/
│   └── RL_Fundamentals_Report.ipynb         # Báo cáo chi tiết dạng notebook (benchmark và M01 -> M06)
├── images/                                  # Bộ ảnh minh họa cho báo cáo HTML
├── results/
│   ├── benchmark_runs.csv                   # Log benchmark chọn cấu hình bên ngoài (250 lần chạy)
│   ├── benchmark_summary.json               # Tổng hợp benchmark 5 seed
│   ├── final_eval.json                      # Kết quả đánh giá cuối (seed 42..141)
│   ├── report.html                          # Báo cáo tương tác dạng tab
│   └── figures/                             # Hoạt ảnh GIF và biểu đồ phân phối vận tốc
└── tests/
    └── test_pipeline.py                     # Kiểm thử tự động toàn bộ luồng M01 -> M06
```

## 3. Cấu hình tối ưu đã chốt (`src/config.py`)

Hai cấu hình mặc định trong `OPTIMAL_CONFIGS`:

| Môi trường | Tên lưới | Khoảng cắt `[low, high]` | Số bin | `|S|` | `action_repeat (k)` | RAM mảng `P` |
|---|---|---|---|---:|---:|---:|
| `CartPole-v1` | `E` | `(-1.0, -2.0, -0.2095, -2.5)` đến `(1.0, 2.0, 0.2095, 2.5)` | `(1, 4, 10, 10)` | 400 | 1 | 2.56 MB |
| `MountainCar-v0` | `Mịn` | `(-1.2, -0.07)` đến `(0.6, 0.07)` | `(36, 28)` | 1,008 | 20 | 24.39 MB |

Các siêu tham số dùng chung: `SAMPLE_STEPS = 200_000`, `SAMPLE_SEED = 42`, `EVAL_EPISODES = 100`, `EVAL_SEED = 42`, `GIF_DEMO_SEED = 45`, `GAMMA = 0.99`, `THETA = 1e-6`, `MIN_VISITS_RELIABLE = 30`.

## 4. Chi tiết giao diện các module

### M01: `src/environment/environment.py`

- Dataclass `EnvInfo`: lưu chuẩn hóa `env_id`, `observation_shape`, `observation_low`, `observation_high`, `observation_names`, `n_actions`, `action_meanings`, `reward`, `termination`, `max_steps`.
- Class `Environment(env_name, render_mode=None)`: cung cấp `seed(seed)` (gắn seed cho `action_space`), `reset(seed=None)`, `step(action)`, `sample_action()`, `is_success(terminated, steps)`, `info()` và `close()`.

### M02: `src/agent/random_agent.py`

- Dataclass `Transition(state, action, reward, next_state, terminated, truncated)` dùng `slots=True`.
- Dataclass `AgentStats`: lưu `episode_rewards`, `episode_lengths`, `mean_reward`, `std_reward` (`ddof=1`), `min_reward`, `max_reward`, `success_rate`.
- Class `RandomAgent(env)`: cung cấp `select_action()`, `evaluate(num_episodes=100, seed=None)` đo baseline và `collect_transitions(num_steps, action_repeat=1, seed=None)` giữ hành động tối đa `k` bước liên tiếp nhưng ghi từng bước đơn cho M04.

### M03: `src/discretization/state_discretizer.py`

- Class `StateDiscretizer(low, high, bins)` cùng factory `from_config(grid)` và `from_env(env_name)`.
- Các phương thức chính: `bin_indices(state)`, `discretize(state) -> int`, `decode(index)`, `bin_center(index)`, `discretize_batch(states)`, `quantization_error_per_dim(states)` và `discretize_transitions(transitions)`.

### M04: `src/mdp/mdp_model.py`

- Dataclass `EstimatedMDP`: lưu 5 mảng NumPy đặc gồm `P` `(S, A, S)`, `R` `(S, A)`, `P_continue` `(S, A, S)`, `terminal_mask` `(S,)` và `visits` `(S, A)`. Cung cấp các thuộc tính `n_states`, `n_actions`, `valid_actions`, `active_states`, `p_mem_mb` cùng `save(path)` và `load(path)` nén `.npz`.
- Class `MDPModel(n_states, n_actions)`: phương thức `fit(transitions)` ước lượng `P`, `P_continue` và `R` bằng MLE (vector hóa qua `np.bincount` và `np.unique`), ngắt bootstrap tại bước `terminated=True` và giữ bootstrap tại bước `truncated=True`.

### M05: `src/dynamic_programming/`

- Dataclass `DPResult` (trong `value_iteration.py`): lưu `V`, `policy`, `num_iterations`, `converged`, `deltas`, `execution_time`, `total_eval_sweeps`, kèm `save(path)` và `load(path)` để nạp lại model từ `models/` mà không cần giải lại DP.
- Class `ValueIteration(mdp, gamma=0.99, theta=1e-6, max_iterations=10_000, default_action=0)`: cập nhật Bellman Optimality đồng bộ bằng `R + gamma * (P_continue @ V)`, gán `Q = -inf` cho cặp `(s, a)` chưa có mẫu.
- Class `PolicyIteration(mdp, gamma=0.99, theta=1e-6, max_iterations=1_000, max_eval_iterations=10_000, default_action=0)`: luân phiên `evaluate_policy(policy, V_init)` (warm start) và `improve_policy(V, policy)` (giữ nguyên hành động cũ khi hòa trong ngưỡng dung sai nhỏ).

### M06: `src/evaluation/metrics.py` và `run_pipeline.py`

- Dataclass `FailureStats`: lưu `total_steps`, `unseen_steps`, `unseen_rate`, `ge30_steps`, `ge30_rate` và `reasons`.
- Dataclass `EvalResult`: lưu `name`, `episode_rewards`, `episode_lengths`, `successes`, `mean_reward`, `std_reward`, `min_reward`, `max_reward`, `mean_length`, `std_length`, `success_rate`, `execution_time`.
- Class `PolicyEvaluator(env, discretizer, num_episodes=100, seed=42)`: dùng chung `_rollout()` (chỉ gọi `discretize()` một lần mỗi bước) cho `evaluate_random()`, `evaluate_policy()`, `compare()`, `evaluate_policy_with_diagnostics()` và `analyze_failures()`.
- Class `RLPipeline` (trong `run_pipeline.py`): nối M01 đến M06, gắn mã băm cấu hình vào tên file cache `.npz` ở `data/processed/` và model `.npz` ở `models/`, hỗ trợ các cờ CLI `--no-cache`, `--save-json <path>` và `--gif`.

## 5. Quy ước luồng dữ liệu và kiểm thử

- Dữ liệu giữa các module trong cùng tiến trình truyền trực tiếp qua dataclass (`EnvInfo`, `Transition`, `EstimatedMDP`, `DPResult`, `EvalResult`, `FailureStats`).
- Dữ liệu lưu trữ lâu dài dùng định dạng `.npz` nén (`data/processed/` cho MDP, `models/` cho `V*` và `policy*`).
- Bộ kiểm thử tự động [test_pipeline.py](tests/test_pipeline.py) xác minh luồng M01 đến M03, xử lý `P_continue` cho `terminated` so với `truncated`, hội tụ khớp giữa Value Iteration và Policy Iteration, lưu/nạp cache `.npz` và đánh giá M06.
