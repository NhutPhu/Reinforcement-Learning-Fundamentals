# DESIGN.md
# Reinforcement Learning Fundamentals

## 1. System Architecture

### 1.1. Tổng quan kiến trúc

Project được tổ chức theo các giai đoạn xử lý dùng chung cho CartPole và MountainCar.

Kiến trúc gồm 5 tầng:

1. Environment: khởi tạo và quản lý môi trường Gymnasium.
2. Agent: xây dựng Random Agent và tương tác với môi trường.
3. MDP Modeling: rời rạc hóa State, thu thập Samples và ước lượng Environment Model.
4. Dynamic Programming: triển khai Value Iteration và Policy Iteration.
5. Evaluation: đánh giá, so sánh và trực quan hóa kết quả.

### 1.2. Architecture Diagram

```text
                 ENVIRONMENT
             CartPole / MountainCar
                       |
                       v
                    AGENT
                  Random Agent
                       |
                       v
                 MDP MODELING
          State Discretization
             Sample Collection
              Model Estimation
                       |
                       v
            DYNAMIC PROGRAMMING
               Value Iteration
               Policy Iteration
                       |
                       v
                 EVALUATION
             Performance Comparison
                 Visualization
```

### 1.3. Nguyên tắc tổ chức

- Python Modules (`.py`) chứa logic và thuật toán tái sử dụng được.
- Jupyter Notebooks (`.ipynb`) dùng để chạy thí nghiệm, phân tích và trình bày kết quả.
- Các module trong cùng chương trình trao đổi dữ liệu qua Python objects.
- File được dùng để lưu dữ liệu, kết quả thực nghiệm và chia sẻ giữa các Notebook.

---

## 2. Modules

Project được chia thành 6 modules độc lập.

### M01: Environment

Nhiệm vụ:
- Khởi tạo CartPole và MountainCar bằng Gymnasium.
- Phân tích Observation Space.
- Phân tích Action Space.
- Phân tích Reward.
- Xác định điều kiện kết thúc Episode.

Đầu ra:
- Environment instance.
- Environment information.
- Thông tin Observation Space và Action Space.
- Thông tin Reward và Termination.

### M02: Agent

Nhiệm vụ:
- Xây dựng Random Agent.
- Thực hiện hành động ngẫu nhiên trong môi trường.
- Chạy ít nhất 100 Episodes cho mỗi môi trường.
- Thu thập kết quả tương tác và Transitions.

Đầu ra:
- Episode Rewards.
- Average Rewards.
- Continuous Transitions.
- Interaction Results.

### M03: State Discretization

Nhiệm vụ:
- Xác định phạm vi State.
- Chia State thành các bins.
- Chuyển Continuous State thành Discrete State.
- Chuyển Continuous Transitions thành Discrete Transitions.

Đầu ra:
- Discrete State Representation.
- State Mapping.
- Discrete Transitions.

### M04: MDP Modeling

Nhiệm vụ:
- Xây dựng MDP từ Discrete Transitions.
- Đếm số lần xuất hiện của Transitions.
- Ước lượng Transition Probability.
- Ước lượng Reward Function.
- Xây dựng Estimated MDP.

Đầu ra:
- State Space.
- Action Space.
- Transition Probability.
- Reward Function.
- Terminal State Information.
- Estimated MDP.

### M05: Dynamic Programming

Nhiệm vụ:
- Tự triển khai Value Iteration.
- Tự triển khai Policy Iteration.
- Thực hiện Policy Evaluation và Policy Improvement.
- Áp dụng hai thuật toán trên Estimated MDP của CartPole và MountainCar.

Đầu ra:
- Value Functions.
- Policies.
- Number of Iterations.
- Convergence Information.

### M06: Evaluation & Visualization

Nhiệm vụ:
- Đánh giá Value Iteration và Policy Iteration.
- So sánh DP Policies với Random Agent.
- Đánh giá kết quả trên môi trường Gymnasium thực tế.
- Phân tích hiệu suất và chi phí tính toán.
- Trực quan hóa kết quả.

Đầu ra:
- Average Episode Reward.
- Episode Length.
- Success Rate khi phù hợp.
- Convergence Information.
- Execution Time.
- Comparison Tables và Charts.

### 2.1. Quan hệ phụ thuộc giữa các Modules

```text
M01 → M02
M01 → M03
M02 → M04
M03 → M04
M04 → M05
M02 → M06
M05 → M06
```

Trong đó:
- M02 cung cấp dữ liệu tương tác cho M04 và kết quả Random Agent cho M06.
- M03 cung cấp Discrete States và Discrete Transitions cho M04.
- M04 cung cấp Estimated MDP cho M05.
- M05 cung cấp Value Functions và Policies cho M06.
- M01 cung cấp môi trường để M06 đánh giá Policies.

---

## 3. Folder Structure

### 3.1. Cấu trúc thư mục

```text
Reinforcement-Learning-Fundamentals/
│
├── DEFINE.md
├── DESIGN.md
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── environment/
│   │   └── environment.py
│   │
│   ├── agent/
│   │   └── random_agent.py
│   │
│   ├── discretization/
│   │   └── state_discretizer.py
│   │
│   ├── mdp/
│   │   └── mdp_model.py
│   │
│   ├── dynamic_programming/
│   │   ├── value_iteration.py
│   │   └── policy_iteration.py
│   │
│   └── evaluation/
│       ├── metrics.py
│       └── visualization.py
│
├── notebooks/
│   ├── 01_environment_exploration.ipynb
│   ├── 02_random_agent.ipynb
│   ├── 03_state_discretization.ipynb
│   ├── 04_mdp_modeling.ipynb
│   ├── 05_dynamic_programming.ipynb
│   └── 06_evaluation.ipynb
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── experiment_logs/
│
└── tests/
    └── test_modules.ipynb
```

### 3.2. Vai trò các thư mục

| Thư mục | Mục đích |
|---|---|
| `data/raw/` | Lưu dữ liệu tương tác ban đầu nếu cần. |
| `data/processed/` | Lưu dữ liệu đã xử lý, Discrete Transitions hoặc Estimated MDP khi cần chia sẻ giữa các Notebook. |
| `src/` | Chứa mã nguồn Python của 6 modules. |
| `notebooks/` | Chứa 6 Notebook để thí nghiệm, phân tích và trình bày. |
| `results/figures/` | Lưu biểu đồ. |
| `results/tables/` | Lưu bảng kết quả. |
| `results/experiment_logs/` | Lưu thông tin và kết quả thực nghiệm. |
| `tests/` | Kiểm tra hoạt động của các modules. |

### 3.3. Quy ước tổ chức

- Đặt logic và thuật toán chính trong `src/`, không viết lại toàn bộ trong Notebook.
- Notebook gọi các modules để chạy thí nghiệm và phân tích.
- Không bắt buộc lưu mọi dữ liệu trung gian thành file.
- Chỉ lưu dữ liệu khi cần tái sử dụng hoặc chia sẻ giữa các Notebook.
- Tên file và thư mục dùng `snake_case`.
- Mỗi module có phạm vi file riêng để hạn chế xung đột khi làm việc nhóm.
- Mỗi Notebook xử lý cả CartPole và MountainCar trong cùng một giai đoạn.

---

## 4. Data Flow

### 4.1. Luồng dữ liệu tổng quát

```text
                 M01 – Environment
                         |
                         v
                    M02 – Agent
                         |
                         v
              Continuous Transitions
                  (s, a, r, s')
                         |
                         v
             M03 – State Discretization
                         |
                         v
               Discrete Transitions
             (s_discrete, a, r, s'_discrete)
                         |
                         v
                 M04 – MDP Modeling
                         |
                         v
                   Estimated MDP
                         |
                         v
             M05 – Dynamic Programming
                         |
                         v
                Value Functions
                     Policies
                         |
                         v
                 M06 – Evaluation
```

M02 cũng chuyển kết quả Random Agent thẳng đến M06 làm baseline so sánh.

### 4.2. Input và Output giữa các Modules

| Module | Input | Output |
|---|---|---|
| M01: Environment | Environment ID, Configuration | Environment Instance, Environment Information |
| M02: Agent | Environment Instance, Episode Configuration | Episode Rewards, Continuous Transitions |
| M03: State Discretization | Continuous States, Bin Configuration | Discrete States, Discrete Transitions |
| M04: MDP Modeling | Discrete Transitions, State Space, Action Space | Estimated MDP |
| M05: Dynamic Programming | Estimated MDP, Discount Factor, Convergence Threshold | Value Functions, Policies |
| M06: Evaluation | Random Agent Results, DP Policies, Environments | Evaluation Metrics, Comparison Tables, Charts |

### 4.3. Các luồng dữ liệu chính

Luồng 1: Random Agent

1. M01 khởi tạo môi trường.
2. M02 tương tác với môi trường bằng hành động ngẫu nhiên.
3. Kết quả Episodes được chuyển đến M06 để đánh giá baseline.

Luồng 2: Xây dựng MDP

1. M02 thu thập Continuous Transitions `(s, a, r, s')`.
2. M03 chuyển Continuous States thành Discrete States.
3. M04 ước lượng Transition Probability và Reward Function từ Discrete Transitions.
4. M04 tạo Estimated MDP cho M05.

Luồng 3: Dynamic Programming

1. M05 nhận Estimated MDP.
2. Chạy Value Iteration và Policy Iteration.
3. Tạo Value Functions và Policies.
4. Chuyển kết quả đến M06.

Luồng 4: Evaluation

M06 đánh giá và so sánh hiệu suất từ các dữ liệu sau:
- Kết quả Random Agent từ M02.
- Policies từ M05.
- CartPole và MountainCar từ M01.

### 4.4. Quy ước truyền và lưu dữ liệu

- Dữ liệu giữa các modules trong cùng chương trình: dùng Python objects.
- Dữ liệu cần chia sẻ giữa các Notebook: lưu thành file trong `data/`.
- Kết quả thực nghiệm: lưu trong `results/`.
- M02 thu thập Continuous Transitions trước khi M03 rời rạc hóa.
- M02 không gọi trực tiếp M03 khi tương tác với môi trường.

---

## 5. Interfaces / APIs

### 5.1. Nguyên tắc thiết kế

- Mỗi module cung cấp các hàm đúng với nhiệm vụ của mình.
- Thống nhất tên hàm, tham số và kiểu dữ liệu đầu vào, đầu ra.
- Không để module phụ thuộc vào chi tiết triển khai nội bộ của module khác.
- Ưu tiên Python objects và cấu trúc dữ liệu đơn giản.
- Không xây dựng API framework hoặc kiến trúc phức tạp.

### 5.2. Giao diện của từng Module

#### M01: Environment

| Hàm | Chức năng |
|---|---|
| `create_env(env_name)` | Khởi tạo CartPole hoặc MountainCar. |
| `get_env_info(env)` | Lấy thông tin Observation Space, Action Space và Reward. |

#### M02: Agent

| Hàm | Chức năng |
|---|---|
| `run_random_agent(env, num_episodes)` | Chạy Random Agent qua nhiều Episodes. |
| `collect_transitions(env, num_steps)` | Thu thập dữ liệu tương tác `(s, a, r, s')`. |

Đầu ra:
- Episode Rewards.
- Average Reward.
- Continuous Transitions.

Mỗi Transition lưu thêm `terminated` và `truncated` để phân biệt các trường hợp kết thúc Episode.

#### M03: State Discretization

| Hàm | Chức năng |
|---|---|
| `create_discretizer(env, bins)` | Khởi tạo bộ Discretization. |
| `discretize_state(state)` | Chuyển Continuous State thành Discrete State. |
| `discretize_transitions(transitions)` | Chuyển States trong Transitions thành Discrete States. |

Đầu ra:
- Discrete States.
- State Mapping.
- Discrete Transitions.

#### M04: MDP Modeling

| Hàm | Chức năng |
|---|---|
| `build_mdp(transitions, n_states, n_actions)` | Xây dựng MDP từ dữ liệu Transitions. |
| `estimate_transition_probability(...)` | Ước lượng Transition Probability. |
| `estimate_reward_function(...)` | Ước lượng Reward Function. |

Đầu ra:
- Transition Probability.
- Reward Function.
- Terminal State Information.
- Estimated MDP.

#### M05: Dynamic Programming

| Hàm | Chức năng |
|---|---|
| `value_iteration(mdp, gamma, theta)` | Triển khai Value Iteration. |
| `policy_iteration(mdp, gamma, theta)` | Triển khai Policy Iteration. |

Đầu ra:
- Value Function.
- Policy.
- Number of Iterations.
- Convergence Information.

#### M06: Evaluation & Visualization

| Hàm | Chức năng |
|---|---|
| `evaluate_policy(env, policy, ...)` | Đánh giá Policy trên môi trường Gymnasium. |
| `compare_algorithms(...)` | So sánh Value Iteration và Policy Iteration. |
| `compare_agents(...)` | So sánh DP Policies với Random Agent. |
| `plot_results(...)` | Trực quan hóa kết quả. |

Đầu ra:
- Average Episode Reward.
- Episode Length.
- Success Rate khi phù hợp.
- Convergence và Execution Time.
- Comparison Charts.

### 5.3. Quy ước dữ liệu

| Dữ liệu | Định dạng |
|---|---|
| Environment Information | `dict` |
| Continuous State | `numpy.ndarray` |
| Continuous Transitions | `list` chứa Transition Records |
| Discrete State | `tuple` hoặc Integer State ID |
| Discrete Transitions | `list` chứa Transition Records |
| Sample Statistics | Python `dict` |
| Transition Probability | `numpy.ndarray` |
| Reward Function | `numpy.ndarray` |
| Terminal State Information | `numpy.ndarray` hoặc tập hợp State ID |
| Value Function | `numpy.ndarray` |
| Policy | `numpy.ndarray` |
| Evaluation Results | `dict` |

### 5.4. Quy ước biểu diễn và chuyển đổi Estimated MDP

Project dùng hai dạng dữ liệu theo từng giai đoạn.

Giai đoạn 1: thu thập và thống kê Samples

Dùng Python `dict` để lưu số lần xuất hiện của Transitions và tổng Reward.

Ví dụ:

```python
transition_counts = {
    (state, action, next_state): count
}

reward_sums = {
    (state, action): total_reward
}
```

Giai đoạn 2: xây dựng Estimated MDP

M04 ước lượng Transition Probability và Reward Function từ dữ liệu thống kê, sau đó chuyển sang NumPy arrays:

| Thành phần | Shape |
|---|---|
| Transition Probability `P` | `(n_states, n_actions, n_states)` |
| Reward Function `R` | `(n_states, n_actions)` |
| Terminal State Mask | `(n_states,)` |

Giai đoạn 3: Dynamic Programming

M05 nhận NumPy arrays từ M04 để chạy Value Iteration và Policy Iteration.

### 5.5. Sơ đồ giao tiếp

```text
M01 – Environment
    create_env()
    get_env_info()
          |
          v
M02 – Agent
    run_random_agent()
    collect_transitions()
          |
          v
M03 – State Discretization
    create_discretizer()
    discretize_state()
    discretize_transitions()
          |
          v
M04 – MDP Modeling
    build_mdp()
    estimate_transition_probability()
    estimate_reward_function()
          |
          v
M05 – Dynamic Programming
    value_iteration()
    policy_iteration()
          |
          v
M06 – Evaluation
    evaluate_policy()
    compare_algorithms()
    compare_agents()
    plot_results()
```

Đây là giao diện dự kiến để thống nhất cách giao tiếp giữa các modules. Các thành viên có thể điều chỉnh chi tiết triển khai nhưng cần giữ tương thích với quy ước đầu vào và đầu ra đã thống nhất.
