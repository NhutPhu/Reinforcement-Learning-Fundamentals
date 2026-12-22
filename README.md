# Reinforcement Learning Fundamentals

Dự án tìm hiểu và thực hành các kiến thức nền tảng của Reinforcement Learning trên hai môi trường điều khiển liên tục từ Gymnasium: **`CartPole-v1`** và **`MountainCar-v0`**.

## Mục tiêu

- Khám phá môi trường Gymnasium (`CartPole-v1`, `MountainCar-v0`).
- Xây dựng **Random Agent** làm baseline và thu thập dữ liệu tương tác.
- Rời rạc hóa không gian trạng thái liên tục (**State Discretization**) và ước lượng **Markov Decision Process (MDP)** từ dữ liệu mẫu.
- Tự triển khai hai thuật toán **Dynamic Programming**: **Value Iteration** và **Policy Iteration**.
- Đánh giá, so sánh hiệu suất trên môi trường Gymnasium thật và trực quan hóa kết quả thực nghiệm.

## Cấu trúc dự án

```text
Reinforcement-Learning-Fundamentals/
│
├── DEFINE.md                         # Định nghĩa bài toán, tính năng và tiêu chí đánh giá
├── DESIGN.md                         # Kiến trúc hệ thống, modules và giao diện
├── TASK_ASSIGNMENT.md                # Phân công công việc
├── README.md                         # Hướng dẫn tổng quan dự án
├── RL_Fundamentals_Report.ipynb      # Báo cáo tổng hợp cuối kỳ (toàn bộ M01 → M06)
├── requirements.txt                  # Danh sách thư viện Python cần thiết
│
├── data/
│   └── processed/                    # Estimated MDP (.npz) dùng chung giữa M04, M05, M06
│
├── src/
│   ├── environment/                  # M01: Khởi tạo và phân tích môi trường
│   ├── agent/                        # M02: Random Agent và thu thập Transitions
│   ├── discretization/               # M03: Rời rạc hóa trạng thái & benchmark bins
│   ├── mdp/                          # M04: Ước lượng mô hình MDP (P, R, P_continue, visits)
│   ├── dynamic_programming/          # M05: Value Iteration và Policy Iteration
│   └── evaluation/                   # M06: Đánh giá, trực quan hóa & report_utils
│
├── notebooks/                        # 6 Jupyter Notebooks thí nghiệm theo từng module (01 → 06)
│
├── results/
│   ├── figures/                      # Biểu đồ so sánh, hội tụ (.png) và minh họa policy (.gif)
│   ├── tables/                       # Bảng so sánh (.csv, .md)
│   └── experiment_logs/              # Log benchmark đa seed M03 (.json)
│
└── tests/                            # Kiểm thử tự động pytest cho toàn bộ M01 → M06
```

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy kiểm thử và thực nghiệm

1. **Chạy toàn bộ bộ kiểm thử tự động (M01 → M06):**
   ```bash
   python -m pytest -v tests/
   ```
2. **Xem báo cáo tổng hợp:** Mở và chạy [RL_Fundamentals_Report.ipynb](RL_Fundamentals_Report.ipynb).
3. **Chạy chi tiết từng module theo thứ tự:** `notebooks/01_environment_exploration.ipynb` → `02_random_agent.ipynb` → `03_state_discretization.ipynb` → `04_mdp_modeling.ipynb` → `05_dynamic_programming.ipynb` → `06_evaluation.ipynb`.

## Tóm tắt kết quả chính (100 episodes, `seed = 42`, $\gamma = 0.99$, $\theta = 10^{-6}$)

| Môi trường | Cấu hình `bins` (`n_states`) | Random Agent (Reward / Success) | Value Iteration (Reward / Success / Sweeps) | Policy Iteration (Reward / Success / Vòng ngoài) | Khớp Policy VI vs PI |
| --- | --- | --- | --- | --- | --- |
| `CartPole-v1` | `(1, 4, 10, 10)` (`400`) | `25.22 ± 14.12` / `0%` | `307.30 ± 77.87` / `10%` / `1,376` | `307.30 ± 77.87` / `10%` / `8` (`8,043` sweeps PE) | `100%` |
| `MountainCar-v0` | `(18, 14)` (`252`) | `-200.00 ± 0.00` / `0%` | `-157.53 ± 35.38` / `76%` / `634` | `-157.53 ± 35.38` / `76%` / `4` (`2,600` sweeps PE) | `100%` |

### Minh họa Policy chạy thực tế (`Random` vs `Value Iteration` vs `Policy Iteration`, `seed = 45`)

![CartPole-v1 Policy Comparison](results/figures/demo_cartpole_policy.gif)

![MountainCar-v0 Policy Comparison](results/figures/demo_mountaincar_policy.gif)

## Tài liệu tham khảo nội bộ

- [DEFINE.md](DEFINE.md)
- [DESIGN.md](DESIGN.md)
- [TASK_ASSIGNMENT.md](TASK_ASSIGNMENT.md)
- [RL_Fundamentals_Report.ipynb](RL_Fundamentals_Report.ipynb)
