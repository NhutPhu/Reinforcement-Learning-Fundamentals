# Reinforcement Learning Fundamentals

Dự án triển khai quy trình Model-based Reinforcement Learning (Dynamic Programming: Value Iteration và Policy Iteration) trên hai môi trường điều khiển liên tục của Gymnasium là `CartPole-v1` và `MountainCar-v0`.

## Cấu trúc dự án

```text
Reinforcement-Learning-Fundamentals/
├── DEFINE.md                                # Định nghĩa bài toán và tiêu chí đánh giá
├── DESIGN.md                                # Kiến trúc hệ thống và thiết kế module
├── README.md                                # Hướng dẫn sử dụng
├── requirements.txt                         # Thư viện Python cần thiết
├── run_pipeline.py                          # Điều phối toàn bộ luồng M01 -> M06
├── src/
│   ├── environment/environment.py           # M01: Environment, EnvInfo
│   ├── agent/random_agent.py                # M02: RandomAgent, Transition, AgentStats
│   ├── discretization/state_discretizer.py  # M03: StateDiscretizer
│   ├── mdp/mdp_model.py                     # M04: MDPModel, EstimatedMDP
│   ├── dynamic_programming/
│   │   ├── value_iteration.py               # M05.1: ValueIteration, DPResult
│   │   └── policy_iteration.py              # M05.2: PolicyIteration
│   └── evaluation/metrics.py                # M06: PolicyEvaluator, EvalResult
├── images/                                  # 7 ảnh minh họa AI cho báo cáo HTML
├── results/
│   ├── report.html                          # Báo cáo tương tác dạng tab (mở trực tiếp bằng trình duyệt)
│   └── figures/                             # Hoạt ảnh chạy thực tế Gymnasium (.gif)
└── tests/
    └── test_pipeline.py                     # Kiểm thử tự động toàn bộ luồng M01 -> M06
```

## Cài đặt và chạy

```bash
pip install -r requirements.txt

# Chạy toàn bộ pipeline M01 -> M06
python run_pipeline.py

# Chạy kiểm thử tự động
python -m pytest -v tests/test_pipeline.py
```

## Xem báo cáo

Mở trực tiếp file [results/report.html](results/report.html) bằng trình duyệt (giữ nguyên thư mục `images/` và `results/figures/` đi kèm).

## Kết quả chính (100 episodes, `seed = 42`, `gamma = 0.99`, `theta = 1e-6`)

| Môi trường | Cấu hình `bins` (`\|S\|`) | Random Agent | Value Iteration | Policy Iteration | Khớp Policy VI vs PI |
| --- | --- | --- | --- | --- | --- |
| `CartPole-v1` | `(1, 4, 10, 10)` (`400`) | `25.22 ± 14.12` (`0%`) | `307.30 ± 77.87` (`10%`, `1,376` sweeps) | `307.30 ± 77.87` (`10%`, `8` vòng ngoài) | `100%` |
| `MountainCar-v0` | `(18, 14)` (`252`) | `-200.00 ± 0.00` (`0%`) | `-157.53 ± 35.38` (`76%`, `634` sweeps) | `-157.53 ± 35.38` (`76%`, `4` vòng ngoài) | `100%` |
