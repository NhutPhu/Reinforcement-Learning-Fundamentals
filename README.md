# Reinforcement Learning Fundamentals

Dự án triển khai quy trình Model-based Reinforcement Learning (Dynamic Programming: Value Iteration và Policy Iteration) trên hai môi trường điều khiển liên tục của Gymnasium là `CartPole-v1` và `MountainCar-v0`, sử dụng cấu hình tối ưu đã chọn từ kết quả benchmark.

## Cấu trúc dự án

```text
Reinforcement-Learning-Fundamentals/
├── DEFINE.md                                # Định nghĩa bài toán và tiêu chí đánh giá
├── DESIGN.md                                # Kiến trúc hệ thống và thiết kế module
├── README.md                                # Hướng dẫn sử dụng
├── requirements.txt                         # Thư viện Python cần thiết
├── run_pipeline.py                          # Chạy toàn bộ luồng M01 -> M06 (cache .npz, xuất JSON/GIF)
├── data/
│   └── processed/                           # Cache EstimatedMDP (.npz) của M04
├── models/                                  # Model V* và policy* đã lưu (.npz) của M05 (VI/PI)
├── src/
│   ├── config.py                            # Cấu hình tối ưu đã chốt cho CartPole-v1 và MountainCar-v0
│   ├── environment/environment.py           # M01: Environment, EnvInfo
│   ├── agent/random_agent.py                # M02: RandomAgent, Transition, AgentStats
│   ├── discretization/state_discretizer.py  # M03: StateDiscretizer
│   ├── mdp/mdp_model.py                     # M04: MDPModel, EstimatedMDP (ma trận đặc)
│   ├── dynamic_programming/
│   │   ├── value_iteration.py               # M05.1: ValueIteration, DPResult
│   │   └── policy_iteration.py              # M05.2: PolicyIteration
│   └── evaluation/metrics.py                # M06: PolicyEvaluator, EvalResult, FailureStats
├── scripts/                                 # Bộ prompt code cho 6 module M01 -> M06
├── notebooks/
│   └── RL_Fundamentals_Report.ipynb         # Báo cáo chi tiết dạng notebook (benchmark và M01 -> M06)
├── images/                                  # Bộ ảnh minh họa cho báo cáo HTML
├── results/
│   ├── benchmark_runs.csv                   # Log benchmark chọn cấu hình bên ngoài (250 lần chạy)
│   ├── benchmark_summary.json               # Tổng hợp benchmark 5 seed
│   ├── final_eval.json                      # Kết quả đánh giá cuối (seed 42..141)
│   ├── report.html                          # Báo cáo tương tác dạng tab (mở trực tiếp bằng trình duyệt)
│   └── figures/                             # Hoạt ảnh chạy thực tế Gymnasium (.gif) và biểu đồ (.png)
└── tests/
    └── test_pipeline.py                     # Kiểm thử tự động luồng M01 -> M06 và cache .npz
```

## Cài đặt và chạy

```bash
pip install -r requirements.txt

# Chạy toàn bộ pipeline M01 -> M06 với cấu hình tối ưu đã chốt (tự dùng cache .npz nếu có)
python run_pipeline.py

# Chạy lại từ đầu (bỏ cache), lưu JSON tóm tắt và sinh lại GIF
python run_pipeline.py --no-cache --save-json results/pipeline_summary.json --gif

# Chạy kiểm thử tự động
python -m pytest -v tests/test_pipeline.py
```

## Xem báo cáo

Mở trực tiếp file [results/report.html](results/report.html) bằng trình duyệt (giữ nguyên thư mục `images/` và `results/figures/` đi kèm).
