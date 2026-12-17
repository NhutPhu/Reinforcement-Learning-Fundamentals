# Reinforcement Learning Fundamentals

Dự án tìm hiểu và thực hành các kiến thức nền tảng của Reinforcement Learning trên hai môi trường điều khiển từ Gymnasium: **CartPole** và **MountainCar**.

## Mục tiêu

- Khám phá môi trường Gymnasium (`CartPole`, `MountainCar`).
- Xây dựng **Random Agent** làm baseline.
- Rời rạc hóa không gian trạng thái liên tục (State Discretization) và ước lượng **Markov Decision Process (MDP)** từ dữ liệu tương tác.
- Tự triển khai các thuật toán **Dynamic Programming**: Value Iteration và Policy Iteration.
- Đánh giá, so sánh hiệu suất và trực quan hóa kết quả thực nghiệm.

## Cấu trúc dự án

```text
Reinforcement-Learning-Fundamentals/
│
├── DEFINE.md               # Định nghĩa bài toán, tính năng và tiêu chí đánh giá
├── DESIGN.md               # Kiến trúc hệ thống, modules và giao diện
├── TASK_ASSIGNMENT.md      # Phân công công việc
├── README.md               # Hướng dẫn tổng quan dự án
├── requirements.txt        # Danh sách thư viện Python cần thiết
│
├── data/
│   ├── raw/                # Dữ liệu tương tác ban đầu
│   └── processed/          # Discrete Transitions và Estimated MDP
│
├── src/
│   ├── environment/        # M01: Khởi tạo và phân tích môi trường
│   ├── agent/              # M02: Random Agent và thu thập Transitions
│   ├── discretization/     # M03: Rời rạc hóa trạng thái
│   ├── mdp/                # M04: Ước lượng mô hình MDP
│   ├── dynamic_programming/# M05: Value Iteration và Policy Iteration
│   └── evaluation/         # M06: Đánh giá và trực quan hóa kết quả
│
├── notebooks/              # Jupyter Notebooks chạy thí nghiệm và phân tích
│
├── results/
│   ├── figures/            # Biểu đồ kết quả
│   ├── tables/             # Bảng so sánh
│   └── experiment_logs/    # Log thực nghiệm
│
└── tests/                  # Kiểm thử các modules
```

## Cài đặt

```bash
pip install -r requirements.txt
```

## Tài liệu tham khảo nội bộ

- [DEFINE.md](DEFINE.md)
- [DESIGN.md](DESIGN.md)
- [TASK_ASSIGNMENT.md](TASK_ASSIGNMENT.md)
