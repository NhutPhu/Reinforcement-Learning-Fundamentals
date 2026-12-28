# Prompt code M06: Đánh giá chính sách và điều phối pipeline

Viết hai file `src/evaluation/metrics.py` và `run_pipeline.py` bằng Python (dùng `numpy`, `dataclasses`, `argparse`, `hashlib`, `json`, `math`, `time`, `pathlib`, `Pillow` cho xuất GIF tùy chọn và các class từ M01 đến M05), thiết kế gọn bằng class, không viết mã kiểm tra kiểu dữ liệu dư thừa và không đưa code vẽ biểu đồ vào.

Yêu cầu đầu vào và đầu ra:
- Đầu vào của M06: `env: Environment` (M01), `discretizer: StateDiscretizer` (M03), `mdp: EstimatedMDP` (M04), `policy` / `DPResult` (M05), `num_episodes = 100`, `seed = 42`.
- Đầu ra của M06: `EvalResult` so sánh Random Agent, Value Iteration và Policy Iteration trên cùng 100 paired seeds (`42..141`), cùng `FailureStats` phân tích nguyên nhân kết thúc, tỷ lệ trạng thái chưa gặp và tỷ lệ bước đi qua cặp `(s, a)` có từ 30 mẫu trở lên.

Yêu cầu cài đặt chi tiết:
1. Trong `src/evaluation/metrics.py`:
   - Tạo dataclass `FailureStats` (`total_steps`, `unseen_steps`, `unseen_rate`, `ge30_steps`, `ge30_rate`, `reasons`) và `EvalResult` (`name`, `episode_rewards`, `episode_lengths`, `successes`, `mean_reward`, `std_reward`, `min_reward`, `max_reward`, `mean_length`, `std_length`, `success_rate`, `execution_time`), trong đó `std_reward` và `std_length` tính độ lệch chuẩn mẫu (`ddof=1`).
   - Tạo class `PolicyEvaluator`:
     - `_rollout(self, name, policy=None, mdp=None, min_visits=MIN_VISITS_RELIABLE) -> tuple[EvalResult, FailureStats | None]`: chạy `num_episodes` episode với `seed + ep`; khi truyền `policy` chỉ gọi `discretize(state)` đúng 1 lần mỗi bước; nếu có `mdp` thì đồng thời đếm `unseen_steps`, `ge30_steps` (`visits[sid, action] >= min_visits`) và phân loại nguyên nhân kết thúc (`success_500`, `cart_drift`, `pole_fall`, `both` cho `CartPole-v1`; `goal_reached`, `timeout_200` cho `MountainCar-v0`).
     - `evaluate_random()`, `evaluate_policy(policy, name)`, `compare(dp_results)`, `evaluate_policy_with_diagnostics(policy, mdp, name, min_visits)`, `analyze_failures(policy, mdp, min_visits)`.
2. Trong `run_pipeline.py`:
   - Tạo class `RLPipeline` đọc cấu hình tối ưu từ `OPTIMAL_CONFIGS` (200,000 bước thu mẫu cho cả `CartPole-v1` với `k=1` và `MountainCar-v0` với `k=20`), bọc `try/finally` đóng `env.close()`.
   - Hỗ trợ lưu và nạp cache MDP tại `data/processed/` và model DP (`V*`, `policy*`) tại `models/` với tên file gắn mã băm cấu hình (`low, high, bins, k, SAMPLE_STEPS, sample_seed`, thêm `gamma, theta` cho model DP) để không đọc nhầm cache cũ và không cần giải lại DP ở các lần chạy sau.
   - Hỗ trợ CLI với 3 cờ: `--no-cache` (thu mẫu, fit MDP và giải lại DP từ đầu), `--save-json <path>` (xuất file JSON tóm tắt) và `--gif` (xuất hoạt ảnh GIF so sánh 3 cột Random / VI / PI bằng Pillow tại `seed=45`).
   - In tóm tắt thông số M01, độ phủ và RAM của M04, hội tụ M05, điểm M06 và thống kê `FailureStats` ra terminal.
