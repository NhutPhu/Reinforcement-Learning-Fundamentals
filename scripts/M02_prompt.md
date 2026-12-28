# Prompt code M02: Random Agent và thu thập dữ liệu tương tác

Viết file `src/agent/random_agent.py` bằng Python (dùng `numpy`, `dataclasses` và `Environment` từ `src.environment.environment`), thiết kế gọn bằng class, không viết mã kiểm tra kiểu dữ liệu dư thừa.

Yêu cầu đầu vào và đầu ra:
- Đầu vào: đối tượng `env: Environment` từ M01, số episode đánh giá `num_episodes` hoặc số bước thu mẫu `num_steps` kèm `action_repeat` và `seed`.
- Đầu ra: dataclass `AgentStats` (thống kê baseline) và `list[Transition]` (danh sách bước tương tác liên tục cho M03).

Yêu cầu cài đặt chi tiết:
1. Tạo dataclass `Transition` dùng `@dataclass(slots=True)` với 6 trường: `state`, `action`, `reward`, `next_state`, `terminated`, `truncated`.
2. Tạo dataclass `AgentStats` gồm: `episode_rewards`, `episode_lengths`, `mean_reward`, `std_reward`, `min_reward`, `max_reward`, `success_rate`.
3. Tạo class `RandomAgent`:
   - `__init__(self, env: Environment)`: lưu `self.env`.
   - `select_action(self) -> int`: gọi `self.env.sample_action()`.
   - `evaluate(self, num_episodes=100, seed=None) -> AgentStats`: nếu có `seed` thì gọi `self.env.seed(seed)`; chạy `num_episodes` episode với `reset(seed=None if seed is None else seed + ep)`, tính tổng phần thưởng, độ lệch chuẩn mẫu (`ddof=1` khi số episode > 1, ngược lại `0.0`), min/max, độ dài từng episode và tỷ lệ thành công qua `self.env.is_success(terminated, steps)`.
   - `collect_transitions(self, num_steps, action_repeat=1, seed=None) -> list[Transition]`: hỗ trợ giữ nguyên một hành động ngẫu nhiên tối đa `action_repeat` bước liên tiếp (đặt lại bộ đếm khi `terminated or truncated`), nhưng vẫn ghi nhận từng bước đơn vào `Transition` với `state.copy()` và `next_state.copy()` để giữ đúng động lực 1 bước cho M04.
