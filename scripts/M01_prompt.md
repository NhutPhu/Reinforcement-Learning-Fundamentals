# Prompt code M01: Khởi tạo và quản lý môi trường

Viết file `src/environment/environment.py` bằng Python (chỉ dùng `gymnasium`, `numpy` và `dataclasses`), thiết kế gọn theo hướng đối tượng, không viết mã kiểm tra kiểu dữ liệu dư thừa.

Yêu cầu đầu vào và đầu ra:
- Đầu vào: tên môi trường `env_name` (`"CartPole-v1"` hoặc `"MountainCar-v0"`) và `render_mode: str | None = None`.
- Đầu ra: class `Environment` cung cấp giao diện tương tác thống nhất và dataclass `EnvInfo` chứa thông tin chuẩn hóa của môi trường.

Yêu cầu cài đặt chi tiết:
1. Khai báo hằng số `ENV_METADATA` cho hai môi trường `CartPole-v1` và `MountainCar-v0`, mỗi môi trường gồm: `observation_names`, `action_meanings`, `reward`, `termination`.
2. Tạo dataclass `EnvInfo` với các trường: `env_id`, `observation_shape`, `observation_low`, `observation_high`, `observation_names`, `n_actions`, `action_meanings`, `reward`, `termination`, `max_steps`.
3. Tạo class `Environment`:
   - `__init__(self, env_name, render_mode=None)`: khởi tạo `gym.make(env_name, render_mode=render_mode)`, lưu `self.name`, `self.n_actions` và `self.max_steps`.
   - `seed(self, seed)`: gắn seed cho không gian hành động bằng `self.env.action_space.seed(seed)` (môi trường nhận seed khi gọi `reset(seed=...)`).
   - `reset(self, seed=None) -> np.ndarray`: trả về trạng thái ban đầu.
   - `step(self, action) -> tuple[np.ndarray, float, bool, bool]`: trả về `(next_state, reward, terminated, truncated)`.
   - `sample_action(self) -> int`: lấy mẫu hành động ngẫu nhiên từ `action_space`.
   - `is_success(self, terminated, steps) -> bool`: với `CartPole-v1` trả về `not terminated and steps >= self.max_steps`, với `MountainCar-v0` trả về `terminated`.
   - `info(self) -> EnvInfo`: trả về bản ghi `EnvInfo` đầy đủ (copy mảng `low`, `high`).
   - `close(self) -> None`: đóng môi trường Gymnasium.
