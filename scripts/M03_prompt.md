# Prompt code M03: Cấu hình lưới tối ưu và rời rạc hóa trạng thái

Viết hai file `src/config.py` và `src/discretization/state_discretizer.py` bằng Python (chỉ dùng `numpy`, `dataclasses` và `Transition` từ `src.agent.random_agent`), thiết kế gọn bằng class, không viết mã kiểm tra kiểu dữ liệu dư thừa.

Yêu cầu đầu vào và đầu ra:
- Đầu vào: cấu hình `(low, high, bins)` hoặc `GridConfig` (từ `OPTIMAL_CONFIGS` trong `src/config.py`), vector trạng thái liên tục `np.ndarray` hoặc `list[Transition]` liên tục từ M02.
- Đầu ra: chỉ số trạng thái nguyên `state_id` trong `[0, n_states)` và `list[Transition]` rời rạc cho M04.

Yêu cầu cài đặt chi tiết:
1. Trong `src/config.py`:
   - Tạo hai frozen dataclass `GridConfig(name, low, high, bins)` và `OptimalConfig(grid, action_repeat)`.
   - Khai báo hằng số dùng chung: `SAMPLE_STEPS = 200_000`, `SAMPLE_SEED = 42`, `EVAL_EPISODES = 100`, `EVAL_SEED = 42`, `GIF_DEMO_SEED = 45`, `GAMMA = 0.99`, `THETA = 1e-6`, `MIN_VISITS_RELIABLE = 30`.
   - Khai báo `OPTIMAL_CONFIGS` cho hai môi trường:
     - `CartPole-v1`: lưới `"E"`, `low=(-1.0, -2.0, -0.2095, -2.5)`, `high=(1.0, 2.0, 0.2095, 2.5)`, `bins=(1, 4, 10, 10)` (400 states), `action_repeat=1`.
     - `MountainCar-v0`: lưới `"Mịn"`, `low=(-1.2, -0.07)`, `high=(0.6, 0.07)`, `bins=(36, 28)` (1,008 states), `action_repeat=20`.
2. Trong `src/discretization/state_discretizer.py`, tạo class `StateDiscretizer`:
   - `__init__(self, low, high, bins)`: tính `self.n_states`, `self._span = self.high - self.low`, độ rộng ô `self._bin_width = self._span / self.bins` và vector bước nhảy `self._strides` theo thứ tự C (`ravel_multi_index`).
   - `@classmethod from_config(cls, grid: GridConfig) -> StateDiscretizer` và `@classmethod from_env(cls, env_name: str) -> StateDiscretizer` (đọc từ `OPTIMAL_CONFIGS[env_name].grid`).
   - `bin_indices(self, state) -> tuple[int, ...]`: tính `floor((state - low) / bin_width)` rồi `clip` về `[0, bins - 1]`.
   - `discretize(self, state) -> int`: ánh xạ sang chỉ số nguyên duy nhất trong `[0, n_states)`.
   - `decode(self, index) -> tuple[int, ...]`: giải mã ngược `state_id` về bộ chỉ số bin bằng `np.unravel_index`.
   - `bin_center(self, index) -> np.ndarray`: trả về tọa độ tâm ô của `index`.
   - `discretize_batch(self, states: np.ndarray) -> np.ndarray`: vector hóa bằng NumPy (`idx @ self._strides`) cho mảng `(N, D)`.
   - `quantization_error_per_dim(self, states: np.ndarray) -> np.ndarray`: tính sai số lượng tử hóa trung bình theo từng chiều (`%` độ rộng `[low, high]`).
   - `discretize_transitions(self, transitions) -> list[Transition]`: dùng `discretize_batch` cho cả `state` và `next_state` (trả về `[]` nếu danh sách rỗng).
