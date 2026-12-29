# Prompt code M04: Ước lượng mô hình MDP bằng MLE

Viết file `src/mdp/mdp_model.py` bằng Python (dùng `numpy`, `dataclasses`, `pathlib` và `Transition` từ `src.agent.random_agent`), thiết kế gọn bằng class, không viết mã kiểm tra kiểu dữ liệu dư thừa.

Yêu cầu đầu vào và đầu ra:
- Đầu vào: `n_states` (từ M03), `n_actions` (từ M01) và danh sách `Transition` rời rạc từ M03.
- Đầu ra: dataclass `EstimatedMDP` (dạng đặc) chứa `P`, `R`, `P_continue`, `terminal_mask`, `visits`, hỗ trợ lưu/tải cache `.npz`.

Yêu cầu cài đặt chi tiết:
1. Tạo dataclass `EstimatedMDP`:
   - Các trường: `P` `(S, A, S)`, `R` `(S, A)`, `P_continue` `(S, A, S)`, `terminal_mask` `(S,)`, `visits` `(S, A)`.
   - Các property: `n_states`, `n_actions`, `valid_actions` (`visits > 0`), `active_states` (`valid_actions.any(axis=1) & ~terminal_mask`).
   - `save(self, path) -> Path` và `@classmethod load(cls, path) -> EstimatedMDP`: lưu/đọc nén 5 mảng bằng `np.savez_compressed`.
2. Tạo class `MDPModel`:
   - Ghi rõ 3 công thức MLE trong docstring:
     - `P(s' | s, a) = N(s, a, s') / N(s, a)`
     - `P_continue(s' | s, a) = N_cont(s, a, s') / N(s, a)` (chỉ đếm bước `terminated=False`)
     - `R(s, a) = (1 / N(s, a)) * sum(r | s, a)`
   - `__init__(self, n_states, n_actions)`: lưu `self.n_states`, `self.n_actions`.
   - `fit(self, transitions) -> EstimatedMDP`: duyệt từng transition trong `transitions`, cộng dồn `visits[s, a]`, `reward_sums[s, a]`, `edges[s, a, ns]` và `continued[s, a, ns]` (chỉ cộng khi `not t.terminated` để ngắt bootstrap khi `terminated=True` và giữ bootstrap khi `truncated=True`), đánh dấu `saw_live` / `saw_terminal`, rồi chia bằng `np.divide(..., where=...)` để tính `R`, `P`, `P_continue` dạng đặc `(S, A, S)` và `terminal_mask = saw_terminal & ~saw_live`.
