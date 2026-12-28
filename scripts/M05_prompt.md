# Prompt code M05: Value Iteration và Policy Iteration

Viết hai file `src/dynamic_programming/value_iteration.py` và `src/dynamic_programming/policy_iteration.py` bằng Python (chỉ dùng `numpy`, `dataclasses`, `pathlib`, `time` và `EstimatedMDP` từ `src.mdp.mdp_model`), thiết kế gọn bằng class, không viết mã kiểm tra kiểu dữ liệu dư thừa.

Yêu cầu đầu vào và đầu ra:
- Đầu vào: `mdp: EstimatedMDP` từ M04 cùng siêu tham số `gamma = 0.99`, `theta = 1e-6`, `default_action = 0`.
- Đầu ra: dataclass `DPResult` chứa `V`, `policy`, `num_iterations`, `converged`, `deltas`, `execution_time`, `total_eval_sweeps`, hỗ trợ lưu/nạp model `.npz`.

Yêu cầu cài đặt chi tiết:
1. Trong `value_iteration.py`:
   - Tạo dataclass `DPResult` kèm method `save(self, path) -> Path` (`np.savez_compressed`) và `@classmethod load(cls, path) -> DPResult` để lưu và nạp lại `V*`, `policy*` mà không cần giải lại DP.
   - Tạo class `ValueIteration`: lặp tối đa `max_iterations = 10_000` vòng quét Bellman Optimality đồng bộ bằng phép nhân ma trận `Q = R + gamma * (P_continue @ V)`. Gán `Q = -np.inf` tại các cặp `(s, a)` chưa có mẫu (`~valid_actions`) để tránh chọn nhầm trên bài toán phạt âm. Cập nhật `V_new[active] = max_a Q[active]`, dừng khi `max|V_new - V| < theta`, sau đó trích xuất chính sách tham lam `argmax_a Q` trên `active_states` (trạng thái chưa gặp dùng `default_action`).
2. Trong `policy_iteration.py`:
   - Tạo class `PolicyIteration` gồm các method:
     - `_initial_policy()`: khởi tạo chính sách hợp lệ trên mọi `active_states` (ưu tiên `default_action` nếu có mẫu, ngược lại lấy hành động hợp lệ đầu tiên).
     - `evaluate_policy(policy, V_init)`: trích `R_pi` và `Pc_pi = P_continue[idx, policy, :]` trên `active_states`, đánh giá chính sách bằng `V_new = R_pi + gamma * (Pc_pi @ V)` với warm start từ `V_init`, dừng khi `max|V_new - V| < theta` (tối đa `max_eval_iterations = 10_000`).
     - `improve_policy(V, policy)`: tính `Q = R + gamma * (P_continue @ V)` với mask `-np.inf`, chọn hành động tham lam và giữ nguyên hành động cũ khi hòa trong ngưỡng dung sai nhỏ để tránh dao động vô hạn giữa hai hành động bằng điểm.
     - `solve() -> DPResult`: lặp luân phiên `evaluate_policy` và `improve_policy` cho đến khi chính sách ổn định và pha đánh giá đã hội tụ, cộng dồn `total_eval_sweeps`.
