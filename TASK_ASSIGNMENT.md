# TASK ASSIGNMENT
# Reinforcement Learning Fundamentals

## 1. Mục tiêu phân công

Phân chia công việc cho 7 thành viên dựa trên DESIGN đã thống nhất, bảo đảm:

- Khối lượng và độ khó tương đối cân bằng.
- Mỗi thành viên có phạm vi công việc rõ ràng.
- Các module có thể được phát triển độc lập và tích hợp.
- Không mở rộng phạm vi ngoài DEFINE và DESIGN.

Giả định: 7 thành viên có trình độ Python và Reinforcement Learning tương đương nhau.

## 2. Bảng phân công

| Thành viên | Module phụ trách | Nhiệm vụ |
|---|---|---|
| TV1 | M01 – Environment | Khởi tạo và phân tích CartPole, MountainCar; kiểm tra Observation Space, Action Space, Reward và điều kiện kết thúc Episode. |
| TV2 | M02 – Agent | Xây dựng Random Agent; chạy tối thiểu 100 Episodes cho mỗi môi trường; thu thập Episode Rewards và Continuous Transitions. |
| TV3 | M03 – State Discretization | Xác định phạm vi State, chia bins, xây dựng Discretizer và chuyển Continuous Transitions thành Discrete Transitions. |
| TV4 | M04 – MDP Modeling | Thống kê Samples bằng `dict`; ước lượng Transition Probability và Reward Function; chuyển Estimated MDP sang NumPy arrays. |
| TV5 | M05.1 – Value Iteration | Tự triển khai Value Iteration trên Estimated MDP; kiểm tra kết quả và thông tin hội tụ. |
| TV6 | M05.2 – Policy Iteration | Tự triển khai Policy Iteration, bao gồm Policy Evaluation và Policy Improvement. |
| TV7 | M06 – Evaluation & Visualization | Đánh giá Random Agent và DP Policies; so sánh Value Iteration với Policy Iteration; xây dựng bảng và biểu đồ kết quả. |

## 3. Sản phẩm bàn giao

| Thành viên | File Python | Notebook |
|---|---|---|
| TV1 | `src/environment/environment.py` | `notebooks/01_environment_exploration.ipynb` |
| TV2 | `src/agent/random_agent.py` | `notebooks/02_random_agent.ipynb` |
| TV3 | `src/discretization/state_discretizer.py` | `notebooks/03_state_discretization.ipynb` |
| TV4 | `src/mdp/mdp_model.py` | `notebooks/04_mdp_modeling.ipynb` |
| TV5 | `src/dynamic_programming/value_iteration.py` | Phần thực nghiệm VI trong `notebooks/05_dynamic_programming.ipynb` |
| TV6 | `src/dynamic_programming/policy_iteration.py` | Phần thực nghiệm PI trong `notebooks/05_dynamic_programming.ipynb` |
| TV7 | `src/evaluation/metrics.py`, `src/evaluation/visualization.py` | `notebooks/06_evaluation.ipynb` |

Mỗi thành viên cần bàn giao:

1. Code triển khai chạy được, có chú thích cần thiết.
2. Notebook trình bày quá trình thực nghiệm.
3. Kết quả thực nghiệm trên CartPole và MountainCar theo phạm vi nhiệm vụ.
4. Mô tả đầu vào, đầu ra và cách sử dụng module.
5. Kiểm tra module trước khi tích hợp.

## 4. Phụ thuộc và phối hợp giữa các thành viên

```text
TV1 → TV2 → TV3 → TV4
                    |
              +-----+-----+
              |           |
             TV5         TV6
              |           |
              +-----+-----+
                    |
                   TV7
```

Các điểm cần phối hợp:

- TV1 và TV2: thống nhất cách khởi tạo và tương tác với Environment.
- TV2 và TV3: thống nhất định dạng Continuous Transitions.
- TV3 và TV4: thống nhất Discrete State Representation và Discrete Transitions.
- TV4 với TV5, TV6: thống nhất cấu trúc Estimated MDP.
- TV5 và TV6: thống nhất cách nhận MDP và định dạng kết quả.
- TV7 phối hợp với TV2, TV5 và TV6 để đánh giá và so sánh kết quả.

## 5. Thứ tự triển khai và tích hợp

| Giai đoạn | Thành viên | Công việc |
|---|---|---|
| 1 | TV1, TV2 | Environment và Random Agent |
| 2 | TV3 | State Discretization |
| 3 | TV4 | MDP Modeling |
| 4 | TV5, TV6 | Value Iteration và Policy Iteration |
| 5 | TV7 | Evaluation và Visualization |
| 6 | Cả nhóm | Tích hợp và kiểm thử toàn bộ project |

Các thành viên có thể phát triển song song khi đã thống nhất giao diện và định dạng dữ liệu giữa các module.

## 6. Quy ước chung

- Tuân thủ cấu trúc thư mục trong `DESIGN.md`.
- Mã nguồn và thuật toán chính đặt trong `src/`; Notebook dùng để thực nghiệm, phân tích và trình bày.
- Không tự ý thay đổi giao diện dữ liệu đã thống nhất mà không trao đổi với thành viên phụ thuộc.
- Không triển khai lại chức năng thuộc module khác.
- Không tự ý bổ sung thuật toán hoặc chức năng ngoài phạm vi DEFINE.
- Khi hoàn thành, thành viên cần kiểm tra module độc lập và bàn giao hướng dẫn sử dụng.

## 7. Trạng thái

- DEFINE: Hoàn thành.
- DESIGN: Hoàn thành.
- TASK ASSIGNMENT: Phương án phân công đã thống nhất trên cơ sở trình độ các thành viên tương đương.
