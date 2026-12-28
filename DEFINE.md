# DEFINE.md: Reinforcement Learning Fundamentals

> Ghi chú đồng bộ: Các bài toán, mục tiêu và tiêu chí đánh giá trong tài liệu này giữ nguyên. Bản triển khai hiện tại tổ chức mã nguồn theo kiến trúc class gọn (`src/`, `run_pipeline.py`, `tests/test_pipeline.py`), lưu cache MDP tại `data/processed/`, lưu model DP tại `models/`, kèm báo cáo chi tiết dạng notebook (`notebooks/RL_Fundamentals_Report.ipynb`) và báo cáo tương tác (`results/report.html`).

## 1. Project Name

Reinforcement Learning Fundamentals

## 2. Problem

Dự án giải hai bài toán điều khiển trong Reinforcement Learning: CartPole và MountainCar.

Mục tiêu là xây dựng các Agent học được Policy hiệu quả cho từng môi trường. Random Agent là phương pháp cơ sở (baseline). Dynamic Programming (DP) được dùng để tìm các Policy có hiệu suất tốt hơn.

Cả hai môi trường được mô hình hóa thành Markov Decision Process (MDP). Vì không gian trạng thái ban đầu là liên tục, dự án rời rạc hóa trạng thái để có MDP rời rạc mà các thuật toán DP xử lý được.

Dự án cũng xem xét hiệu quả của DP chịu ảnh hưởng thế nào từ việc rời rạc hóa trạng thái, chất lượng Environment Model ước lượng từ dữ liệu tương tác và chi phí tính toán.

## 3. Target Users

### Người dùng chính

- Sinh viên muốn tìm hiểu và thực hành kiến thức nền tảng của Reinforcement Learning.
- Sinh viên muốn hiểu quá trình tương tác Agent-Environment, mô hình hóa MDP, rời rạc hóa trạng thái và áp dụng DP.

### Người dùng phụ

- Giảng viên và người hướng dẫn muốn dùng dự án làm tài liệu tham khảo hoặc ví dụ thực hành khi dạy kiến thức nền tảng của Reinforcement Learning.

## 4. Input / Output

### 4.1. Input

- Môi trường: CartPole và MountainCar từ thư viện Gymnasium.
- Quan sát và tín hiệu từ môi trường: State/Observation, Reward và các tín hiệu kết thúc Episode.
- Hành động: các Action do Agent chọn khi tương tác với môi trường.
- Tham số cấu hình:
  - Số bins dùng để rời rạc hóa từng chiều trạng thái.
  - Hệ số chiết khấu (Discount Factor, γ).
  - Số Episode.
  - Số Samples dùng để ước lượng MDP.

Environment Model được xây dựng từ các Samples thu thập qua tương tác Agent-Environment. Các transition có dạng `(s, a, r, s')` được dùng để ước lượng Transition Probabilities và Reward Function.

### 4.2. Output

- Phân tích môi trường: Observation Space, Action Space, Reward và điều kiện kết thúc Episode.
- Kết quả Random Agent: Reward theo từng Episode và Reward trung bình.
- Không gian trạng thái rời rạc: biểu diễn trạng thái rời rạc tạo từ Observation liên tục.
- MDP ước lượng: Transition Probabilities và Reward Function ước lượng từ Samples.
- Kết quả DP: Value Function và Policy thu được từ Value Iteration và Policy Iteration.
- Kết quả đánh giá: Reward trung bình, độ dài Episode, khả năng hội tụ, độ ổn định và chi phí tính toán.
- Trực quan hóa: Learning Curves và các biểu đồ so sánh kết quả thực nghiệm.

## 5. Core Features

### F01. Khám phá môi trường (Environment Exploration)

- Khởi tạo CartPole và MountainCar bằng Gymnasium.
- Phân tích Observation Space, Action Space, Reward và điều kiện kết thúc Episode của từng môi trường.

### F02. Xây dựng Random Agent

- Triển khai Random Agent cho cả hai môi trường.
- Chạy ít nhất 100 Episodes trên mỗi môi trường.
- Tính Reward trung bình và vẽ Learning Curve.

### F03. Mô hình hóa MDP (MDP Modeling)

- Xác định State, Action, Reward và điều kiện kết thúc.
- Mô hình hóa CartPole và MountainCar thành MDP.

### F04. Rời rạc hóa trạng thái và ước lượng mô hình (State Discretization & Model Estimation)

- Chia không gian trạng thái liên tục thành các trạng thái rời rạc.
- Thu thập Samples chuyển trạng thái qua tương tác Agent-Environment.
- Ước lượng Transition Probabilities và Reward Function từ Samples.

### F05. Triển khai Dynamic Programming

- Triển khai Value Iteration.
- Triển khai Policy Iteration, gồm Policy Evaluation và Policy Improvement.
- Áp dụng cả hai thuật toán trên MDP rời rạc ước lượng cho CartPole và MountainCar.

### F06. Đánh giá hiệu suất (Performance Evaluation)

- So sánh Value Iteration và Policy Iteration.
- So sánh các Policy thu được từ DP với Random Agent.
- Đánh giá Reward trung bình, khả năng hội tụ và độ ổn định.
- Trực quan hóa và trình bày kết quả thực nghiệm.

## 6. Technology Constraints

### 6.1. Ngôn ngữ lập trình

- Python.

### 6.2. Thư viện cốt lõi

- Gymnasium: mô phỏng và tương tác với môi trường.
- NumPy: tính toán số học và xử lý dữ liệu.
- Matplotlib: trực quan hóa dữ liệu và kết quả thực nghiệm.

Được dùng thêm thư viện hỗ trợ khi cần, miễn là chúng không thay thế việc tự triển khai các thuật toán cốt lõi.

### 6.3. Môi trường phát triển

- Jupyter Notebook (`.ipynb`): chạy thí nghiệm, phân tích và trình bày kết quả.
- Python Modules (`.py`): chứa logic xử lý, thuật toán và các thành phần tái sử dụng được.

### 6.4. Ràng buộc triển khai

- Tự triển khai Random Agent, Value Iteration và Policy Iteration.
- Xây dựng MDP ước lượng từ các Samples thu thập qua tương tác với môi trường.
- Áp dụng State Discretization cho không gian quan sát liên tục.
- Dùng MDP rời rạc ước lượng làm đầu vào cho DP.
- Tổ chức mã nguồn theo module để các thành phần được phát triển độc lập rồi tích hợp.

## 7. Evaluation

### E01. Tính đúng đắn chức năng (Functional Correctness)

- Kiểm tra tính đúng đắn của Environment Exploration, Random Agent, MDP Modeling, State Discretization và DP.

### E02. Hiệu suất thuật toán (Algorithm Performance)

- So sánh Value Iteration và Policy Iteration.
- Đánh giá quá trình hội tụ, số vòng lặp và thời gian thực thi.

### E03. Hiệu suất Policy (Policy Performance)

- So sánh Policy của Value Iteration và Policy Iteration với Random Agent.
- Đánh giá Policy trên cả MDP ước lượng và môi trường Gymnasium thực tế.
- Dùng Reward trung bình, độ dài Episode và tỷ lệ thành công (Success Rate) khi phù hợp với tiêu chí của môi trường.

### E04. Chất lượng mô hình (Model Quality)

- Đánh giá chất lượng ước lượng Transition Probabilities và Reward Function.
- Khảo sát ảnh hưởng của số Samples đến độ tin cậy của mô hình.
- Phân tích quan hệ giữa sai số ước lượng mô hình và hiệu suất Policy.

### E05. Hiệu quả tính toán (Computational Efficiency)

- Đánh giá thời gian thực thi và mức sử dụng bộ nhớ.
- Khảo sát ảnh hưởng của việc rời rạc hóa trạng thái và kích thước State Space đến chi phí tính toán.
