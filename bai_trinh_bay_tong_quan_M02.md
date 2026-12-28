# Bài trình bày phần tổng quan đến M02

Tài liệu này là kịch bản nói trực tiếp theo đúng thứ tự các tab Tổng quan, Pipeline, M01 và M02 trong file `results/report.html`.

## 1. Tổng quan bài toán và cách làm

Mở tab Tổng quan trên trình duyệt.

Chào thầy và các bạn. Hôm nay nhóm trình bày bài thực hành về học tăng cường nền tảng, cụ thể là giải hai bài toán điều khiển liên tục trong Gymnasium gồm `CartPole-v1` và `MountainCar-v0` bằng hai thuật toán Dynamic Programming là Value Iteration và Policy Iteration.

Về hai bài toán, ở `CartPole-v1`, xe chạy trên đường ray chỉ có hai hành động là đẩy trái hoặc đẩy phải để giữ thanh đứng cân bằng mà không để thanh đổ hay xe trượt ra khỏi đường ray. Ở `MountainCar-v0`, xe nằm dưới đáy thung lũng và động cơ không đủ mạnh để leo thẳng lên cờ đích ở sườn phải, nên xe phải đánh võng qua lại hai bên dốc để tích động năng.

Vấn đề cốt lõi của đề bài là Value Iteration và Policy Iteration thuộc nhóm thuật toán dạng bảng. Cả hai thuật toán đều yêu cầu tập trạng thái hữu hạn, cùng ma trận xác suất chuyển trạng thái `P(s' | s, a)` và hàm phần thưởng `R(s, a)` biết trước. Trong khi đó, cả hai môi trường Gymnasium đều có trạng thái là số thực liên tục và không cung cấp sẵn bảng chuyển trạng thái.

Để giải quyết, nhóm xây dựng quy trình học tăng cường dựa trên mô hình (Model-based RL). Nhóm dùng Random Agent tương tác trực tiếp với môi trường để thu thập dữ liệu mẫu, cắt biên và rời rạc hóa không gian trạng thái thành lưới hữu hạn, sau đó ước lượng bảng `P`, `R` và ma trận xác suất tiếp tục `P_continue` bằng phương pháp hợp lý cực đại (MLE). Cuối cùng, nhóm giải tìm hàm giá trị tối ưu và chính sách tối ưu bằng Value Iteration và Policy Iteration, rồi đưa chính sách quay lại chạy trên môi trường liên tục thật để đo hiệu suất.

Nhìn vào bốn mục tiêu ở khung phía trên màn hình, bài thực hành hướng đến bốn nội dung chính: hiểu mô hình Agent, Environment và phân tích State, Action, Reward, Episode; làm việc với thư viện Gymnasium để xây dựng Random Agent lấy mốc baseline và thu thập mẫu; mô hình hóa bài toán thành MDP rời rạc; cuối cùng là áp dụng Dynamic Programming trên MDP rời rạc và kiểm chứng lại trên môi trường thật.

## 2. Kiến trúc pipeline

Chuyển sang tab Pipeline.

Toàn bộ dự án được tổ chức thành 6 module độc lập viết theo hướng đối tượng, quy định rõ đầu vào và đầu ra giữa các tầng:

- M01 (`Environment`) khởi tạo môi trường Gymnasium và trích xuất thông số cấu tạo `EnvInfo`.
- M02 (`RandomAgent`) chạy đánh giá baseline và thu thập danh sách mẫu tương tác `Transition` liên tục.
- M03 (`StateDiscretizer`) đổi từng vector trạng thái liên tục thành chỉ số nguyên `state_id` và xuất danh sách `Transition` rời rạc.
- M04 (`MDPModel`) ước lượng mô hình `EstimatedMDP` gồm `P`, `R`, `P_continue` và số lần ghé thăm `visits`.
- M05 (`ValueIteration` và `PolicyIteration`) giải mô hình MDP để tìm hàm giá trị tối ưu `V*` và chính sách tối ưu `policy*`.
- M06 (`PolicyEvaluator`) đưa chính sách tìm được chạy lại trên môi trường thật qua 100 paired seeds để so sánh công bằng với Random Agent.

Một điểm cần lưu ý trên sơ đồ là hai nhánh đường nét đứt đi thẳng từ M01 và M03 vào M06. Lý do là khi đánh giá thực tế, tác nhân vẫn nhận trạng thái liên tục từ môi trường thật ở M01, phải đi qua bộ rời rạc hóa của M03 để lấy `state_id`, rồi mới tra cứu hành động tương ứng trong mảng chính sách của M05.

Phần tiếp theo mình sẽ trình bày chi tiết hai giai đoạn đầu là M01 và M02.

## 3. M01: Khám phá môi trường

Chuyển sang tab M01.

Mục tiêu của M01 là khởi tạo hai môi trường và khảo sát đầy đủ các thông số ảnh hưởng trực tiếp đến thiết kế của các bước sau, gồm không gian quan sát, không gian hành động, quy tắc thưởng và điều kiện kết thúc lượt chơi.

Với `CartPole-v1`, trạng thái có 4 chiều liên tục gồm vị trí xe `x`, vận tốc xe `x'`, góc thanh `theta` và vận tốc góc `theta'`, kèm 2 hành động đẩy trái hoặc đẩy phải. Mỗi bước giữ được thanh nhận thưởng `+1.0` điểm, giới hạn tối đa `500` bước một lượt. Hai chiều `x` và `theta` có ngưỡng dừng vật lý là `|x| > 2.4` và `|theta| > 0.2095` rad (tương đương 12 độ), còn hai chiều vận tốc `x'` và `theta'` trong Gymnasium có biên từ âm vô cực đến dương vô cực. Phát hiện này rất thực tế vì ở M03 nhóm bắt buộc phải tự đặt khoảng cắt biên hữu hạn cho hai chiều vận tốc mới chia lưới được.

Với `MountainCar-v0`, trạng thái có 2 chiều đều bị chặn chặt là vị trí `x` trong `[-1.2, 0.6]` (đích ở `x >= 0.5`) và vận tốc `v` trong `[-0.07, 0.07]`, kèm 3 hành động rời rạc là đẩy trái, giữ nguyên và đẩy phải. Mỗi bước xe chưa tới đích bị phạt `-1.0` điểm, giới hạn tối đa `200` bước một lượt.

Một phát hiện kỹ thuật khác ở M01 là phải tách riêng hai cờ kết thúc của Gymnasium là `terminated` và `truncated`. Cờ `terminated = True` báo hiệu lượt chơi kết thúc thật do vật lý bài toán như thanh bị đổ hoặc xe chạm đích. Cờ `truncated = True` chỉ là hết giới hạn thời gian 500 bước hoặc 200 bước. Việc tách rõ hai cờ ngay từ M01 giúp M04 ngắt giá trị tương lai đúng tại các bước `terminated` và vẫn giữ ước lượng tiếp nối tại bước `truncated`.

Đầu ra của M01 là đối tượng môi trường cung cấp các thao tác chuẩn `reset`, `step`, `sample_action` cùng bản ghi thông số `EnvInfo` chuyển sang M02.

## 4. M02: Random Agent và thu thập dữ liệu

Chuyển sang tab M02.

Ở giai đoạn M02, nhóm xây dựng Random Agent chọn hành động ngẫu nhiên đều trên không gian hành động để thực hiện hai việc.

Việc thứ nhất là đo mức điểm cơ sở (baseline) trên 100 lượt chạy ở `seed = 42` nhằm có mốc đối chiếu khi chưa áp dụng thuật toán học. Kết quả trên `CartPole-v1` đạt trung bình `22.99 +/- 12.30` điểm, cao nhất chỉ 73 bước và tỷ lệ thắng là `0%`. Trên `MountainCar-v0`, cả 100 lượt đều đạt `-200.00 +/- 0.00` điểm, nghĩa là không có lượt nào chạm đích.

Việc thứ hai là thu thập dữ liệu tương tác liên tục `(state, action, reward, next_state, terminated, truncated)` để ước lượng mô hình MDP. Nhóm thu thập 200,000 bước cho `CartPole-v1` và 100,000 bước cho `MountainCar-v0`.

Tuy nhiên, khi thu mẫu trên `MountainCar-v0` gặp một khó khăn thực tế. Nếu đổi hành động ngẫu nhiên ở từng bước đơn (`action_repeat = 1`), các lực đẩy trái và đẩy phải liên tục triệt tiêu nhau. Như trên khung mô phỏng trực tiếp ở màn hình, xe ở làn `k = 1` chỉ rung lắc quanh đáy thung lũng. Qua thử nghiệm 5 seeds với 100,000 bước mỗi seed, cấu hình `k = 1` ghi nhận trung bình `0.0 +/- 0.0` lần chạm đích và chỉ phủ được `17.7%` số cặp `(s, a)`. Không có mẫu chạm đích thì M04 và M05 sẽ không biết đường đi tới mục tiêu.

Cách xử lý của nhóm là giữ nguyên mỗi hành động ngẫu nhiên trong tối đa `k` bước liên tiếp (`action_repeat`), nhưng vẫn ghi nhận từng bước chuyển đơn lẻ vào tập dữ liệu để không làm sai lệch động lực 1 bước của MDP. Khi tăng lên `k = 10`, số lần chạm đích trung bình tăng lên `12.2 +/- 2.2` lần và độ phủ đạt `69.8%`. Nhóm chọn `k = 15` vì đạt trung bình `40.4 +/- 4.5` lần chạm đích và độ phủ cặp `(s, a)` đạt `73.6% +/- 0.8%`, đủ dữ liệu bao phủ cả vùng đáy thung lũng lẫn vùng sát cờ đích.

Đầu ra của M02 là thống kê baseline `AgentStats` và toàn bộ danh sách `Transition` liên tục chuyển sang M03. Tiếp theo, bạn thành viên kế tiếp sẽ trình bày từ bước rời rạc hóa trạng thái M03 trở đi.
