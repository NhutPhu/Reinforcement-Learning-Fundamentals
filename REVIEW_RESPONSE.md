# Phản hồi rà soát 16 góp ý của nhóm

Tài liệu này tổng hợp trạng thái xử lý từng mục trong 16 góp ý rà soát mã nguồn và báo cáo, kèm lý do kỹ thuật cho các mục giữ nguyên thiết kế hiện tại.

## 1. Bảng tổng hợp 16 mục

| Mục | Nội dung góp ý | Trạng thái | Cách xử lý |
| --- | --- | --- | --- |
| 1 | `run_pipeline.py` gọi `HTMLReportBuilder` làm ghi đè `results/report.html` | Đã sửa | Gỡ `HTMLReportBuilder` khỏi `run_pipeline.py`, đổi sang in tóm tắt ra terminal và xóa `src/evaluation/html_report.py`. |
| 2 | `src/evaluation/visualization.py` mồ côi | Đã xử lý | Xóa file vì không còn caller nào trong luồng chính. |
| 3 | `visualization.plot_comparison` lỗi `TypeError` với `EvalResult` | Đã xử lý | Tự hết khi xóa `src/evaluation/visualization.py`. |
| 4 | `_plot_m06` trong `html_report.py` tính SEM theo `ddof=0` | Đã xử lý | Tự hết khi xóa `src/evaluation/html_report.py`. |
| 5 | Phân tích lỗi 6.1 chưa có trong code mới | Đã sửa | Thêm `FailureStats` và `PolicyEvaluator.analyze_failures(policy, mdp)` trong `src/evaluation/metrics.py`, gọi trực tiếp ở `run_pipeline.py` và bổ sung test. |
| 6 | GIF demo không còn được pipeline tự sinh | Giữ nguyên | Giữ sẵn 2 file `.gif` trong `results/figures/` cho báo cáo, không đưa code vẽ frame vào pipeline RL. |
| 7 | `results/tables/*.csv` không còn được code mới tạo | Xóa file thừa | Xóa `results/tables/`, `results/experiment_logs/` và các ảnh `.png` cũ để tránh lệch số liệu với code mới. |
| 8 | `report.html` thiếu tỷ lệ unseen state của CartPole ở tab M06 | Đã sửa | Bổ sung `0.02% unseen (6 bước)` ngay dưới biểu đồ CartPole ở tab M06 (đồng bộ với MountainCar và tab Kết luận). |
| 9 | 7 file unit test cũ lỗi `ImportError` | Đã sửa | Thay bằng `tests/test_pipeline.py` khớp API class M01 đến M06 và xóa 7 file test cũ. |
| 10 | Notebooks 01 đến 06 và `RL_Fundamentals_Report.ipynb` lỗi API cũ | Đã xử lý | Xóa `notebooks/` và `RL_Fundamentals_Report.ipynb`, chỉ giữ báo cáo chính là `results/report.html`. |
| 11 | `MDPModel.fit` bỏ validation so với `build_mdp` cũ | Giữ nguyên | Thiết kế chủ đích giữ luồng class gọn (chi tiết ở mục 2). |
| 12 | `EstimatedMDP` không có `__post_init__` và không chứa `gamma` | Giữ nguyên | Tách siêu tham số `gamma` khỏi mô hình MDP (chi tiết ở mục 2). |
| 13 | Docstring của `MDPModel` thiếu công thức MLE | Đã sửa | Bổ sung công thức `P`, `P_continue` và `R` ngay trong docstring của `MDPModel`. |
| 14 | `PolicyEvaluator` và `EvalResult` lược bỏ validation, `compare_agents`, `n_episodes`, `std_length` | Giữ nguyên | Các hàm và field này dư thừa trên thiết kế mới (chi tiết ở mục 2). |
| 15 | Snippet M06 trong `report.html` là vòng lặp rút gọn | Giữ nguyên | Chủ đích trình bày thuật toán dễ đọc trong báo cáo (chi tiết ở mục 2). |
| 16 | `report.html` tham chiếu ảnh ngoài `../images/*.png` và `figures/*.gif` | Giữ nguyên | Giữ repo gọn, dễ sửa và tránh phình dung lượng file HTML (chi tiết ở mục 2). |

## 2. Lý do kỹ thuật cho các mục giữ nguyên hoặc xóa bỏ

### Mục 6 và mục 7 (GIF demo và `results/tables/*.csv`)
Toàn bộ bảng số liệu so sánh đã nằm trực tiếp trong `results/report.html` và được in lại ra terminal khi chạy `python run_pipeline.py`, nên thư mục `results/tables/` cùng các file log cũ không còn tác dụng và cần xóa để tránh tình trạng dữ liệu cũ không khớp code mới.

Với hai file `results/figures/demo_cartpole_policy.gif` và `results/figures/demo_mountaincar_policy.gif`, nhóm giữ nguyên làm tài liệu minh họa tĩnh cho tab M06 trong `report.html` (tương tự 7 ảnh trong `images/`). Không viết lại hàm xuất GIF vào `run_pipeline.py` để tránh phải phụ thuộc thêm thư viện `pillow` và giữ phần mã nguồn tập trung vào luồng thuật toán RL.

### Mục 11, mục 12 và phần validation của mục 14
Dự án được tái cấu trúc theo hướng class khép kín, nơi đầu ra của từng module (`EnvInfo`, `Transition`, `StateDiscretizer`, `EstimatedMDP`, `DPResult`) được quy định cố định làm đầu vào cho module kế tiếp. Việc chủ động bỏ các lớp kiểm tra kiểu dữ liệu và điều kiện biên lặp lại giữa các tầng giúp mã nguồn ngắn gọn, dễ đọc và không bị loãng bởi mã kiểm tra đầu vào.

Riêng góp ý ở mục 12 về việc `EstimatedMDP` không lưu hệ số chiết khấu `gamma`, cách tách hiện tại đúng với bản chất bài toán. `EstimatedMDP` chỉ biểu diễn động lực học môi trường ước lượng từ dữ liệu mẫu (`P`, `R`, `P_continue`, `terminal_mask`, `visits`), còn `gamma` là siêu tham số thuộc bộ giải (`ValueIteration` và `PolicyIteration`). Tách riêng cho phép giải nhiều mức `gamma` khác nhau trên cùng một mô hình MDP mà không cần ước lượng lại.

### Mục 14 (`compare_agents`, `compare_algorithms`, `n_episodes`, `std_length`)
Phương thức `PolicyEvaluator.compare` đã thay thế vai trò của hai hàm cũ `compare_agents` và `compare_algorithms`.

Trường `n_episodes` không cần lưu riêng vì luôn bằng `len(result.episode_rewards)`. Trường `std_length` cũng không cần thiết trên hai môi trường của dự án vì mỗi bước ở `CartPole-v1` nhận đúng `+1.0` (`length == reward`) còn mỗi bước ở `MountainCar-v0` nhận đúng `-1.0` (`length == -reward`), dẫn tới `std_length` trùng hoàn toàn với `std_reward`.

### Mục 15 (Đoạn mã minh họa trong `report.html`)
Các khối source code trong `results/report.html` được viết liền mạch ở mức tối giản để người đọc hoặc giảng viên nắm nhanh luồng thuật toán chính của từng giai đoạn mà không bị rối bởi cấu trúc class hay mã phụ trợ. Mã nguồn cài đặt đầy đủ theo hướng đối tượng nằm trực tiếp trong thư mục `src/` và `run_pipeline.py`.

### Mục 16 (`report.html` tham chiếu file ảnh và GIF bên ngoài)
Tách ảnh ra `images/` và `results/figures/` giữ file `results/report.html` ở mức nhẹ (dưới 100 KB), dễ theo dõi thay đổi trên Git và dễ cập nhật riêng từng hình mà không phải nhúng Base64 khiến file HTML phình lên hơn 15 MB. Khi nộp bài hoặc trình chiếu, nhóm mở `results/report.html` ngay trong thư mục dự án (hoặc nén cả thư mục dự án khi chia sẻ) để đảm bảo hiển thị đầy đủ 7 ảnh minh họa và 2 ảnh GIF thực tế.
