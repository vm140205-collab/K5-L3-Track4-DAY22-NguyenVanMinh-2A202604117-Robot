# Báo cáo Day 22 · Nhánh Robot · Nhận thức 3D

Họ tên: Nguyễn Văn Minh · MSSV: 2A202604117 · Ngày: 08/12/2026

Số liệu lấy từ `src/robot/results.json` và `src/robot/results/*.csv` do `python run_all.py all` sinh ra.

## 1. Depth và median scaling

| predictor `noisy` | AbsRel | RMSE (m) | δ1 | scale |
|---|---|---|---|---|
| none | 0.2000 | 1.1610 | 0.4993 | 1.0000 |
| median | 0.0419 | 0.2994 | 1.0000 | 1.2671 |

Trong `xyz_after_lsq` của `noisy`, `xyz_median_m` = 0.1503 và `xyz_p95_m` = 0.6909. Với khoảng 95% số điểm hợp lệ, sai số 3D sau căn chỉnh không vượt quá 0.69 m. Đó không phải sai số tối đa: 5% điểm còn lại có thể sai nhiều hơn, nên không thể coi là an toàn ở khoảng cách gần.

Nhân `median(gt) / median(pred)` để đưa hai phân bố về cùng thang trước khi so sánh. Cách này tách lỗi tỉ lệ toàn cục khỏi phần sai số còn lại. Hệ số được tính từ ground truth, tức là dùng thông tin robot không có lúc chạy. Số sau median scaling là kết quả có hỗ trợ căn chỉnh, không phải sai số thật của hệ thống tự hành.

## 2. Mô hình tương đối và điểm thưa

| predictor `relative` | AbsRel | δ1 |
|---|---|---|
| none | 0.7454 | 0.0000 |
| median | 0.1222 | 0.9434 |
| lsq_depth | 0.0786 | 0.9241 |
| lsq_disparity | 0.0397 | 1.0000 |

`relative` dự đoán nghịch đảo độ sâu dạng `pred ≈ a / gt + b`. Khớp `s · pred + t ≈ 1 / gt` đúng với mô hình sinh dữ liệu, đưa AbsRel xuống 0.0397 và δ1 lên xấp xỉ 1. `lsq_depth` khớp affine trên trục depth nên sai dạng mô hình; median chỉ sửa được scale. Mô hình metric đã dự đoán depth theo mét, nên cần báo cả số chưa căn. Nếu nó chỉ lệch một hệ số nhân thì căn scale là đủ; khi chạy thật, có thể ước lượng hệ số đó từ nguồn đo tuyệt đối như LiDAR hoặc stereo.

**2b.** Căn chỉnh chỉ bằng điểm LiDAR thưa (`sparse_align`, predictor `relative`):

| căn bằng | % pixel | AbsRel | xyz_p95 (m) |
|---|---|---|---|
| gt_dense | 91.0 | 0.0397 | 0.6929 |
| sparse, mỗi 6 hàng | 7.5 | 0.0397 | 0.6933 |
| sparse, mỗi 12 hàng | 3.8 | 0.0398 | 0.6946 |
| sparse, mỗi 24 hàng | 1.9 | 0.0399 | 0.6944 |

Mức thưa nhất đã thử (mỗi 24 hàng, khoảng 1.9% pixel có mốc) vẫn cho AbsRel 0.0399 và p95 0.6944 m, gần như không đổi so với GT dày. Trong thí nghiệm này, điểm mốc đến từ bề mặt của cảnh render nên không bị nhiễu khoảng cách, sai ngoại chuẩn hay lệch thời gian với ảnh. Trên robot thật, các sai lệch đó có thể làm mốc rơi vào nhầm bề mặt ở biên vật thể. Khi mốc ít, phép khớp cũng nhạy hơn với điểm ngoại lai.

## 3. Ngưỡng mặt đường

| threshold | ground_recall | object_points_lost | low_obstacle_points_lost |
|---|---|---|---|
| 0.1 | 0.9665 | 0.0270 | 0.2286 |
| 0.15 | 0.9883 | 0.0505 | 0.4390 |
| 0.2 | 0.9957 | 0.0759 | 0.5866 |
| 0.3 | 0.9999 | 0.1291 | 0.9798 |

Trên seed 0–4, nới ngưỡng từ 0.1 lên 0.3 chỉ tăng ground recall khoảng 3.3 điểm phần trăm, nhưng số điểm vật thấp bị xóa tăng từ 22.9% lên 98.0%. Điểm thuộc vật thấp nằm trong dải dung sai nên bị coi là inlier; ngưỡng càng rộng thì càng dễ mất điểm của vật. Ngưỡng 0.2 là một phương án đánh đổi để thử tiếp: ground recall 0.9957 và còn giữ 41.3% điểm vật thấp. Chưa thể gọi nó an toàn. Nếu ưu tiên giữ vật thấp, 0.1 giữ nhiều điểm vật hơn nhưng để lọt khoảng 3.4% điểm mặt đường, có thể sinh thêm box giả.

## 4. DBSCAN và box

Trên seed giữ lại với mặc định (`threshold` 0.15, `eps` 0.6), mỗi khung sinh 38.2 box trong khi nhãn có 9.2 box: precision 0.1937, recall 0.8043. Với `eps` 0.8 và ngưỡng 0.3, số box giảm còn 15.0/khung và precision lên 0.4933, recall giữ 0.8043.

DBSCAN có thể gộp hai vật khi các điểm lõi nối được với nhau qua một cầu điểm, thường là vệt mặt đường hoặc điểm nhiễu. Nó có thể tách một vật khi điểm quá thưa để nối các phần của vật, chẳng hạn do khoảng cách, che khuất hoặc lọc mất điểm. Khi đó tối đa một hộp được ghép với nhãn của vật; các hộp dư là FP nếu không khớp nhãn khác. Tia LiDAR có khoảng cách góc cố định nên khoảng cách giữa các điểm lân cận có xu hướng tăng theo bán kính. Có thể thử `eps(r) = max(eps_min, k · r)` thay cho một hằng số và kiểm xem vật ở xa có bớt bị tách mà không bị gộp quá nhiều không.

## 5. Stereo và ảnh thật

| SGBM (chọn trên seed 0–4) | numDisparities | blockSize | độ phủ | AbsRel | xyz_p95 (m) |
|---|---|---|---|---|---|
| seed 5–9, có kết cấu | 32 | 7 | 0.8935 | 0.0428 | 0.6708 |
| seed 5–9, không kết cấu | 32 | 7 | 0.7721 | 0.2884 | 4.7306 |

| TUM | 1 % | 5 % | 10 % |
|---|---|---|---|
| nearest: RMSE / xyz_p95 | 0.1455 / 0.1416 | 0.0917 / 0.0537 | 0.0718 / 0.0329 |
| linear: RMSE / xyz_p95 | 0.1268 / 0.2621 | 0.0811 / 0.1179 | 0.0639 / 0.0718 |

Trên seed 0–4, cấu hình 32/7 có XYZ p95 thấp nhất trong các cấu hình phủ ít nhất 80%. Vùng trơn không có dấu hiệu cục bộ đủ rõ để phân biệt các ứng viên disparity, nên có thể bị ghép sai hoặc bị loại khi kiểm tra tính nhất quán. Cùng cấu hình đó, ảnh không kết cấu chỉ phủ 0.7721 thay vì 0.8935 và p95 tăng từ 0.6708 m lên 4.7306 m.

Ở TUM, `linear` làm mượt, cho RMSE depth thấp hơn, nhưng tại biên nó có thể trộn depth nền với depth tiền cảnh. `nearest` giữ nguyên giá trị của một điểm lân cận, nên trong các lượt đo này có đuôi sai số XYZ thấp hơn. Ví dụ ở mức 1%, `linear` có RMSE 0.1268 m so với 0.1455 m, nhưng XYZ p95 là 0.2621 m so với 0.1416 m. RMSE depth và p95 khoảng cách 3D không đo cùng đại lượng. Khi tránh vật, nên xem XYZ p95 ở vùng gần và biên vật cùng với độ phủ; một p95 toàn ảnh tốt không đảm bảo các điểm nguy hiểm đều đúng.

## 6. Đề xuất và rủi ro

| Thiết lập | threshold | eps | P | R | F1 | low lost |
|---|---|---|---|---|---|---|
| mặc định, seed 5–9 | 0.15 | 0.60 | 0.1937 | 0.8043 | 0.3122 | 0.4547 |
| chọn trên seed 0–4, báo trên seed 5–9 | 0.30 | 0.80 | 0.4933 | 0.8043 | 0.6116 | 0.9237 |

Cặp 0.30/0.80 được chọn vì có F1 cao nhất trên seed 0–4 (0.5045). Trên seed giữ lại, F1 tăng từ 0.3122 lên 0.6116 và recall không đổi. Mặt đường được lấy sạch hơn, phù hợp với việc quan sát được ít hộp dư hơn. Nhưng nó xóa 92.4% điểm của vật thấp, nên không dùng kết quả F1 này để kết luận robot tránh vật tốt.

Để thử tiếp, tôi đề xuất 0.20/0.80 như một điểm đánh đổi, chưa coi là cấu hình triển khai. Trên seed tuning nó cho ground recall 0.9957, low lost 0.5866 và F1 0.3333. Dữ liệu thật có thể có mặt đường cong hoặc thay đổi độ dốc mà một mặt phẳng không mô tả được. Khi đó bộ lọc có thể bỏ sót mặt đường hoặc xóa vật cản thấp; nên đo riêng nhóm vật thấp, thay vì chỉ xem F1 chung.

## Bonus (nếu làm)

Không làm bonus.

## Dùng AI

Tôi dùng AI để hỏi khái niệm theo từng câu, nhận gợi ý cú pháp NumPy và khung hàm, kiểm tra phần mã tôi điền, chạy test/thí nghiệm và đối chiếu báo cáo với file kết quả. AI hỗ trợ chép mã và báo cáo vào đúng tệp, chỉnh các chỗ diễn đạt kỹ thuật và thực hiện commit/push.
