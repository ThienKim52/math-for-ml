# Giải thích dễ hiểu cho hai notebook

## Notebook 01 — Đạo hàm và gradient số

### Đạo hàm là gì?

Đạo hàm cho biết hàm số đang tăng hay giảm nhanh thế nào tại một điểm. Ta có thể hình dung nó là độ dốc của đường cong ngay tại điểm đó. Công thức dùng giới hạn được xấp xỉ bằng độ dốc giữa hai điểm rất gần nhau.

Trong notebook, công thức sai phân trung tâm lấy giá trị ở cả hai phía:

`[f(x + eps) - f(x - eps)] / (2 * eps)`

`eps` là khoảng cách từ điểm đang xét đến hai điểm thử. Dùng cả hai phía thường cho ước lượng tốt hơn chỉ nhìn về một phía.

### Vì sao kiểm tra với `exp`?

Với hàm bậc hai, sai phân trung tâm có thể cho đạo hàm chính xác về mặt toán học; khi ấy đồ thị khó cho thấy tác động của `eps`. Thí nghiệm dùng `exp(x)` tại `x = 1`, nơi đạo hàm thật là `exp(1)`, nên sai số có thể đo được khi thay đổi `eps`.

- Nếu `eps` khá lớn, hai điểm thử ở xa hơn và độ dốc giữa chúng chưa giống hẳn độ dốc ngay tại `x`.
- Nếu `eps` cực nhỏ, máy tính phải trừ hai số rất gần nhau. Các chữ số chính xác bị mất do làm tròn, nên sai số có thể tăng.
- Vì vậy, sai số thường nhỏ ở một khoảng `eps` nằm giữa hai trường hợp trên; chọn `eps` nhỏ nhất không phải lúc nào cũng tốt nhất.

Trên biểu đồ log-log, mỗi trục dùng thang logarit để nhìn được cả sai số rất nhỏ và nhiều cỡ `eps` trên cùng một hình.

### Gradient nhiều biến

Gradient là một vector gồm các đạo hàm riêng. Mỗi thành phần cho biết hàm thay đổi thế nào khi chỉ thay đổi một tọa độ, giữ các tọa độ còn lại nguyên. Thí nghiệm cuối notebook so sánh gradient tính bằng công thức với gradient ước lượng bằng sai phân trung tâm tại ba điểm. Các số gần nhau trong giới hạn đã đặt là một phép kiểm tra hữu ích, nhưng không chứng minh công thức đúng với mọi điểm.

## Notebook 02 — Gradient descent

### Bước cập nhật và learning rate

Gradient chỉ hướng hàm tăng nhanh nhất quanh điểm hiện tại. Gradient descent đi theo hướng ngược lại để tìm điểm có giá trị hàm thấp hơn:

`điểm mới = điểm cũ - learning_rate * gradient`

`learning_rate` (bước học) quyết định mỗi lần di chuyển xa bao nhiêu. Bước quá nhỏ thường cần nhiều lần cập nhật; bước quá lớn có thể nhảy qua điểm thấp nhất liên tiếp rồi đi xa dần.

### Vì sao vẽ `f - f_min` trên thang log?

Ở ví dụ một biến, giá trị nhỏ nhất là `f_min = -0.25`. Thang logarit chỉ hiển thị số dương, nên không thể vẽ trực tiếp `f(x)` trên thang này. Thay vào đó, vẽ khoảng cách theo giá trị hàm `f(x) - f_min`, luôn không âm, và chặn giá trị nhỏ nhất tại `1e-16` để các điểm đã rất gần cực tiểu vẫn hiện được. Ví dụ hai biến có `g_min = 0`, nên cách làm tương tự cũng áp dụng được.

Biểu đồ contour là bản đồ các đường có cùng giá trị hàm. Giới hạn trục ở `[-5, 6]` giúp đường đi phân kỳ không kéo khung hình ra xa và làm các đường đồng mức biến mất.

### Ngưỡng learning rate trong thí nghiệm hai biến

Với hàm bậc hai này, `L = 4` là độ cong lớn nhất; đồ thị cong hơn theo hướng `y`. Trong hướng đó, mỗi bước nhân sai số với `1 - 4 * learning_rate`. Sai số chỉ nhỏ dần khi trị tuyệt đối của số này nhỏ hơn `1`, tức khi `0 < learning_rate < 2/L = 0.5`. Càng sát ngưỡng từ bên dưới, sai số càng co chậm nên thường cần nhiều bước hơn. Đúng tại `0.5`, sai số đổi dấu nhưng không nhỏ đi; trên ngưỡng thì độ lớn sai số tăng lên.

Riêng với `learning_rate = 0.55`, sai số theo `y` được nhân với `1 - 4 * 0.55 = -1.2` ở mỗi bước. Dấu âm khiến điểm đổi phía quanh `y = -1`, còn trị tuyệt đối `1.2 > 1` khiến khoảng cách đến `-1` tăng 20% mỗi bước. Vì vậy, bắt đầu từ `y = 4`, tọa độ `y` ngày càng lớn về độ lớn và sau 1.000 bước thành khoảng `7.59e79`. Ngược lại, sai số theo `x` được nhân với `1 - 2 * 0.55 = -0.1`, nên `x` nhanh chóng tiến đến `2`. Do đó điểm cuối trông khác hai lần chạy hội tụ: thuật toán dừng vì hết `max_steps`, không phải vì đã tìm thấy cực tiểu; `g(point)` cũng rất lớn và `converged=False`.

Ở ví dụ một biến, độ cong là `L = 2`, nên ngưỡng tương ứng là `2/L = 1`. Đó là lý do tốc độ học `1.1` trong notebook không hội tụ.

Biểu đồ trong notebook đo số bước thật với điểm đầu `[-4, 4]`, điều kiện gradient nhỏ hơn `1e-8`, và giới hạn 2.000 bước. Dấu `x` nghĩa là lần chạy chưa đạt điều kiện dừng trong giới hạn đó; nó không được tính là số bước hội tụ.
