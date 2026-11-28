# AI Study Assistant

Ứng dụng Python và Streamlit để tạo ghi chú ôn tập, hỏi đáp theo tài liệu, tạo flashcard và làm quiz. `scikit-learn` lập chỉ mục và truy xuất đoạn văn bằng TF-IDF. Ứng dụng có chế độ cục bộ và hỗ trợ OpenAI Responses API khi người dùng kết nối bằng key riêng.

**Portfolio overview** · A Streamlit study app with a built-in, API-key-free demo, source-linked study notes, page-level PDF citations, and quizzes that retain grades and explanations during the session.

## Cài đặt trên Windows

Chạy từ thư mục chứa `app.py` với Python 3.10 trở lên. Nếu đã có `.venv`, có thể bỏ qua dòng tạo môi trường.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Thử demo trong hai phút

1. Mở [Streamlit cục bộ](http://localhost:8501) và chọn **Dùng thử với tài liệu mẫu**. Ứng dụng nạp một PDF ba trang và một tệp Markdown về phương pháp học, không cần API key.
2. Trong **Tóm tắt**, nhập `distributes` vào ô chủ đề và chọn **Tạo bản tóm tắt**. Mở **Đối chiếu đoạn nguồn** và chọn `[T1.2]` để đọc đoạn về spaced practice ở trang 2 của PDF. Xóa chủ đề và tạo lại để xem ghi chú từ cả hai tài liệu. **Tải ghi chú** xuất Markdown kèm danh sách mã nguồn và vị trí.
3. Trong **Quiz**, chọn **Tạo quiz**, trả lời từng câu rồi bấm **Chấm điểm**. Mở mỗi câu để xem lựa chọn của mình, đáp án đúng và đoạn giải thích. Điểm vẫn hiển thị khi tạo một ghi chú khác. **Làm lại quiz** bắt đầu lượt mới trên cùng bộ câu hỏi.
4. Để dùng tài liệu riêng, tải lên ở thanh bên rồi chọn **Xử lý tài liệu**. Trong **Hỏi đáp**, có thể thử từ khóa `distributes` với tài liệu mẫu để xem đoạn liên quan.

## Tài liệu và trích dẫn

- Hỗ trợ PDF có lớp văn bản, DOCX, TXT và Markdown. Giới hạn mỗi lần xử lý là 5 tệp, tổng 10 MB và 60.000 ký tự. PDF dạng ảnh cần OCR trước khi tải lên.
- Mã `[T2.1]` chỉ tài liệu thứ hai và đoạn thứ nhất trong bộ đang dùng. Hai tệp cùng tên có mã tài liệu riêng. Số trang PDF tính từ trang đầu của tệp, kể cả khi có trang trống.
- Khi bỏ trống chủ đề, chế độ cục bộ chọn tối đa tám câu từ toàn bộ các đoạn đã lập chỉ mục. Chế độ AI nhận toàn bộ ngữ cảnh nếu vừa giới hạn. Khi nhập chủ đề, cả hai chế độ dùng tối đa 10 đoạn khớp từ khóa theo TF-IDF.
- Quiz cục bộ điền từ còn thiếu trong câu gốc và xáo trộn các lựa chọn. Tài liệu ngắn có thể cho ít câu hơn số lượng yêu cầu.

## OpenAI và dữ liệu phiên

Để tạo nội dung bằng AI, nhập key riêng ở thanh bên rồi chọn **Áp dụng cho phiên này**. Kết nối được kiểm tra khi tạo nội dung. Có thể sao chép `.env.example` thành `.env` để đổi model mặc định. Ứng dụng chỉ dùng key được nhập cho từng phiên.

Key và tài liệu tải lên nằm trong bộ nhớ phiên. Khi yêu cầu tạo nội dung bằng AI, ứng dụng gửi văn bản cần thiết tới OpenAI và chi phí API thuộc tài khoản của người nhập key. Yêu cầu Responses dùng `store=False`. Chính sách lưu giữ của nhà cung cấp vẫn áp dụng. Đối chiếu nội dung AI với đoạn nguồn trước khi sử dụng.

Chọn **Ngắt kết nối AI** để bỏ key và kết quả đã tạo. Chọn **Xóa phiên học** để xóa bộ tài liệu, kết quả và cấu hình phiên.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Bộ test bao gồm luồng demo qua Streamlit AppTest, trích dẫn PDF có trang trống, tệp tải lên trùng tên, xáo trộn lựa chọn và lưu điểm quiz qua lần chạy lại. Các phản hồi OpenAI được giả lập. Bản này được kiểm thử cục bộ và chưa xác minh triển khai công khai.
