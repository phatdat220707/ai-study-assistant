# AI Study Assistant

Ứng dụng RAG hỗ trợ tải tài liệu, hỏi đáp có trích nguồn, tóm tắt, tạo flashcard và quiz.

## Cài đặt trên Windows

```powershell
cd "D:\AI Study Assistant"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Mở `http://localhost:8501`. Ứng dụng chạy cục bộ không cần API key. Để có câu trả lời sinh bởi AI, điền `OPENAI_API_KEY` vào `.env`.

## Tính năng

- Đọc PDF, DOCX, TXT và Markdown.
- Chia đoạn, lập chỉ mục TF-IDF và truy xuất nguồn liên quan.
- Hỏi đáp kèm đoạn nguồn để kiểm chứng.
- Tóm tắt, flashcard và quiz.
- Chế độ OpenAI tùy chọn; chế độ cục bộ hoạt động ngay.

> PDF dạng ảnh scan cần OCR trước khi tải lên.
