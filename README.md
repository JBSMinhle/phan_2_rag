# Hệ Thống Hỏi Đáp Tài Liệu Tài Chính Cổ Phiếu Việt Nam (RAG)

Ứng dụng web xây dựng bằng **Streamlit** thực hiện quy trình **Retrieval-Augmented Generation (RAG)** trên kho tài liệu thuần văn bản (`.txt`, mã hóa UTF-8) về chủ đề thị trường chứng khoán và cổ phiếu Việt Nam.

---

## 1. Cấu trúc thư mục

```
phan_2_rag/
├── data/
│   ├── 01_thi_truong.txt   # Tổng quan HOSE, HNX, UPCoM, VN30, biên độ, giờ giao dịch
│   ├── 02_quy_dinh.txt     # Quy định công bố thông tin theo Thông tư 96/2020/TT-BTC
│   ├── 03_FPT.txt          # Phân tích cổ phiếu FPT & kết quả kinh doanh 2025-2026
│   ├── 04_chi_so.txt       # Hướng dẫn đọc chỉ số EPS, P/E, P/B, ROE, cổ tức
│   └── 05_MBB.txt          # Phân tích cổ phiếu MB Bank (MBB) năm 2026
├── rag_app.py              # Mã nguồn chính của ứng dụng Streamlit
├── requirements.txt        # Danh sách thư viện Python cần thiết
└── README.md               # Tài liệu hướng dẫn cài đặt và sử dụng
```

---

## 2. Yêu cầu hệ thống
- **Python**: Phiên bản `3.10` đến `3.12`.
- **Phần cứng**: Chạy ổn định trên CPU máy tính phổ thông (không yêu cầu GPU).
- **Mạng**: Chỉ cần kết nối Internet ở lần chạy đầu tiên để tải mô hình Embedding (~90 MB) về bộ nhớ đệm của máy, hoặc khi sử dụng tùy chọn Gemini API.

---

## 3. Hướng dẫn cài đặt và chạy 

### Bước 1: Mở Terminal / PowerShell tại thư mục dự án
Di chuyển vào thư mục `phan_2_rag`

### Bước 2: (Khuyên dùng) Tạo và kích hoạt môi trường ảo
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Bước 3: Cài đặt các thư viện cần thiết
```powershell
pip install -r requirements.txt
```

### Bước 4: Khởi chạy ứng dụng Streamlit
```powershell
streamlit run rag_app.py --server.fileWatcherType none
```
*(Cờ `--server.fileWatcherType none` giúp tắt cảnh báo quét thư mục thư viện của Streamlit trên terminal).*

Sau khi chạy lệnh, trình duyệt sẽ tự động mở địa chỉ **`http://localhost:8501`**.

---

## 4. Hướng dẫn sử dụng trên giao diện

1. **Kho tài liệu (Sidebar mục 1)**:
   - Hệ thống tự động nạp sẵn toàn bộ các tệp `.txt` trong thư mục `data/`.
   - Có thể tải thêm tệp `.txt` (UTF-8) từ máy tính bằng nút **Browse files**.
2. **Cấu hình truy xuất (Sidebar mục 2)**:
   - **Mô hình Embedding**: Mặc định `all-MiniLM-L6-v2` (384 chiều); có thể chuyển sang `paraphrase-multilingual-MiniLM-L12-v2` (384 chiều, đa ngôn ngữ) để đối chiếu hiệu quả trên tiếng Việt.
   - **Chế độ tìm kiếm**: Chọn giữa **Vector Only (FAISS)** (thuần ngữ nghĩa) hoặc **Hybrid Search (FAISS + BM25)** (kết hợp ngữ nghĩa + từ khóa qua công thức RRF, $k=60$).
   - **Tham số**: Mặc định `top_k = 3`, `min_score = 0.35`, `chunk_size = 180` từ, `chunk_overlap = 40` từ.
3. **Tầng sinh câu trả lời (Sidebar mục 3)**:
   - **Offline / Extractive RAG (Mặc định)**: Không cần API key, chạy 100% offline, trích xuất trực tiếp Top-k đoạn văn bản phù hợp nhất kèm tên tệp nguồn và điểm Cosine Similarity.
   - **Gemini API (Tùy chọn)**: Nhập Gemini API Key vào ô mật khẩu trên sidebar để AI tổng hợp câu trả lời tự nhiên dựa trên ngữ cảnh trích xuất.
   - **Ollama (Cục bộ)**: Kết nối mô hình LLM chạy cục bộ qua Ollama (`http://127.0.0.1:11434`).

---

