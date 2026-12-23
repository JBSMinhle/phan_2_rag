import os
import re
import faiss
import numpy as np
import requests
import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# --- Cấu hình trang Streamlit ---
st.set_page_config(
    page_title="RAG Tài Chính - Cổ Phiếu Việt Nam",
    page_icon="📈",
    layout="centered",
)

st.title("Hệ Thống Hỏi Đáp Tài Liệu Cổ Phiếu Việt Nam (RAG)")
st.caption("Retrieval-Augmented Generation | FAISS (Cosine Similarity) + BM25 Hybrid Search")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


# --- 1. Các hàm xử lý văn bản & Chunking theo từ ---
def chunk_text_by_words(text: str, chunk_size: int = 180, chunk_overlap: int = 40) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - chunk_overlap)
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def tokenize_vi(text: str) -> list[str]:
    """Tách từ đơn giản cho BM25 (giữ chữ, số và dấu gạch dưới)."""
    return re.findall(r"\w+", text.lower())


@st.cache_resource(show_spinner="Đang tải mô hình Embedding...")
def load_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def build_index(documents: list[dict], model_name: str, chunk_size: int, chunk_overlap: int):
    """Tạo FAISS IndexFlatIP (chuẩn hóa L2 = Cosine) và BM25 index từ danh sách file."""
    chunks_meta = []
    for doc in documents:
        chunks = chunk_text_by_words(doc["content"], chunk_size, chunk_overlap)
        for idx, c in enumerate(chunks):
            chunks_meta.append({
                "source": doc["name"],
                "chunk_id": idx + 1,
                "content": c,
            })

    if not chunks_meta:
        return None, None, []

    model = load_embedding_model(model_name)
    texts = [item["content"] for item in chunks_meta]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False).astype("float32")
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    tokenized_corpus = [tokenize_vi(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    return index, bm25, chunks_meta


# --- 2. Hàm truy xuất (Vector Only & Hybrid RRF) ---
def retrieve_chunks(
    query: str,
    index,
    bm25,
    chunks_meta: list[dict],
    model_name: str,
    top_k: int,
    min_score: float,
    mode: str,
) -> list[dict]:
    if index is None or not chunks_meta:
        return []

    model = load_embedding_model(model_name)
    q_vec = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_vec)

    # Tìm kiếm trên toàn bộ corpus để tính điểm & xếp hạng chính xác
    total_docs = len(chunks_meta)
    scores, indices = index.search(q_vec, total_docs)

    cosine_map = {int(idx): float(sc) for idx, sc in zip(indices[0], scores[0]) if idx != -1}

    if mode == "Vector Only (FAISS)":
        results = []
        for idx in indices[0]:
            if idx == -1:
                continue
            sc = cosine_map[int(idx)]
            if sc >= min_score:
                item = dict(chunks_meta[int(idx)])
                item["cosine_score"] = sc
                item["final_score"] = sc
                results.append(item)
            if len(results) >= top_k:
                break
        return results

    # Hybrid Search: FAISS + BM25 trộn bằng RRF (k = 60)
    faiss_rank = {int(idx): rank + 1 for rank, idx in enumerate(indices[0]) if idx != -1}

    bm25_scores = bm25.get_scores(tokenize_vi(query))
    bm25_sorted = np.argsort(bm25_scores)[::-1]
    bm25_rank = {int(idx): rank + 1 for rank, idx in enumerate(bm25_sorted)}

    rrf_k = 60
    rrf_scores = {}
    for idx in range(total_docs):
        r_faiss = faiss_rank.get(idx, total_docs + 1)
        r_bm25 = bm25_rank.get(idx, total_docs + 1)
        rrf_scores[idx] = (1.0 / (rrf_k + r_faiss)) + (1.0 / (rrf_k + r_bm25))

    sorted_hybrid = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    results = []
    for idx, rrf_sc in sorted_hybrid:
        cos_sc = cosine_map.get(idx, 0.0)
        bm25_sc = float(bm25_scores[idx])
        # Lọc ngưỡng: chỉ giữ các đoạn đạt ngưỡng Cosine tối thiểu
        if cos_sc >= min_score:
            item = dict(chunks_meta[idx])
            item["cosine_score"] = cos_sc
            item["bm25_score"] = bm25_sc
            item["final_score"] = rrf_sc
            results.append(item)
        if len(results) >= top_k:
            break
    return results


# --- 3. Tầng sinh câu trả lời (Offline Extractive & Optional LLM) ---
def generate_offline_answer(results: list[dict]) -> str:
    if not results:
        return "Không tìm thấy thông tin phù hợp trong kho tài liệu (điểm tương đồng thấp hơn ngưỡng cài đặt)."
    lines = ["**Kết quả trích xuất trực tiếp từ tài liệu (Chế độ Offline / Extractive RAG):**\n"]
    for i, res in enumerate(results, 1):
        lines.append(f"**{i}. Nguồn `{res['source']}` (Đoạn #{res['chunk_id']} | Cosine: {res['cosine_score']:.4f}):**")
        lines.append(f"> {res['content']}\n")
    return "\n".join(lines)


def generate_llm_answer(query: str, results: list[dict], llm_provider: str, api_key: str, ollama_model: str) -> str:
    if not results:
        return "Không tìm thấy thông tin trong tài liệu để trả lời câu hỏi này."

    context = "\n\n".join(
        [f"[Nguồn: {r['source']} - Đoạn {r['chunk_id']}]: {r['content']}" for r in results]
    )
    prompt = (
        "Bạn là trợ lý phân tích tài chính. CHỈ sử dụng thông tin trong phần Ngữ cảnh dưới đây để trả lời câu hỏi bằng tiếng Việt. "
        "Nếu ngữ cảnh không có thông tin, hãy trả lời đúng câu: 'Không tìm thấy thông tin trong tài liệu.'\n\n"
        f"Ngữ cảnh:\n{context}\n\n"
        f"Câu hỏi: {query}\n"
        "Trả lời (kèm tên file nguồn):"
    )

    if llm_provider == "Gemini API":
        if not api_key:
            return "⚠️ Vui lòng nhập Gemini API Key ở thanh bên (Sidebar) hoặc chuyển sang chế độ Offline."
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent?key={api_key.strip()}"
            res = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=30,
            )
            if res.status_code == 200:
                data = res.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]
            return f"❌ Lỗi Gemini API ({res.status_code}): {res.text}"
        except requests.Timeout:
            return "❌ Quá thời gian chờ (30s) khi gọi Gemini API. Vui lòng kiểm tra kết nối mạng."
        except Exception as e:
            return f"❌ Lỗi gọi Gemini API: {e}"

    if llm_provider == "Ollama (Cục bộ)":
        try:
            res = requests.post(
                "http://127.0.0.1:11434/api/generate",
                json={"model": ollama_model, "prompt": prompt, "stream": False},
                timeout=60,
            )
            if res.status_code == 200:
                return res.json().get("response", "")
            return f"❌ Lỗi Ollama HTTP {res.status_code}: {res.text}"
        except Exception as e:
            return f"❌ Không kết nối được Ollama ({e}). Hãy đảm bảo Ollama đang chạy."

    return generate_offline_answer(results)


# --- 4. Sidebar: Quản lý tài liệu & Tham số ---
with st.sidebar:
    st.header("1. Kho Tài Liệu (.txt UTF-8)")
    uploaded_files = st.file_uploader(
        "Tải thêm file .txt (tùy chọn)", type=["txt"], accept_multiple_files=True
    )

    # Đọc các file .txt mặc định trong thư mục data/
    docs = []
    if os.path.exists(DATA_DIR):
        for fname in sorted(os.listdir(DATA_DIR)):
            if fname.lower().endswith(".txt"):
                fpath = os.path.join(DATA_DIR, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    docs.append({"name": fname, "content": f.read()})

    # Gộp thêm file người dùng upload
    if uploaded_files:
        existing_names = {d["name"] for d in docs}
        for uf in uploaded_files:
            content = uf.getvalue().decode("utf-8", errors="ignore")
            if uf.name not in existing_names:
                docs.append({"name": uf.name, "content": content})

    if docs:
        st.success(f"Đã nạp {len(docs)} file .txt:")
        for d in docs:
            st.write(f"• `{d['name']}` ({len(d['content'].split())} từ)")
    else:
        st.warning("Chưa có file .txt nào trong thư mục `data/`.")

    st.markdown("---")
    st.header("2. Cấu Hình Truy Xuất")
    model_name = st.selectbox(
        "Mô hình Embedding",
        [
            "all-MiniLM-L6-v2",
            "paraphrase-multilingual-MiniLM-L12-v2",
            "keepitreal/vietnamese-sbert",
        ],
        index=0,
    )
    search_mode = st.radio(
        "Chế độ tìm kiếm",
        ["Vector Only (FAISS)", "Hybrid Search (FAISS + BM25)"],
        index=1,
    )
    top_k = st.slider("Số đoạn trích xuất (top_k)", 1, 10, 3)
    min_score = st.slider("Ngưỡng tương đồng tối thiểu (min_score)", 0.0, 1.0, 0.35, 0.05)

    with st.expander("Tham số Chunking (theo từ)"):
        chunk_size = st.number_input("chunk_size (từ)", min_value=50, max_value=300, value=180, step=10)
        chunk_overlap = st.number_input("chunk_overlap (từ)", min_value=0, max_value=100, value=40, step=10)

    st.markdown("---")
    st.header("3. Tầng Sinh Câu Trả Lời")
    llm_provider = st.selectbox(
        "Chế độ trả lời",
        ["Offline / Extractive RAG (Mặc định)", "Gemini API", "Ollama (Cục bộ)"],
        index=0,
    )
    api_key = ""
    ollama_model = "llama3.2:3b"
    if llm_provider == "Gemini API":
        api_key = st.text_input("Nhập Gemini API Key", type="password")
    elif llm_provider == "Ollama (Cục bộ)":
        ollama_model = st.text_input("Tên model Ollama", value="llama3.2:3b")


# --- 5. Xây dựng Index & Giao diện Chat ---
faiss_index, bm25_index, chunks_meta = build_index(docs, model_name, int(chunk_size), int(chunk_overlap))

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("Đặt câu hỏi về thị trường chứng khoán / cổ phiếu Việt Nam..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Đang truy xuất tài liệu..."):
            results = retrieve_chunks(
                query=query,
                index=faiss_index,
                bm25=bm25_index,
                chunks_meta=chunks_meta,
                model_name=model_name,
                top_k=top_k,
                min_score=min_score,
                mode=search_mode,
            )

            if llm_provider == "Offline / Extractive RAG (Mặc định)":
                answer = generate_offline_answer(results)
            else:
                answer = generate_llm_answer(query, results, llm_provider, api_key, ollama_model)

            st.markdown(answer)

            if results:
                st.markdown("---")
                st.markdown("**🔍 Chi tiết các đoạn nguồn (Source Chunks):**")
                for r in results:
                    cos_pct = round(r["cosine_score"] * 100, 2)
                    label = f"📄 {r['source']} (Đoạn #{r['chunk_id']}) — Cosine: {cos_pct}%"
                    if "bm25_score" in r:
                        label += f" | RRF: {r['final_score']:.4f}"
                    with st.expander(label):
                        st.write(r["content"])

            st.session_state.messages.append({"role": "assistant", "content": answer})

