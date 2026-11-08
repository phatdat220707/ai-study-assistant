from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.document_processor import extract_documents
from src.rag_engine import StudyAssistant


load_dotenv()
st.set_page_config(page_title="AI Study Assistant", page_icon="📚", layout="wide")


def init_state() -> None:
    st.session_state.setdefault("assistant", StudyAssistant())
    st.session_state.setdefault("messages", [])


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Nguồn tham khảo"):
        for source in sources:
            st.markdown(f"**{source['source']} — đoạn {source['chunk_id']}**")
            st.caption(source["text"][:500] + ("…" if len(source["text"]) > 500 else ""))


init_state()
assistant: StudyAssistant = st.session_state.assistant

st.title("📚 AI Study Assistant")
st.caption("Biến tài liệu học tập thành câu trả lời, bản tóm tắt, flashcard và bài quiz.")

with st.sidebar:
    st.header("Kho tài liệu")
    files = st.file_uploader(
        "Tải PDF, DOCX, TXT hoặc Markdown",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("Xử lý tài liệu", type="primary", use_container_width=True, disabled=not files):
        with st.spinner("Đang đọc và lập chỉ mục…"):
            documents, errors = extract_documents(files or [])
            if documents:
                assistant.index_documents(documents)
                st.success(f"Đã lập chỉ mục {len(documents)} tài liệu ({assistant.chunk_count} đoạn).")
            for error in errors:
                st.error(error)

    st.metric("Tài liệu", assistant.document_count)
    st.metric("Đoạn văn", assistant.chunk_count)
    mode = "OpenAI" if assistant.has_api_key else "Cục bộ (không cần API key)"
    st.caption(f"Chế độ: {mode}")
    if st.button("Xóa phiên học", use_container_width=True):
        assistant.clear()
        st.session_state.messages = []
        st.rerun()

tab_chat, tab_summary, tab_cards, tab_quiz = st.tabs(
    ["💬 Hỏi đáp", "📝 Tóm tắt", "🃏 Flashcards", "✅ Quiz"]
)

with tab_chat:
    if not assistant.ready:
        st.info("Hãy tải ít nhất một tài liệu để bắt đầu.")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])
    if question := st.chat_input("Hỏi điều gì đó trong tài liệu…", disabled=not assistant.ready):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Đang tìm trong tài liệu…"):
                answer, sources = assistant.answer(question)
            st.markdown(answer)
            show_sources(sources)
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

with tab_summary:
    st.subheader("Tạo ghi chú tóm tắt")
    focus = st.text_input("Chủ đề cần tập trung (không bắt buộc)", placeholder="Ví dụ: các khái niệm chính")
    if st.button("Tạo bản tóm tắt", disabled=not assistant.ready):
        with st.spinner("Đang tổng hợp…"):
            st.session_state.summary = assistant.summarize(focus)
    if summary := st.session_state.get("summary"):
        st.markdown(summary)
        st.download_button("Tải ghi chú", summary, "study-summary.md", "text/markdown")

with tab_cards:
    st.subheader("Flashcards ôn tập")
    card_count = st.slider("Số thẻ", 3, 15, 6)
    if st.button("Tạo flashcards", disabled=not assistant.ready):
        with st.spinner("Đang tạo thẻ…"):
            st.session_state.cards = assistant.flashcards(card_count)
    cards = st.session_state.get("cards", [])
    for index, card in enumerate(cards, 1):
        with st.expander(f"{index}. {card['front']}"):
            st.write(card["back"])
    if cards:
        st.download_button("Tải JSON", json.dumps(cards, ensure_ascii=False, indent=2), "flashcards.json", "application/json")

with tab_quiz:
    st.subheader("Bài kiểm tra nhanh")
    quiz_count = st.slider("Số câu", 3, 10, 5)
    if st.button("Tạo quiz", disabled=not assistant.ready):
        with st.spinner("Đang soạn câu hỏi…"):
            st.session_state.quiz = assistant.quiz(quiz_count)
            st.session_state.quiz_submitted = False
    quiz = st.session_state.get("quiz", [])
    if quiz:
        with st.form("quiz_form"):
            answers = []
            for index, item in enumerate(quiz):
                answers.append(st.radio(f"{index + 1}. {item['question']}", item["options"], key=f"q_{index}", index=None))
            submitted = st.form_submit_button("Chấm điểm")
        if submitted:
            score = sum(answer == item["answer"] for answer, item in zip(answers, quiz))
            st.success(f"Kết quả: {score}/{len(quiz)}")
            for index, (answer, item) in enumerate(zip(answers, quiz), 1):
                icon = "✅" if answer == item["answer"] else "❌"
                st.markdown(f"{icon} **Câu {index}:** {item['answer']} — {item['explanation']}")

st.divider()
st.caption("Dữ liệu tài liệu chỉ được giữ trong phiên đang chạy. Câu trả lời AI có thể sai — hãy đối chiếu nguồn trích dẫn.")
