from __future__ import annotations

import json
import os

import streamlit as st
from dotenv import load_dotenv

from src.document_processor import extract_documents, load_demo_documents
from src.rag_engine import StudyAssistant, StudyAssistantError, source_label

load_dotenv()
st.set_page_config(page_title="AI Study Assistant", page_icon="📚", layout="wide")


def init_state() -> None:
    if "assistant" not in st.session_state:
        st.session_state.assistant = StudyAssistant()
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("upload_version", 0)


def clear_quiz_result() -> None:
    for key in list(st.session_state):
        if key == "quiz_result" or key.startswith("q_"):
            del st.session_state[key]


def clear_generated_content() -> None:
    clear_quiz_result()
    for key in list(st.session_state):
        if key in {
            "summary",
            "summary_sources",
            "cards",
            "quiz",
            "summary_reference",
        }:
            del st.session_state[key]
    st.session_state.messages = []


def reset_session() -> None:
    version = st.session_state.get("upload_version", 0) + 1
    st.session_state.assistant.configure("")
    st.session_state.assistant.clear()
    st.session_state.clear()
    st.session_state.upload_version = version


def disconnect_api() -> None:
    st.session_state.assistant.configure("")
    st.session_state.api_key_input = ""
    clear_generated_content()


def show_sources(sources: list[dict], *, select_one: bool = False) -> None:
    if not sources:
        return
    with st.expander("Đối chiếu đoạn nguồn" if select_one else "Nguồn tham khảo"):
        if select_one:
            by_citation = {source["citation"]: source for source in sources}
            citation = st.selectbox(
                "Chọn mã trích dẫn trong ghi chú",
                list(by_citation),
                format_func=lambda code: source_label(by_citation[code]),
                key="summary_reference",
            )
            st.text(by_citation[citation]["text"])
        else:
            for source in sources:
                st.text(source_label(source))
                st.text(source["text"])


init_state()
assistant: StudyAssistant = st.session_state.assistant

st.title("📚 AI Study Assistant")
st.caption(
    "Biến tài liệu học tập thành câu trả lời, bản tóm tắt, flashcard và bài quiz."
)

with st.sidebar:
    st.header("Kết nối AI của bạn")
    with st.form("api_connection"):
        key = st.text_input("OpenAI API key", type="password", key="api_key_input")
        model = st.text_input("Model", value=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
        connect = st.form_submit_button("Áp dụng cho phiên này")
    if connect:
        try:
            assistant.configure(key, model)
            clear_generated_content()
            st.success(
                "Đã áp dụng cấu hình. Kết nối được kiểm tra khi bạn tạo nội dung."
            )
        except StudyAssistantError as exc:
            st.error(str(exc))
    st.caption(
        "Key được gửi tới máy chủ ứng dụng và dùng cho yêu cầu OpenAI trong phiên này; ứng dụng không lưu key xuống file. Chi phí API thuộc tài khoản của bạn."
    )
    if assistant.has_api_key:
        st.button("Ngắt kết nối AI", on_click=disconnect_api)
    st.divider()
    st.header("Kho tài liệu")
    st.caption(
        "Tối đa 5 file, tổng 10 MB và 60.000 ký tự văn bản. PDF scan cần OCR trước."
    )
    files = st.file_uploader(
        "Tải PDF, DOCX, TXT hoặc Markdown",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        key=f"uploads_{st.session_state.upload_version}",
    )
    if st.button(
        "Xử lý tài liệu", type="primary", use_container_width=True, disabled=not files
    ):
        with st.spinner("Đang đọc và lập chỉ mục…"):
            documents, errors = extract_documents(files or [])

            if documents and not errors:
                try:
                    assistant.index_documents(documents)
                    clear_generated_content()
                    st.success(
                        f"Đã lập chỉ mục {len(documents)} tài liệu "
                        f"({assistant.chunk_count} đoạn)."
                    )
                except StudyAssistantError as exc:
                    st.error(str(exc))

            if errors:
                if assistant.ready:
                    st.warning(
                        "Bộ tài liệu mới chưa được áp dụng. "
                        "Tài liệu đang dùng được giữ nguyên."
                    )

                else:
                    st.warning(
                        "Chưa có tài liệu nào được xử lý. "
                        "Hãy sửa các lỗi bên dưới rồi thử lại."
                    )

            for error in errors:
                st.error(error)


if not assistant.ready:
    st.write("Bắt đầu với hai tài liệu mẫu về phương pháp học, hoặc tải tài liệu của bạn ở thanh bên.")
if st.button(
    "Dùng thử với tài liệu mẫu",
    type="secondary" if assistant.ready else "primary",
    help="Thay bộ tài liệu đang dùng bằng một PDF nhiều trang và một tệp Markdown mẫu.",
):
    try:
        documents, errors = load_demo_documents()
        if errors:
            raise StudyAssistantError("Không đọc được tài liệu mẫu. Hãy kiểm tra thư mục demo.")
        assistant.index_documents(documents)
        clear_generated_content()
        st.success("Đã nạp tài liệu mẫu. Bấm Tạo bản tóm tắt để xem ghi chú có trích dẫn.")
    except (OSError, StudyAssistantError):
        st.error("Không nạp được tài liệu mẫu. Hãy kiểm tra thư mục demo hoặc tải tài liệu của bạn.")

with st.sidebar:
    st.metric("Tài liệu", assistant.document_count)
    st.metric("Đoạn văn", assistant.chunk_count)
    mode = "OpenAI" if assistant.has_api_key else "Cục bộ (không cần API key)"
    st.caption(f"Chế độ: {mode}")
    st.button("Xóa phiên học", use_container_width=True, on_click=reset_session)

tab_summary, tab_chat, tab_cards, tab_quiz = st.tabs(
    ["📝 Tóm tắt", "💬 Hỏi đáp", "🃏 Flashcards", "✅ Quiz"]
)

with tab_chat:
    if not assistant.ready:
        st.info("Hãy tải ít nhất một tài liệu để bắt đầu.")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])
    if question := st.chat_input(
        "Hỏi điều gì đó trong tài liệu…", disabled=not assistant.ready
    ):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Đang tìm trong tài liệu…"):
                try:
                    answer, sources = assistant.answer(question)
                except StudyAssistantError as exc:
                    answer, sources = str(exc), []
            st.markdown(answer)
            show_sources(sources)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

with tab_summary:
    st.subheader("Tạo ghi chú tóm tắt")
    if not assistant.ready:
        st.info("Nạp tài liệu mẫu hoặc xử lý tệp tải lên để tạo ghi chú.")
    st.caption(
        "Ghi chú cục bộ chọn các câu ôn tập từ tài liệu. Khi kết nối AI, yêu cầu tạo nội dung sẽ gửi đoạn văn liên quan tới OpenAI."
    )
    focus = st.text_input(
        "Chủ đề cần tập trung (không bắt buộc)",
        placeholder="Ví dụ với tài liệu mẫu: retrieval practice",
    )
    if st.button("Tạo bản tóm tắt", disabled=not assistant.ready):
        with st.spinner("Đang tổng hợp…"):
            try:
                summary, sources = assistant.study_notes(focus)
                st.session_state.summary = summary
                st.session_state.summary_sources = sources
                st.session_state.pop("summary_reference", None)
            except StudyAssistantError as exc:
                st.error(str(exc))
                if st.session_state.get("summary"):
                    st.caption("Ghi chú đã tạo trước đó vẫn hiển thị bên dưới.")
    if summary := st.session_state.get("summary"):
        st.markdown(summary)
        sources = st.session_state.get("summary_sources", [])
        show_sources(sources, select_one=True)
        download = summary
        if sources:
            references = "\n".join(f"- {source_label(source)}" for source in sources)
            download += f"\n\n## Đoạn nguồn\n\n{references}\n"
        st.download_button("Tải ghi chú", download, "study-summary.md", "text/markdown")

with tab_cards:
    st.subheader("Flashcards ôn tập")
    card_count = st.slider("Số thẻ", 3, 15, 6)
    if st.button("Tạo flashcards", disabled=not assistant.ready):
        with st.spinner("Đang tạo thẻ…"):
            st.session_state.pop("cards", None)
            try:
                cards = assistant.flashcards(card_count)
                if (
                    not isinstance(cards, list)
                    or not cards
                    or not all(
                        isinstance(card, dict)
                        and all(
                            isinstance(card.get(k), str) and card[k].strip()
                            for k in ("front", "back")
                        )
                        for card in cards
                    )
                ):
                    raise StudyAssistantError(
                        "AI trả về flashcards không đúng cấu trúc. Hãy thử lại."
                    )
                st.session_state.cards = cards[:card_count]
            except StudyAssistantError as exc:
                st.error(str(exc))
    cards = st.session_state.get("cards", [])
    for index, card in enumerate(cards, 1):
        with st.expander(f"{index}. {card['front']}"):
            st.write(card["back"])
    if cards:
        st.download_button(
            "Tải JSON",
            json.dumps(cards, ensure_ascii=False, indent=2),
            "flashcards.json",
            "application/json",
        )

with tab_quiz:
    st.subheader("Bài kiểm tra nhanh")
    quiz_count = st.slider("Số câu", 3, 10, 5)
    if st.button("Tạo quiz", disabled=not assistant.ready):
        with st.spinner("Đang soạn câu hỏi…"):
            try:
                quiz = assistant.quiz(quiz_count)
                if not quiz:
                    raise StudyAssistantError("Chưa có đủ câu văn để tạo quiz. Hãy thử tài liệu dài hơn.")
                if (
                    not isinstance(quiz, list)
                    or not quiz
                    or not all(
                        isinstance(item, dict)
                        and isinstance(item.get("question"), str)
                        and isinstance(item.get("options"), list)
                        and len(item["options"]) == 4
                        and all(isinstance(option, str) for option in item["options"])
                        and len(set(item["options"])) == 4
                        and item.get("answer") in item["options"]
                        and isinstance(item.get("explanation"), str)
                        for item in quiz
                    )
                ):
                    raise StudyAssistantError(
                        "AI trả về quiz không đúng cấu trúc. Hãy thử lại."
                    )
                clear_quiz_result()
                st.session_state.quiz = quiz[:quiz_count]
                if len(quiz) < quiz_count:
                    st.info(f"Đã tạo {len(quiz)} câu từ nội dung hiện có.")
            except StudyAssistantError as exc:
                st.error(str(exc))
    quiz = st.session_state.get("quiz", [])
    if quiz:
        result = st.session_state.get("quiz_result")
        if result is None:
            with st.form("quiz_form"):
                answers = [
                    st.radio(
                        f"{index + 1}. {item['question']}",
                        item["options"],
                        key=f"q_{index}",
                        index=None,
                    )
                    for index, item in enumerate(quiz)
                ]
                submitted = st.form_submit_button("Chấm điểm")
            if submitted:
                if any(answer is None for answer in answers):
                    st.warning("Hãy chọn đáp án cho tất cả các câu trước khi chấm.")
                else:
                    score = sum(answer == item["answer"] for answer, item in zip(answers, quiz))
                    st.session_state.quiz_result = {"answers": answers, "score": score}
                    st.rerun()
        else:
            st.success(f"Kết quả: {result['score']}/{len(quiz)}")
            for index, (answer, item) in enumerate(zip(result["answers"], quiz), 1):
                status = "Đúng" if answer == item["answer"] else "Sai"
                with st.expander(f"Câu {index} · {status}"):
                    st.write(item["question"])
                    st.text(f"Bạn chọn: {answer}\nĐáp án đúng: {item['answer']}\n\n{item['explanation']}")
            st.button("Làm lại quiz", on_click=clear_quiz_result)

st.divider()
st.caption(
    "Tài liệu và kết nối AI thuộc phiên đang mở, không phải kho lưu trữ lâu dài. Xóa phiên học để bỏ tài liệu, kết quả và key khỏi trạng thái phiên. Nội dung AI cần được đối chiếu với nguồn."
)
