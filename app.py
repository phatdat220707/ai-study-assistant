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
    with st.expander("Inspect a source passage" if select_one else "Sources"):
        if select_one:
            by_citation = {source["citation"]: source for source in sources}
            citation = st.selectbox(
                "Select a citation",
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
    "Turn your documents into source-linked notes, answers, flashcards, and quizzes."
)

with st.sidebar:
    st.header("Connect OpenAI")
    with st.form("api_connection"):
        key = st.text_input("OpenAI API key", type="password", key="api_key_input")
        model = st.text_input("Model", value=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
        connect = st.form_submit_button("Apply for this session")
    if connect:
        try:
            assistant.configure(key, model)
            clear_generated_content()
            st.success(
                "Settings saved for this session. The connection is checked when you generate content."
            )
        except StudyAssistantError as exc:
            st.error(str(exc))
    st.caption(
        "Your key is sent to the app server and used for OpenAI requests in this session. It is held in memory. Your OpenAI account is billed for usage."
    )
    if assistant.has_api_key:
        st.button("Disconnect OpenAI", on_click=disconnect_api)
    st.divider()
    st.header("Documents")
    st.caption(
        "Up to 5 files, 10 MB and 60,000 characters in total. Scanned PDFs require OCR."
    )
    files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or Markdown",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        key=f"uploads_{st.session_state.upload_version}",
    )
    if st.button(
        "Process documents", type="primary", use_container_width=True, disabled=not files
    ):
        with st.spinner("Reading and indexing documents…"):
            documents, errors = extract_documents(files or [])

            if documents and not errors:
                try:
                    assistant.index_documents(documents)
                    clear_generated_content()
                    st.success(
                        f"Indexed {len(documents)} document(s) "
                        f"({assistant.chunk_count} passages)."
                    )
                except StudyAssistantError as exc:
                    st.error(str(exc))

            if errors:
                if assistant.ready:
                    st.warning(
                        "Could not replace the document set. "
                        "Your existing documents are still available."
                    )

                else:
                    st.warning(
                        "No documents were processed. "
                        "Resolve the errors below and try again."
                    )

            for error in errors:
                st.error(error)


if not assistant.ready:
    st.write("Try the sample study materials or upload your own documents in the sidebar.")
if st.button(
    "Load sample documents",
    type="secondary" if assistant.ready else "primary",
    help="Replace the current document set with a sample PDF and Markdown file.",
):
    try:
        documents, errors = load_demo_documents()
        if errors:
            raise StudyAssistantError("Could not read the sample documents. Check the demo directory.")
        assistant.index_documents(documents)
        clear_generated_content()
        st.success("Sample documents loaded. Select Generate notes to see notes with citations.")
    except (OSError, StudyAssistantError):
        st.error("Could not load the sample documents. Check the demo directory or upload your own files.")

with st.sidebar:
    st.metric("Documents", assistant.document_count)
    st.metric("Passages", assistant.chunk_count)
    mode = "OpenAI" if assistant.has_api_key else "Local (no API key required)"
    st.caption(f"Mode: {mode}")
    st.button("Reset session", use_container_width=True, on_click=reset_session)

tab_summary, tab_chat, tab_cards, tab_quiz = st.tabs(
    ["📝 Study notes", "💬 Q&A", "🃏 Flashcards", "✅ Quiz"]
)

with tab_chat:
    if not assistant.ready:
        st.info("Load at least one document to begin.")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])
    if question := st.chat_input(
        "Ask a question about your documents…", disabled=not assistant.ready
    ):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching your documents…"):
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
    st.subheader("Generate study notes")
    if not assistant.ready:
        st.info("Load the sample documents or process an upload to generate notes.")
    st.caption(
        "Local notes extract sentences from your documents. Connecting OpenAI sends relevant text to OpenAI when you generate content."
    )
    focus = st.text_input(
        "Focus topic (optional)",
        placeholder="Sample topic: retrieval practice",
    )
    if st.button("Generate notes", disabled=not assistant.ready):
        with st.spinner("Generating notes…"):
            try:
                summary, sources = assistant.study_notes(focus)
                st.session_state.summary = summary
                st.session_state.summary_sources = sources
                st.session_state.pop("summary_reference", None)
            except StudyAssistantError as exc:
                st.error(str(exc))
                if st.session_state.get("summary"):
                    st.caption("Your previous notes are shown below.")
    if summary := st.session_state.get("summary"):
        st.markdown(summary)
        sources = st.session_state.get("summary_sources", [])
        show_sources(sources, select_one=True)
        download = summary
        if sources:
            references = "\n".join(f"- {source_label(source)}" for source in sources)
            download += f"\n\n## Source passages\n\n{references}\n"
        st.download_button("Download notes", download, "study-summary.md", "text/markdown")

with tab_cards:
    st.subheader("Study flashcards")
    card_count = st.slider("Number of cards", 3, 15, 6)
    if st.button("Generate flashcards", disabled=not assistant.ready):
        with st.spinner("Generating flashcards…"):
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
                        "OpenAI returned an invalid flashcard format. Try again."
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
            "Download JSON",
            json.dumps(cards, ensure_ascii=False, indent=2),
            "flashcards.json",
            "application/json",
        )

with tab_quiz:
    st.subheader("Practice quiz")
    quiz_count = st.slider("Number of questions", 3, 10, 5)
    if st.button("Generate quiz", disabled=not assistant.ready):
        with st.spinner("Generating questions…"):
            try:
                quiz = assistant.quiz(quiz_count)
                if not quiz:
                    raise StudyAssistantError("There is too little text to generate a quiz. Try a longer document.")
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
                        "OpenAI returned an invalid quiz format. Try again."
                    )
                clear_quiz_result()
                st.session_state.quiz = quiz[:quiz_count]
                if len(quiz) < quiz_count:
                    st.info(f"Generated {len(quiz)} questions from the available text.")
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
                submitted = st.form_submit_button("Grade quiz")
            if submitted:
                if any(answer is None for answer in answers):
                    st.warning("Answer every question before grading the quiz.")
                else:
                    score = sum(answer == item["answer"] for answer, item in zip(answers, quiz))
                    st.session_state.quiz_result = {"answers": answers, "score": score}
                    st.rerun()
        else:
            st.success(f"Score: {result['score']}/{len(quiz)}")
            for index, (answer, item) in enumerate(zip(result["answers"], quiz), 1):
                status = "Correct" if answer == item["answer"] else "Incorrect"
                with st.expander(f"Question {index} · {status}"):
                    st.write(item["question"])
                    st.text(f"Your answer: {answer}\nCorrect answer: {item['answer']}\n\n{item['explanation']}")
            st.button("Retake quiz", on_click=clear_quiz_result)

st.divider()
st.caption(
    "Documents and OpenAI settings are held in session memory. Reset session clears documents, results, and your key. Verify AI-generated content against the source."
)
