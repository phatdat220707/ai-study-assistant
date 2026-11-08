from __future__ import annotations

import json
import os
import re
from collections import Counter

import numpy as np
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer


class StudyAssistant:
    def __init__(self) -> None:
        self.chunks: list[dict] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.has_api_key = bool(os.getenv("OPENAI_API_KEY"))
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if self.has_api_key else None
        self.model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    @property
    def ready(self) -> bool:
        return bool(self.chunks)

    @property
    def document_count(self) -> int:
        return len({chunk["source"] for chunk in self.chunks})

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @staticmethod
    def _chunk(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean:
            return []
        chunks, start = [], 0
        while start < len(clean):
            end = min(start + size, len(clean))
            if end < len(clean):
                boundary = clean.rfind(". ", start + size // 2, end)
                end = boundary + 1 if boundary > start else end
            chunks.append(clean[start:end].strip())
            if end == len(clean):
                break
            start = max(start + 1, end - overlap)
        return chunks

    def index_documents(self, documents: list[dict]) -> None:
        self.chunks = []
        for document in documents:
            for index, text in enumerate(self._chunk(document["text"]), 1):
                self.chunks.append({"source": document["source"], "chunk_id": index, "text": text})
        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=30000)
        self.matrix = self.vectorizer.fit_transform(chunk["text"] for chunk in self.chunks)

    def retrieve(self, query: str, limit: int = 5) -> list[dict]:
        if not self.ready or self.vectorizer is None:
            return []
        query_vector = self.vectorizer.transform([query])
        scores = (self.matrix @ query_vector.T).toarray().ravel()
        indices = np.argsort(scores)[::-1][:limit]
        return [{**self.chunks[i], "score": float(scores[i])} for i in indices if scores[i] > 0]

    def _generate(self, system: str, prompt: str) -> str:
        if not self.client:
            return ""
        response = self.client.responses.create(model=self.model, instructions=system, input=prompt)
        return response.output_text.strip()

    def answer(self, question: str) -> tuple[str, list[dict]]:
        sources = self.retrieve(question)
        if not sources:
            return "Mình không tìm thấy thông tin liên quan trong tài liệu đã tải.", []
        context = "\n\n".join(f"[{s['source']} — đoạn {s['chunk_id']}] {s['text']}" for s in sources)
        if self.client:
            answer = self._generate(
                "Bạn là trợ giảng chính xác. Chỉ dùng ngữ cảnh được cung cấp. Nếu thiếu dữ kiện, nói rõ. Trả lời bằng ngôn ngữ của câu hỏi và trích nguồn dạng [tên file — đoạn N].",
                f"NGỮ CẢNH:\n{context}\n\nCÂU HỎI: {question}",
            )
        else:
            answer = "**Thông tin liên quan nhất trong tài liệu:**\n\n" + "\n\n".join(
                f"- {s['text']} *[{s['source']} — đoạn {s['chunk_id']}]*" for s in sources[:3]
            )
        return answer, sources

    def _representative_chunks(self, limit: int = 10) -> list[dict]:
        if not self.ready:
            return []
        if self.matrix is None:
            return self.chunks[:limit]
        scores = np.asarray(self.matrix.sum(axis=1)).ravel()
        return [self.chunks[i] for i in np.argsort(scores)[::-1][:limit]]

    def summarize(self, focus: str = "") -> str:
        selected = self.retrieve(focus, 10) if focus.strip() else self._representative_chunks(10)
        context = "\n\n".join(item["text"] for item in selected)
        if self.client:
            return self._generate(
                "Tạo ghi chú học tập có cấu trúc, chính xác, gồm ý chính, thuật ngữ quan trọng và kết luận. Không thêm kiến thức ngoài ngữ cảnh.",
                f"Chủ đề tập trung: {focus or 'toàn bộ tài liệu'}\n\n{context}",
            )
        sentences = re.split(r"(?<=[.!?])\s+", context)
        words = re.findall(r"\w+", context.lower())
        common = {word for word, _ in Counter(words).most_common(25) if len(word) > 3}
        ranked = sorted(sentences, key=lambda sentence: sum(w in common for w in re.findall(r"\w+", sentence.lower())), reverse=True)
        return "## Tóm tắt\n\n" + "\n".join(f"- {sentence}" for sentence in ranked[:8] if sentence.strip())

    def flashcards(self, count: int) -> list[dict]:
        context = "\n\n".join(item["text"] for item in self._representative_chunks(12))
        if self.client:
            raw = self._generate(
                "Trả về JSON hợp lệ duy nhất, không markdown: một mảng object có khóa front và back. Nội dung phải dựa hoàn toàn trên tài liệu.",
                f"Tạo {count} flashcard từ:\n{context}",
            )
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                pass
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if len(s.split()) >= 8]
        return [{"front": f"Nêu ý chính của nội dung số {i + 1}.", "back": sentence} for i, sentence in enumerate(sentences[:count])]

    def quiz(self, count: int) -> list[dict]:
        context = "\n\n".join(item["text"] for item in self._representative_chunks(12))
        if self.client:
            raw = self._generate(
                "Trả về JSON hợp lệ duy nhất, không markdown: mảng object gồm question, options (4 chuỗi), answer (khớp chính xác một option), explanation. Dựa hoàn toàn trên tài liệu.",
                f"Tạo {count} câu trắc nghiệm từ:\n{context}",
            )
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                pass
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if 8 <= len(s.split()) <= 50]
        quiz = []
        for i, sentence in enumerate(sentences[:count]):
            options = [sentence, "Nội dung này không được đề cập trong tài liệu.", "Tất cả các đáp án đều sai.", "Không đủ thông tin để kết luận."]
            quiz.append({"question": f"Phát biểu nào phù hợp với tài liệu? (Câu {i + 1})", "options": options, "answer": sentence, "explanation": "Phát biểu này được trích từ nội dung đã tải."})
        return quiz

    def clear(self) -> None:
        self.chunks = []
        self.vectorizer = None
        self.matrix = None
