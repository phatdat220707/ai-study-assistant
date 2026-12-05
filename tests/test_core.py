import os
import re
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import AuthenticationError
from pypdf import PdfReader, PdfWriter

from src.document_processor import extract_documents, load_demo_documents
from src.rag_engine import StudyAssistant, StudyAssistantError


class Upload(BytesIO):
    def __init__(self, name, text):
        super().__init__(text.encode("utf-8"))
        self.name = name


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.assistant = StudyAssistant()
        self.documents = [{"source": "lesson.txt", "text": "Weighted averages multiply each grade by its credits. Missing grades are excluded."}]

    def test_no_shared_server_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "not-a-real-server-key"}):
            self.assertFalse(StudyAssistant().has_api_key)

    def test_instances_do_not_share_documents(self):
        self.assistant.index_documents(self.documents)
        self.assertFalse(StudyAssistant().ready)

    def test_empty_vocabulary_is_safe(self):
        with self.assertRaises(StudyAssistantError):
            self.assistant.index_documents([{"source": "bad.txt", "text": "!!! ???"}])
        self.assertFalse(self.assistant.ready)
        self.assertEqual(self.assistant.retrieve("anything"), [])

    def test_failed_replacement_preserves_previous_index(self):
        self.assistant.index_documents(self.documents)
        with self.assertRaises(StudyAssistantError):
            self.assistant.index_documents([{"source": "bad.txt", "text": "!!!"}])
        self.assertEqual(self.assistant.retrieve("weighted")[0]["source"], "lesson.txt")

    def test_summary_requires_documents(self):
        with self.assertRaises(StudyAssistantError):
            self.assistant.summarize()

    def test_unmatched_focus_is_not_a_fake_summary(self):
        self.assistant.index_documents(self.documents)
        with self.assertRaises(StudyAssistantError):
            self.assistant.summarize("photosynthesis")

    def test_summary_covers_all_chunks_and_disables_response_storage(self):
        text = "Each completed course contributes credits to a weighted average. " * 250
        text += "Final section: verify this content is also included in the notes."
        self.assistant.index_documents([{"source": "lesson.txt", "text": text}])
        self.assertGreater(self.assistant.chunk_count, 10)
        self.assistant.client = Mock()
        self.assistant.client.responses.create.return_value = SimpleNamespace(status="completed", output_text="Study notes [T1.1]")
        self.assertEqual(self.assistant.summarize(), "Study notes [T1.1]")
        arguments = self.assistant.client.responses.create.call_args.kwargs
        self.assertFalse(arguments["store"])
        self.assertEqual(arguments["max_output_tokens"], 2500)
        for chunk in self.assistant.chunks:
            self.assertIn(chunk["text"], arguments["input"])
            self.assertIn("lesson.txt - passage", arguments["input"])
        self.assertIn("Final section: verify this content", arguments["input"])

    def test_explicit_keys_belong_to_separate_instances(self):
        first = StudyAssistant(api_key="test-key-user-one")
        second = StudyAssistant(api_key="test-key-user-two")
        try:
            self.assertEqual(first.client.api_key, "test-key-user-one")
            self.assertEqual(second.client.api_key, "test-key-user-two")
            first.configure("")
            self.assertIsNone(first.client)
            self.assertTrue(second.has_api_key)
        finally:
            first.configure("")
            second.configure("")

    def test_authentication_error_does_not_leak_provider_message(self):
        self.assistant.index_documents(self.documents)
        self.assistant.client = Mock()
        response = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
        self.assistant.client.responses.create.side_effect = AuthenticationError("SECRET_PROVIDER_MESSAGE", response=response, body={})
        with self.assertRaises(StudyAssistantError) as caught:
            self.assistant.summarize()
        self.assertNotIn("SECRET_PROVIDER_MESSAGE", str(caught.exception))

    def test_incomplete_response_is_not_presented_as_complete(self):
        self.assistant.index_documents(self.documents)
        self.assistant.client = Mock()
        self.assistant.client.responses.create.return_value = SimpleNamespace(status="incomplete", output_text="partial")
        with self.assertRaises(StudyAssistantError):
            self.assistant.summarize()

    def test_upload_limits(self):
        documents, errors = extract_documents([Upload(f"{i}.txt", "sample") for i in range(6)])
        self.assertEqual(documents, [])
        self.assertTrue(errors)

    def test_plain_text_and_empty_file(self):
        documents, errors = extract_documents([Upload("lesson.txt", "Weighted average"), Upload("empty.txt", "")])
        self.assertEqual(len(documents), 1)
        self.assertEqual(len(errors), 1)

    def test_total_text_limit(self):
        documents, errors = extract_documents([Upload("large.txt", "text " * 15000)])
        self.assertEqual(documents, [])
        self.assertTrue(errors)

    def test_pdf_pages_and_same_name_are_distinct_sources(self):
        sample = Path(__file__).resolve().parents[1] / "demo" / "study-methods.pdf"
        original = PdfReader(sample)
        first = BytesIO()
        first.name = "lesson.pdf"
        second = BytesIO()
        second.name = "lesson.pdf"
        writer = PdfWriter()
        writer.add_page(original.pages[0])
        writer.add_blank_page(width=612, height=792)
        writer.add_page(original.pages[1])
        writer.write(first)
        writer = PdfWriter()
        writer.add_page(original.pages[2])
        writer.write(second)

        documents, errors = extract_documents([first, second])
        self.assertEqual(errors, [])
        self.assistant.index_documents(documents)
        self.assertEqual(self.assistant.document_count, 2)
        self.assertEqual(
            [(chunk["citation"], chunk["page"]) for chunk in self.assistant.chunks],
            [("T1.1", 1), ("T1.2", 3), ("T2.1", 1)],
        )
        notes, sources = self.assistant.study_notes()
        self.assertEqual({1, 2}, {source["document_id"] for source in sources})
        self.assertEqual(
            set(re.findall(r"\[(T\d+\.\d+)\]", notes)),
            {source["citation"] for source in sources},
        )
        focused_notes, focused_sources = self.assistant.study_notes("distributes")
        self.assertIn("[T1.2]", focused_notes)
        self.assertEqual([source["page"] for source in focused_sources], [3])
        self.assertNotIn("Interleaved practice", focused_sources[0]["text"])

    def test_ai_study_notes_only_resolve_citations_from_selected_context(self):
        documents, errors = load_demo_documents()
        self.assertEqual(errors, [])
        self.assistant.index_documents(documents)
        self.assistant.client = Mock()
        response = SimpleNamespace(status="completed", output_text="Spaced practice [T1.2]")
        self.assistant.client.responses.create.return_value = response

        notes, sources = self.assistant.study_notes("distributes")
        self.assertEqual(notes, response.output_text)
        self.assertEqual([source["page"] for source in sources], [2])
        prompt = self.assistant.client.responses.create.call_args.kwargs["input"]
        self.assertIn("[T1.2] study-methods.pdf - passage 2, PDF page 2", prompt)
        for output in ("Missing citation", "Outside focused context [T1.1]"):
            with self.subTest(output=output):
                response.output_text = output
                with self.assertRaises(StudyAssistantError):
                    self.assistant.study_notes("distributes")

    def test_local_quiz_shuffles_choices_and_cites_explanations(self):
        documents, errors = load_demo_documents()
        self.assertEqual(errors, [])
        self.assistant.index_documents(documents)

        with patch("src.rag_engine.shuffle", side_effect=lambda options: options.reverse()):
            quiz = self.assistant.quiz(5)
        self.assertEqual(len(quiz), 5)
        for item in quiz:
            self.assertEqual(len(set(item["options"])), 4)
            self.assertEqual(item["options"][-1], item["answer"])
            self.assertIn(item["answer"], item["explanation"].lower())
            self.assertRegex(item["explanation"], r"\[T\d+\.\d+\]")


if __name__ == "__main__":
    unittest.main()
