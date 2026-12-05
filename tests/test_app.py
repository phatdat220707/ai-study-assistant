import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def app(self):
        return AppTest.from_file(str(APP), default_timeout=15).run()

    def click(self, app, label):
        return next(button for button in app.button if button.label == label).click().run()

    def test_initial_screen_does_not_crash(self):
        app = self.app()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("Study notes", app.tabs[0].label)

    def test_no_server_key_is_automatically_used(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "not-a-real-server-key"}):
            app = self.app()
            self.assertFalse(app.session_state["assistant"].has_api_key)

    def test_clear_removes_old_generated_content(self):
        app = self.app()
        app.session_state["summary"] = "OLD SUMMARY"
        app.session_state["cards"] = [{"front": "OLD QUESTION", "back": "OLD ANSWER"}]
        app.session_state["quiz"] = []
        app.run()
        next(button for button in app.button if button.label == "Reset session").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertNotIn("OLD SUMMARY", " ".join(item.value for item in app.markdown))
        self.assertFalse(app.session_state["assistant"].ready)
        self.assertNotIn("summary", app.session_state)
        self.assertNotIn("cards", app.session_state)

    def test_local_summary_can_be_generated(self):
        app = self.app()
        app.session_state["assistant"].index_documents([{"source": "sample.txt", "text": "A weighted average multiplies each grade by the number of credits."}])
        app.run()
        next(button for button in app.button if button.label == "Generate notes").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("Study excerpts", app.session_state["summary"])

    def test_connection_and_disconnect_are_session_scoped(self):
        first = self.app()
        second = self.app()
        first.text_input(key="api_key_input").set_value("test-key-not-real")
        next(button for button in first.button if button.label == "Apply for this session").click().run()
        self.assertEqual(len(first.exception), 0)
        self.assertTrue(first.session_state["assistant"].has_api_key)
        self.assertFalse(second.session_state["assistant"].has_api_key)
        next(button for button in first.button if button.label == "Disconnect OpenAI").click().run()
        self.assertEqual(len(first.exception), 0)
        self.assertFalse(first.session_state["assistant"].has_api_key)
        self.assertEqual(first.session_state["api_key_input"], "")

    def test_demo_study_flow_without_api_key(self):
        app = self.app()
        with patch("src.rag_engine.OpenAI") as openai:
            self.click(app, "Load sample documents")
            self.assertEqual(app.metric[0].value, "2")
            self.click(app, "Generate notes")
            self.assertIn("[T2.1]", app.session_state["summary"])
            self.assertEqual(len(app.get("download_button")), 1)

            app.tabs[0].text_input[0].set_value("distributes")
            self.click(app, "Generate notes")
            self.assertIn("[T1.2]", app.session_state["summary"])
            self.assertEqual(app.selectbox[0].options, ["[T1.2] study-methods.pdf - passage 2, PDF page 2"])
            self.assertIn("Spaced practice distributes", app.text[0].value)

            app.chat_input[0].set_value("distributes").run()
            self.assertIn("[T1.2]", app.session_state["messages"][-1]["content"])
            self.click(app, "Generate flashcards")
            self.assertTrue(app.session_state["cards"])
            self.assertEqual(len(app.exception), 0)
            openai.assert_not_called()

    @unittest.skipUnless(hasattr(AppTest, "file_uploader"), "Requires AppTest uploader support")
    def test_upload_same_name_files_and_open_each_source(self):
        app = self.app()
        uploader = app.file_uploader[0]
        uploader.upload("lesson.txt", b"Weighted averages multiply each grade by its credits.")
        uploader.upload("lesson.txt", b"Photosynthesis captures light energy in plant cells.")
        uploader.run()
        self.click(app, "Process documents")
        self.assertEqual(app.metric[0].value, "2")
        self.click(app, "Generate notes")
        self.assertEqual(
            set(app.selectbox[0].options),
            {"[T1.1] lesson.txt - passage 1", "[T2.1] lesson.txt - passage 1"},
        )
        app.selectbox[0].select("T1.1").run()
        self.assertIn("Weighted averages", app.text[0].value)
        app.selectbox[0].select("T2.1").run()
        self.assertIn("Photosynthesis", app.text[0].value)
        self.assertEqual(len(app.exception), 0)

    def test_quiz_grade_survives_reruns_and_resets_for_new_attempt(self):
        app = self.app()
        self.click(app, "Load sample documents")
        self.click(app, "Generate quiz")
        quiz = app.session_state["quiz"]
        self.assertEqual(len(app.radio), 5)
        self.click(app, "Grade quiz")
        self.assertNotIn("quiz_result", app.session_state)
        self.assertIn("Answer every question", app.warning[0].value)

        wrong_answer = next(option for option in quiz[0]["options"] if option != quiz[0]["answer"])
        for index, item in enumerate(quiz):
            app.radio[index].set_value(item["answer"] if index else wrong_answer)
        self.click(app, "Grade quiz")
        expected_score = f"Score: {len(quiz) - 1}/{len(quiz)}"
        self.assertIn(expected_score, [message.value for message in app.success])
        explanation = app.expander[0].text[0].value
        self.assertIn(quiz[0]["explanation"], explanation)
        self.assertIn(wrong_answer, explanation)

        self.click(app, "Generate notes")
        self.assertIn(expected_score, [message.value for message in app.success])
        self.assertEqual(app.session_state["quiz_result"]["answers"][0], wrong_answer)
        self.click(app, "Retake quiz")
        self.assertNotIn("quiz_result", app.session_state)
        self.assertEqual(app.session_state["quiz"], quiz)
        self.assertTrue(all(radio.value is None for radio in app.radio))
        self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
