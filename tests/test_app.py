from importlib.util import find_spec
from pathlib import Path
import unittest


@unittest.skipUnless(find_spec("streamlit"), "Streamlit runtime unavailable")
class LocalAppTests(unittest.TestCase):
    def test_sample_buttons_replay_arabic_thread_and_reset(self):
        import os
        from unittest.mock import patch

        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / "app.py"
        with patch.dict(os.environ, {"NLP_GATEWAY_MODEL_DIR": "", "NLP_GATEWAY_ADAPTER_DIR": "", "NLP_GATEWAY_DRAFT_MODE": "offline", "GROQ_API_KEY": ""}):
            app = AppTest.from_file(str(path)).run()
            self.assertFalse(app.exception)
            app.radio[0].set_value("ar").run()

            def next_message():
                return next(button for button in app.button if button.label == "Add next example message")

            next_message().click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.warning[0].value, "Waiting for required information")
            for turn in range(3):
                next_message().click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.session_state.messages), turn + 2)
            self.assertEqual(app.success[0].value, "Ready for drafting")
            self.assertIn("DEMO-٨١٧٦", app.session_state.messages[-1][2].restored["reply"])
            next(button for button in app.button if button.label == "New ticket").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.session_state.messages)
