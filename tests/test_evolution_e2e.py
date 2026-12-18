"""
tests/test_evolution_e2e.py — Closed-Loop, Self-Healing & Real-World Failure Verification Suite
Verifies all repairs made during the T.A.N.V.I. evolution upgrade:
1. Subfolder fuzzy matching & NO silent wrong-PDF fallback
2. list_files action & system-folder protection
3. Valid OpenXML .docx creation in both write_file and create_word_report
4. Batch directory PDF/DOCX reading and null-glyph text cleanup
5. draft_email recipient validation, Chrome-first browser selection & verification
6. desktop: sleep Permission Gate protection (distinct from lock)
7. Orchestrator deferred speech (no premature lies), self-healing retries, and multi-step observation loop
8. Offline faster-whisper STT fallback on Groq ConnectionError
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import requests
import docx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from tanvi.actions import DesktopController
from tanvi.voice.stt import SpeechToText
from tanvi.agent.orchestrator import TanviOrchestrator
from tanvi.safety.gate import ActionGate
from tanvi.safety.judge import SafetyJudge


def _make_headless_orchestrator(hands=None, llm_responses=None):
    """Creates a mocked TanviOrchestrator instance without audio hardware dependencies."""
    orch = TanviOrchestrator.__new__(TanviOrchestrator)
    from tanvi.agent.approvals import ApprovalStore
    orch.approvals = ApprovalStore()
    orch.action_gate = ActionGate(dry_run=False)
    orch.safety_judge = SafetyJudge(gate=orch.action_gate)
    orch.hands = hands or DesktopController()

    orch.tts = MagicMock()
    orch.tts.speed = 1.05
    orch.vision = MagicMock()
    orch.vision.is_visual_request.return_value = False
    orch.memory = MagicMock()
    orch.memory.search_memory.return_value = ""
    orch.web_searcher = MagicMock()

    scripted = list(llm_responses or [])
    llm = MagicMock()
    llm.system_prompt = "You are TANVI."
    llm.history = [{"role": "system", "content": "You are TANVI."}]
    llm.prompts_received = []

    def fake_stream(prompt, image_bytes=None):
        llm.prompts_received.append(prompt)
        llm.history.append({"role": "user", "content": prompt})
        reply = scripted.pop(0) if scripted else "Done."
        llm.history.append({"role": "assistant", "content": reply})
        for tok in reply.split(" "):
            yield tok + " "

    llm.chat_stream.side_effect = fake_stream
    orch.llm = llm
    return orch


class TestEvolutionE2E(unittest.TestCase):

    def setUp(self):
        self.hands = DesktopController()

    # ── 1. Path Resolution & Subfolder Guardrails ─────────────────────
    def test_01_no_wrong_pdf_cross_folder_fallback(self):
        """Concrete missing path in a subfolder (Downloads/DAA/paper1.pdf) must NOT return a random Downloads PDF."""
        res = self.hands.resolve_filepath("Downloads/DAA/nonexistent_paper999.pdf")
        self.assertIsNone(res)

    def test_02_fuzzy_subfolder_resolution(self):
        """Folder aliases & fuzzy names resolve properly inside Downloads/workspace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sub = os.path.join(tmpdir, "Algorithms_Notes")
            os.makedirs(sub)
            f = os.path.join(sub, "exam_paper.txt")
            with open(f, "w", encoding="utf-8") as fp:
                fp.write("Dynamic Programming")

            # Use a fuzzy subfolder path via _resolve_folder_path
            resolved = self.hands._resolve_folder_path(os.path.join(tmpdir, "Algorithms"))
            self.assertEqual(os.path.abspath(resolved).lower(), os.path.abspath(sub).lower())

    # ── 2. list_files Action & Safety Shield ──────────────────────────
    def test_03_list_files_workspace_and_security(self):
        """list_files returns clean entries and hides secrets / blocks C:\\Windows."""
        res = self.hands.execute_action("list_files: .")
        self.assertTrue(res["success"])
        names = [item["name"] for item in res["files"]]
        self.assertIn("main.py", names)
        self.assertNotIn("settings.yaml", names)  # protected from listing

        blocked = self.hands.execute_action(r"list_files: C:\Windows")
        self.assertFalse(blocked["success"])
        self.assertIn("Safety Shield", blocked["message"])

    # ── 3. Valid OpenXML .docx Creation in write_file & create_word_report ──
    def test_04_write_file_creates_real_readable_docx(self):
        """write_file targeting a .docx path MUST produce a valid Word document (not raw UTF-8 text)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            target_docx = os.path.join(tmpdir, "repetitive_question.docx")
            # Gate check first
            gate = self.hands.execute_action(f"write_file: {target_docx} | # Repeated Questions\n- Explain Knapsack", confirmed=False)
            self.assertFalse(gate["success"])
            self.assertTrue(gate.get("requires_permission"))

            # Confirmed write
            res = self.hands.execute_action(f"write_file: {target_docx} | # Repeated Questions\n- Explain Knapsack", confirmed=True)
            self.assertTrue(res["success"])
            self.assertTrue(os.path.exists(target_docx))

            # Must open cleanly with python-docx!
            parsed = docx.Document(target_docx)
            all_text = "\n".join(p.text for p in parsed.paragraphs)
            self.assertIn("Repeated Questions", all_text)
            self.assertIn("Explain Knapsack", all_text)

    def test_05_create_word_report_with_explicit_path_and_content(self):
        """create_word_report creates formatted .docx without invoking external app errors when mocked."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "Quantum_Summary.docx")
            orig_open = self.hands.open_file
            opened = []
            self.hands.open_file = lambda p: opened.append(p) or {"success": True}
            try:
                res = self.hands.execute_action(
                    f"create_word_report: {out_path} | Quantum Report | # Summary\n- Qubits use superposition."
                )
                self.assertTrue(res["success"])
                self.assertEqual(len(opened), 1)
                parsed = docx.Document(out_path)
                txt = "\n".join(p.text for p in parsed.paragraphs)
                self.assertIn("Quantum Report", txt)
                self.assertIn("Qubits use superposition.", txt)
            finally:
                self.hands.open_file = orig_open

    # ── 4. read_file Directory Batch Mode & Text Cleanup ──────────────
    def test_06_read_file_directory_batch_and_cleanup(self):
        """read_file on a folder batch-reads supported files behind Permission Gate."""
        self.assertEqual(self.hands._clean_extracted_text("pla\x00orm   test"), "plaorm test")

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "paperA.txt"), "w", encoding="utf-8") as f:
                f.write("Q1. Explain Dynamic Programming.")
            doc = docx.Document()
            doc.add_paragraph("Q2. Define Greedy Method and Huffman Coding.")
            doc.save(os.path.join(tmpdir, "paperB.docx"))

            gate = self.hands.read_file(tmpdir, confirmed=False)
            self.assertFalse(gate["success"])
            self.assertTrue(gate.get("requires_permission"))

            res = self.hands.read_file(tmpdir, confirmed=True)
            self.assertTrue(res["success"])
            self.assertIn("paperA.txt", res["content"])
            self.assertIn("paperB.docx", res["content"])
            self.assertIn("Dynamic Programming", res["content"])
            self.assertIn("Huffman Coding", res["content"])

    # ── 5. draft_email Validation & Browser Targeting ──────────────────
    def test_07_draft_email_validation_and_chrome_priority(self):
        """draft_email validates recipient, preserves '|' in body, and launches preferred browser."""
        bad = self.hands.execute_action("draft_email: invalid_no_at_sign | Subject | Body")
        self.assertFalse(bad["success"])
        self.assertIn("valid recipient email", bad["message"])

        with patch.object(self.hands, "_find_preferred_browser", return_value=("Google Chrome", r"C:\Fake\chrome.exe")), \
             patch("subprocess.Popen") as mock_popen, \
             patch.object(self.hands, "_bring_window_to_foreground", return_value=123), \
             patch.object(self.hands, "get_active_window", return_value={"success": True, "active_title": "Compose - Gmail - Google Chrome", "open_windows": ["Gmail - Google Chrome"]}):
            res = self.hands.execute_action("draft_email: alex@example.com | Project | Line A | Line B")
            self.assertTrue(res["success"])
            self.assertTrue(res["verified"])
            self.assertEqual(res["browser"], "Google Chrome")
            launched_url = mock_popen.call_args[0][0][1]
            self.assertIn("mail.google.com/mail/?view=cm", launched_url)
            self.assertIn("Line%20A%20%7C%20Line%20B", launched_url)

    # ── 6. desktop: sleep Safety Gate ──────────────────────────────────
    def test_08_desktop_sleep_requires_permission(self):
        """desktop: sleep must prompt confirmation instead of calling LockWorkStation or sleeping blindly."""
        res = self.hands.execute_action("desktop: sleep", confirmed=False)
        self.assertFalse(res["success"])
        self.assertTrue(res.get("requires_permission"))
        self.assertEqual(res["action_type"], "desktop")
        self.assertEqual(res["param"], "sleep")

    # ── 7. Closed-Loop Orchestrator: Self-Healing & Multi-Step Loop ───
    def test_09_orchestrator_speech_deferral_prevents_premature_lies(self):
        """Speech is deferred once tool tags appear, while regular chat streams cleanly."""
        self.assertFalse(TanviOrchestrator._should_defer_speech("Hello Alex, how are you?"))
        self.assertFalse(TanviOrchestrator._should_defer_speech("<MEMORY>likes tea</MEMORY> Got it!"))
        self.assertTrue(TanviOrchestrator._should_defer_speech("<ACTION>read_file: foo.pdf</ACTION>Reading it now."))
        self.assertTrue(TanviOrchestrator._should_defer_speech("Sure, <SCREEN>check</SCREEN>"))

    def test_10_orchestrator_self_healing_loop_on_failure(self):
        """If open_file fails on a guessed name, orchestrator feeds error back so LLM recovers via list_files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            real_file = os.path.join(tmpdir, "real_notes.txt")
            with open(real_file, "w", encoding="utf-8") as f:
                f.write("Important exam topics.")

            # Step 1: LLM guesses missing file -> fails -> orchestrator feeds failure back
            # Step 2: LLM calls list_files -> gets directory observation -> orchestrator feeds files back
            # Step 3: LLM calls open_file with real path (mocked) -> succeeds!
            orig_open = self.hands.open_file
            self.hands.open_file = lambda p: (
                {"success": True, "message": "Opened real_notes.txt."}
                if "real_notes.txt" in p
                else {"success": False, "message": f"I couldn't find '{p}'."}
            )
            try:
                orch = _make_headless_orchestrator(
                    hands=self.hands,
                    llm_responses=[
                        f"<ACTION>open_file: {os.path.join(tmpdir, 'wrong.txt')}</ACTION>Opening wrong file.",
                        f"<ACTION>list_files: {tmpdir}</ACTION>",
                        f"<ACTION>open_file: {real_file}</ACTION>I found real_notes.txt and opened it for you."
                    ]
                )
                out = orch.process_text_turn("Open my exam notes.")
                self.assertEqual(out["status"], "complete")
                self.assertEqual(out["steps"], 3)
                self.assertIn("real_notes.txt", out["speech"])
                self.assertTrue(any("failed with error" in p for p in orch.llm.prompts_received))
                self.assertTrue(any("real_notes.txt" in p for p in orch.llm.prompts_received))
            finally:
                self.hands.open_file = orig_open

    def test_11_orchestrator_permission_continuation_reads_and_summarizes(self):
        """When read_file hits permission gate and user confirms 'yes', LLM receives real text to summarize."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_note = os.path.join(tmpdir, "study_plan.txt")
            with open(pdf_note, "w", encoding="utf-8") as f:
                f.write("Chapter 1: Dynamic Programming and Optimal Substructure.")

            orch = _make_headless_orchestrator(
                hands=self.hands,
                llm_responses=[
                    f"<ACTION>read_file: {pdf_note}</ACTION>Asking permission.",
                    "That study plan covers Dynamic Programming and Optimal Substructure."
                ]
            )
            turn1 = orch.process_text_turn("Read my study plan.")
            self.assertIsNotNone(orch.approvals.peek())
            self.assertIn("permission", turn1["speech"])

            # User approves -> triggers confirmed read_file + LLM summary call
            turn2 = orch.process_text_turn("Yes go ahead")
            self.assertEqual(turn2["status"], "permission_handled")
            self.assertIsNone(orch.approvals.peek())
            # LLM received the actual file text on the follow-up prompt!
            self.assertTrue(any("Optimal Substructure" in p for p in orch.llm.prompts_received))
            orch.tts.speak.assert_any_call("That study plan covers Dynamic Programming and Optimal Substructure.")

    # ── 8. Offline STT Fallback ────────────────────────────────────────
    def test_12_stt_offline_fallback_on_network_drop(self):
        """If Groq API fails with ConnectionError, STT cleanly routes to _transcribe_offline."""
        stt = SpeechToText(api_key="test_key", offline_model_size="base.en")
        # Audible non-silent audio (amplitude > 0.003 RMS threshold)
        t = np.linspace(0, 1.0, 16000, dtype=np.float32)
        audible = 0.2 * np.sin(2 * np.pi * 440 * t)

        with patch("requests.post", side_effect=requests.exceptions.ConnectionError("Offline")), \
             patch.object(stt, "_transcribe_offline", return_value="Open WhatsApp please") as mock_off:
            text = stt.transcribe(audible)
            mock_off.assert_called_once()
            self.assertEqual(text, "Open WhatsApp please")

    # ── 9. Scanned / Image-Only PDF RapidOCR Fallback ──────────────────
    def test_13_scanned_image_pdf_rapidocr_fallback(self):
        """Image-only PDFs with 0 selectable text trigger RapidOCR automatically and extract text."""
        import pymupdf
        from PIL import Image, ImageDraw, ImageFont

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = os.path.join(tmpdir, "scan.png")
            pdf_path = os.path.join(tmpdir, "scanned_notes.pdf")

            img = Image.new("RGB", (900, 300), "white")
            draw = ImageDraw.Draw(img)
            try:
                font = ImageFont.truetype("arial.ttf", 44)
            except Exception:
                font = ImageFont.load_default()
            draw.text((40, 100), "TANVI OCR TEST PASSED", fill="black", font=font)
            img.save(img_path)

            doc = pymupdf.open()
            page = doc.new_page(width=900, height=300)
            page.insert_image(page.rect, filename=img_path)
            doc.save(pdf_path)
            doc.close()

            res = self.hands.read_file(pdf_path, confirmed=True)
            self.assertTrue(res["success"])
            self.assertIn("TANVI", res["content"].upper())
            self.assertIn("PASSED", res["content"].upper())


if __name__ == "__main__":
    unittest.main()
