import io
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend.main import app


def wav_bytes(duration_seconds=1):
    buffer = io.BytesIO()
    sf.write(
        buffer,
        np.zeros(32_000 * duration_seconds, dtype=np.float32),
        32_000,
        format="WAV",
    )
    return buffer.getvalue()


class BatchInvestigationApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_batch_returns_one_report_per_valid_upload(self):
        files = [
            ("files", ("first.wav", wav_bytes(), "audio/wav")),
            ("files", ("second.wav", wav_bytes(), "audio/wav")),
        ]
        with patch(
            "backend.main.analyze_investigation_waveform",
            return_value={"summary": "test report"},
        ):
            response = self.client.post("/api/agent/analyze-batch", files=files)

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["file_count"], 2)
        self.assertEqual(
            [item["filename"] for item in payload["files"]],
            ["first.wav", "second.wav"],
        )
        self.assertEqual(
            [item["report"]["summary"] for item in payload["files"]],
            ["test report", "test report"],
        )

    def test_batch_rejects_more_than_three_uploads(self):
        files = [
            ("files", (f"{index}.wav", b"", "audio/wav"))
            for index in range(4)
        ]
        response = self.client.post("/api/agent/analyze-batch", files=files)

        self.assertEqual(response.status_code, 413)
        self.assertIn("no more than three", response.json()["detail"])

    def test_batch_rejects_recordings_longer_than_thirty_seconds(self):
        response = self.client.post(
            "/api/agent/analyze-batch",
            files=[("files", ("long.wav", wav_bytes(31), "audio/wav"))],
        )

        self.assertEqual(response.status_code, 413)
        self.assertIn("longer than 30 seconds", response.json()["detail"])

    def test_batch_enforces_per_file_size_limit(self):
        with patch("backend.main.MAX_UPLOAD_BYTES", 4):
            response = self.client.post(
                "/api/agent/analyze-batch",
                files=[("files", ("large.wav", wav_bytes(), "audio/wav"))],
            )

        self.assertEqual(response.status_code, 413)
        self.assertIn("per-file limit", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
