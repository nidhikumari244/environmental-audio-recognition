import unittest
from unittest.mock import patch

import numpy as np
from backend.agent_workflow import build_investigation_report
from backend.main import (
    analyze_investigation_waveform,
    audio_set_candidates,
    audio_set_top_predictions,
)
from panns_inference.inference import labels as audioset_labels


class InvestigationReportTests(unittest.TestCase):
    def test_groups_repeated_predictions_and_summarizes_frequency(self):
        segments = [
            {
                "index": 1,
                "start_seconds": 0.0,
                "end_seconds": 5.0,
                "label": "rain",
                "confidence": 82.0,
                "top_predictions": [
                    {"label": "rain", "probability": 82.0},
                    {"label": "wind", "probability": 10.0},
                ],
            },
            {
                "index": 2,
                "start_seconds": 5.0,
                "end_seconds": 10.0,
                "label": "rain",
                "confidence": 76.0,
                "top_predictions": [
                    {"label": "rain", "probability": 76.0},
                    {"label": "wind", "probability": 14.0},
                ],
            },
            {
                "index": 3,
                "start_seconds": 10.0,
                "end_seconds": 12.0,
                "label": "wind",
                "confidence": 70.0,
                "top_predictions": [
                    {"label": "wind", "probability": 70.0},
                    {"label": "rain", "probability": 20.0},
                ],
            },
        ]

        report = build_investigation_report(segments, 12.0)

        self.assertEqual(report["event_counts"][0]["label"], "rain")
        self.assertEqual(report["event_counts"][0]["count"], 2)
        self.assertIn("most frequent model prediction was rain (2/3)", report["summary"])
        self.assertEqual(report["review_count"], 0)

    def test_flags_low_scores_and_close_top_predictions(self):
        segments = [
            {
                "index": 1,
                "start_seconds": 0.0,
                "end_seconds": 5.0,
                "label": "dog",
                "confidence": 49.0,
                "top_predictions": [
                    {"label": "dog", "probability": 49.0},
                    {"label": "cat", "probability": 20.0},
                ],
            },
            {
                "index": 2,
                "start_seconds": 5.0,
                "end_seconds": 10.0,
                "label": "rain",
                "confidence": 66.0,
                "top_predictions": [
                    {"label": "rain", "probability": 66.0},
                    {"label": "wind", "probability": 63.0},
                ],
            },
        ]

        report = build_investigation_report(segments, 10.0)

        self.assertEqual(report["review_count"], 2)
        self.assertTrue(all(segment["review_required"] for segment in report["segments"]))
        self.assertEqual(report["segments"][1]["score_margin"], 3.0)

    def test_rejects_empty_investigation(self):
        with self.assertRaises(ValueError):
            build_investigation_report([], 0)

    def test_groups_multiple_model_candidates_into_timestamped_events(self):
        segments = [
            {
                "index": 1,
                "start_seconds": 0.0,
                "end_seconds": 5.0,
                "label": "rain",
                "confidence": 82.0,
                "top_predictions": [
                    {"label": "rain", "probability": 82.0},
                    {"label": "wind", "probability": 10.0},
                ],
                "sound_candidates": [
                    {
                        "label": "Rain",
                        "probability": 76.0,
                        "source": "PANNs AudioSet",
                        "image_url": "/demo-images/rain.jpg",
                    },
                    {
                        "label": "Wind",
                        "probability": 43.0,
                        "source": "PANNs AudioSet",
                        "image_url": "/demo-images/wind.jpg",
                    },
                ],
            },
            {
                "index": 2,
                "start_seconds": 5.0,
                "end_seconds": 10.0,
                "label": "rain",
                "confidence": 78.0,
                "top_predictions": [
                    {"label": "rain", "probability": 78.0},
                    {"label": "wind", "probability": 12.0},
                ],
                "sound_candidates": [
                    {
                        "label": "Rain",
                        "probability": 80.0,
                        "source": "PANNs AudioSet",
                        "image_url": "/demo-images/rain.jpg",
                    }
                ],
            },
        ]

        report = build_investigation_report(segments, 10.0)
        rain_event = next(
            event for event in report["detected_sounds"]
            if event["label"] == "Rain" and event["source"] == "PANNs AudioSet"
        )

        self.assertEqual(rain_event["start_seconds"], 0.0)
        self.assertEqual(rain_event["end_seconds"], 10.0)
        self.assertEqual(rain_event["window_count"], 2)
        self.assertEqual(rain_event["average_confidence"], 78.0)
        self.assertTrue(
            any(event["label"] == "Wind" for event in report["detected_sounds"])
        )
        self.assertTrue(
            any(event["source"] == "ESC-50 SVM" for event in report["detected_sounds"])
        )

    def test_audioset_candidates_include_multiple_scores_above_threshold(self):
        scores = [0.0] * len(audioset_labels)
        scores[0] = 0.42
        scores[1] = 0.11
        scores[2] = 0.09

        candidates = audio_set_candidates(scores)

        self.assertEqual([item["label"] for item in candidates], audioset_labels[:2])
        self.assertEqual(candidates[0]["probability"], 42.0)
        self.assertEqual(candidates[1]["probability"], 11.0)

    def test_audioset_candidates_hide_scores_below_threshold(self):
        scores = [0.099] * len(audioset_labels)

        self.assertEqual(audio_set_candidates(scores), [])

    def test_audioset_top_predictions_returns_five_sorted_scores(self):
        scores = [0.0] * len(audioset_labels)
        scores[0] = 0.4
        scores[1] = 0.8
        scores[2] = 0.3
        scores[3] = 0.6
        scores[4] = 0.2
        scores[5] = 0.5

        predictions = audio_set_top_predictions(scores)

        self.assertEqual(len(predictions), 5)
        self.assertEqual(
            [item["label"] for item in predictions],
            [audioset_labels[index] for index in (1, 3, 5, 0, 2)],
        )
        self.assertEqual(predictions[0]["probability"], 80.0)

    def test_waveform_investigation_segments_recordings_over_five_seconds(self):
        prediction = {
            "label": "rain",
            "confidence": 80.0,
            "top_predictions": [
                {"label": "rain", "probability": 80.0},
                {"label": "wind", "probability": 10.0},
            ],
            "audioset_predictions": [
                {"label": "Rain", "probability": 91.0},
                {"label": "Wind", "probability": 38.0},
            ],
            "image_url": None,
            "sound_candidates": [],
        }
        waveform = np.zeros(11 * 32_000, dtype=np.float32)
        with patch("backend.main.classify_waveform", return_value=prediction):
            report = analyze_investigation_waveform(waveform)

        self.assertEqual(len(report["segments"]), 3)
        self.assertEqual(report["segments"][-1]["start_seconds"], 10.0)
        self.assertEqual(report["segments"][-1]["end_seconds"], 11.0)
        self.assertEqual(
            report["segments"][0]["audioset_predictions"],
            prediction["audioset_predictions"],
        )


if __name__ == "__main__":
    unittest.main()
