from collections import defaultdict


REVIEW_SCORE_THRESHOLD = 50.0
REVIEW_MARGIN_THRESHOLD = 5.0


def build_investigation_report(segments, duration_seconds):
    if not segments or duration_seconds <= 0:
        raise ValueError("An investigation requires at least one audio segment.")

    reviewed_segments = []
    event_stats = defaultdict(lambda: {"count": 0, "confidence_total": 0.0})
    detected_sounds = []
    latest_event = {}

    for segment in segments:
        predictions = segment["top_predictions"]
        second_score = predictions[1]["probability"] if len(predictions) > 1 else 0.0
        score_margin = segment["confidence"] - second_score
        review_required = (
            segment["confidence"] < REVIEW_SCORE_THRESHOLD
            or score_margin < REVIEW_MARGIN_THRESHOLD
        )
        reviewed_segments.append(
            {
                **segment,
                "review_required": review_required,
                "score_margin": round(score_margin, 2),
            }
        )

        candidates = list(segment.get("sound_candidates", []))
        if not candidates:
            candidates.append(
                {
                    "label": segment["label"],
                    "probability": segment["confidence"],
                    "source": "ESC-50 SVM",
                    "image_url": segment.get("image_url"),
                }
            )
        elif not any(
            candidate["label"].casefold() == segment["label"].casefold()
            and candidate.get("source") == "ESC-50 SVM"
            for candidate in candidates
        ):
            candidates.append(
                {
                    "label": segment["label"],
                    "probability": segment["confidence"],
                    "source": "ESC-50 SVM",
                    "image_url": segment.get("image_url"),
                }
            )
        reviewed_segments[-1]["sound_candidates"] = candidates

        for candidate in candidates:
            label = candidate["label"]
            source = candidate.get("source", "PANNs AudioSet")
            probability = float(candidate["probability"])
            key = (label, source)
            stats = event_stats[key]
            stats["count"] += 1
            stats["confidence_total"] += probability

            event = latest_event.get(key)
            if (
                event is None
                or abs(event["end_seconds"] - segment["start_seconds"]) > 0.01
            ):
                event = {
                    "label": label,
                    "source": source,
                    "start_seconds": segment["start_seconds"],
                    "end_seconds": segment["end_seconds"],
                    "average_confidence": probability,
                    "max_confidence": probability,
                    "window_count": 1,
                    "image_url": candidate.get("image_url"),
                }
                detected_sounds.append(event)
                latest_event[key] = event
            else:
                count = event["window_count"]
                event["average_confidence"] = (
                    event["average_confidence"] * count + probability
                ) / (count + 1)
                event["end_seconds"] = segment["end_seconds"]
                event["max_confidence"] = max(event["max_confidence"], probability)
                event["window_count"] = count + 1

    event_counts = [
        {
            "label": label,
            "source": source,
            "count": stats["count"],
            "average_confidence": round(
                stats["confidence_total"] / stats["count"], 2
            ),
        }
        for (label, source), stats in event_stats.items()
    ]
    event_counts.sort(
        key=lambda item: (
            -item["count"],
            -item["average_confidence"],
            item["label"],
            item["source"],
        )
    )
    for event in detected_sounds:
        event["start_seconds"] = round(event["start_seconds"], 2)
        event["end_seconds"] = round(event["end_seconds"], 2)
        event["average_confidence"] = round(event["average_confidence"], 2)
        event["max_confidence"] = round(event["max_confidence"], 2)

    review_count = sum(segment["review_required"] for segment in reviewed_segments)
    window_count = len(reviewed_segments)
    svm_counts = defaultdict(int)
    for segment in reviewed_segments:
        svm_counts[segment["label"]] += 1
    most_frequent_label = min(
        svm_counts, key=lambda label: (-svm_counts[label], label)
    )
    candidate_labels = {
        candidate["label"]
        for segment in reviewed_segments
        for candidate in segment["sound_candidates"]
        if candidate.get("source") == "PANNs AudioSet"
    }
    summary = (
        f"Across {window_count} five-second windows, the most frequent model "
        f"prediction was {most_frequent_label.replace('_', ' ')} "
        f"({svm_counts[most_frequent_label]}/{window_count}). PANNs suggested "
        f"{len(candidate_labels)} distinct sound candidate(s). "
        f"{review_count} window(s) were flagged for review."
    )

    recommendations = []
    if review_count:
        recommendations.append(
            "Review the flagged windows; their model scores are low or closely "
            "competing."
        )
    recommendations.append(
        "Treat these predictions as suggestions and verify important sounds "
        "manually."
    )

    agent_trace = [
        {
            "tool": "segment_audio",
            "detail": f"Split the recording into {window_count} windows of up to five seconds.",
        },
        {
            "tool": "classify_windows",
            "detail": (
                "Ran PANNs CNN14 AudioSet multi-label scores and the ESC-50 "
                "SVM ensemble on each window."
            ),
        },
        {
            "tool": "group_sound_candidates",
            "detail": (
                f"Grouped {len(detected_sounds)} timestamped sound candidate "
                "event(s) across the recording."
            ),
        },
        {
            "tool": "check_uncertainty",
            "detail": (
                f"Flagged {review_count} window(s) using score heuristics "
                f"({REVIEW_SCORE_THRESHOLD:.0f}% score and "
                f"{REVIEW_MARGIN_THRESHOLD:.0f}-point top-two margin)."
            ),
        },
        {
            "tool": "summarize_predictions",
            "detail": "Grouped candidate labels by frequency, time range, and average model score.",
        },
    ]

    return {
        "duration_seconds": round(duration_seconds, 2),
        "window_seconds": 5,
        "segments": reviewed_segments,
        "event_counts": event_counts,
        "detected_sounds": detected_sounds,
        "review_count": review_count,
        "summary": summary,
        "recommendations": recommendations,
        "agent_trace": agent_trace,
        "disclaimer": (
            "Sound candidates are model suggestions with uncalibrated scores, "
            "not guaranteed source separation or verified events. Review flags "
            "are not safety alerts."
        ),
    }
