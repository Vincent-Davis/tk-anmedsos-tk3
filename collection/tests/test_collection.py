"""Contract tests use synthetic responses, never the private research corpus."""
import copy
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect import APIError, Client, channel_order, collect, discover, eligibility, harvest, outputs, prepare_rows


@pytest.fixture
def config():
    value = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
    value.update(queries=["AI jobs"], orders=["relevance"], max_results_per_query_order=2,
                 target_videos=2, minimum_english_comments_per_video=2, max_sample_per_video=2,
                 request_pause_seconds=0)
    return value


class Response:
    def __init__(self, payload, status=200):
        self.payload, self.status_code, self.headers = payload, status, {}

    def json(self):
        return self.payload


def comment(identifier, text="AI does not replace people, but helps them work!", posted="2025-01-02T00:00:00Z", likes=None):
    return {"snippet": {"topLevelComment": {"id": identifier, "snippet": {
        "textOriginal": text, "publishedAt": posted, **({"likeCount": likes} if likes is not None else {})}}}}


def video(identifier="v1", channel="c1"):
    return {"video_id": identifier, "channel_id": channel, "title": "AI and jobs",
            "video_published_at": "2025-01-01T00:00:00Z", "metadata_eligible": True,
            "eligibility_reason": "labour_impact", "harvest_status": "not_started", "selected": False}


def test_resume_uses_same_raw_pages_and_preserves_missingness(tmp_path, monkeypatch, config):
    first = {"items": [comment("a"), comment("b")], "nextPageToken": "page2"}
    failure = {"error": {"errors": [{"reason": "quotaExceeded"}]}}
    responses = iter([Response(first), Response(failure, 403)])
    monkeypatch.setattr("collect.requests.get", lambda *a, **k: next(responses))
    client = Client(tmp_path, config, "SYNTHETIC_SECRET")
    with pytest.raises(APIError, match="quotaExceeded"):
        harvest(client, video(), config)
    checkpoint = json.loads((tmp_path / "checkpoints/v1.json").read_text())
    assert checkpoint["complete"] is False
    calls = []
    def resume_request(url, params, **kwargs):
        calls.append(params)
        return Response({"items": [comment("b"), comment("c")]})
    monkeypatch.setattr("collect.requests.get", resume_request)
    rows, status = harvest(Client(tmp_path, config, "SYNTHETIC_SECRET"), video(), config)
    assert status == "complete" and len(rows) == 3
    assert len(calls) == 1 and calls[0]["pageToken"] == "page2"
    assert rows[0]["like_count"] is None and rows[0]["total_reply_count"] is None
    for file in tmp_path.rglob("*.json*"):
        assert "SYNTHETIC_SECRET" not in file.read_text()


def test_window_validation_preserves_negation_and_text_repetition(config):
    base = {"comment_id": "a", "video_id": "v1", "channel_id": "c1",
            "text_original": "AI will NOT replace workers!!!", "comment_published_at": "2025-01-02T00:00:00Z",
            "video_published_at": "2025-01-01T00:00:00Z", "like_count": None, "total_reply_count": 0,
            "observed_at": "2026-10-27T00:00:00Z"}
    rows = [base, {**base, "comment_id": "b"},
            {**base, "comment_id": "c", "comment_published_at": "2025-01-31T00:00:00Z"},
            {**base, "comment_id": "d", "like_count": -1},
            {**base, "comment_id": "e", "comment_published_at": "invalid"}]
    kept, counts = prepare_rows(rows, config, lambda text: ("en", 0.99))
    assert [r["comment_id"] for r in kept] == ["a", "b"]
    assert kept[0]["text_original"] == base["text_original"]
    assert kept[0]["duplicate_text_group"] == kept[1]["duplicate_text_group"]
    assert counts["outside_comment_window"] == counts["invalid_engagement"] == counts["invalid_timestamp"] == 1
    assert kept[0]["engagement_missing"] is True


@pytest.mark.parametrize("title,allowed", [
    ("Why AI won't wipe out white-collar jobs", True),
    ("My 17 Minute AI Workflow To Stand Out At Work", True),
    ("The Indian workers training AI robots to take their jobs", True),
    ("7 Online Remote JOBS for Students - NO DEGREE - AI", False),
    ("I Tried AI as a Life Coach for 365 Days", False),
    ("How to create miniature images with AI", False),
    ("How to Learn AI So Fast It's Almost Unfair", False),
    ("One guy automated his entire job search with Claude Code", False),
    ("This Ai Job Paid Me $1500 in One Day (Proof)", False),
    ("I Let AI Interview Me for a Job", False),
    ("6 Remote AI Training Jobs Platforms", False),
])
def test_video_scope_excludes_recruitment_and_generic_tutorials(title, allowed):
    assert eligibility(title, "AI work jobs productivity")[0] == allowed


def test_channel_round_robin_does_not_depend_on_input_order():
    videos = [video("v1", "c1"), video("v2", "c1"), video("v3", "c2")]
    ordered = list(channel_order(videos, 42))
    assert len({v["channel_id"] for v in ordered[:2]}) == 2
    assert ordered == list(channel_order(list(reversed(videos)), 42))


def test_terminal_exclusion_replays_without_network(tmp_path, monkeypatch, config):
    monkeypatch.setattr("collect.requests.get", lambda *a, **k: Response(
        {"error": {"errors": [{"reason": "commentsDisabled"}]}}, 403))
    assert harvest(Client(tmp_path, config, "SYNTHETIC_SECRET"), video(), config) == ([], "commentsDisabled")
    monkeypatch.setattr("collect.requests.get", lambda *a, **k: pytest.fail("Unexpected API request"))
    assert harvest(Client(tmp_path, config, offline=True), video(), config) == ([], "commentsDisabled")


def test_end_to_end_offline_replay_reproduces_dataset(tmp_path, monkeypatch, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    def request(url, params, **kwargs):
        if url.endswith("/search"):
            return Response({"items": [{"id": {"videoId": "v1"}}, {"id": {"videoId": "v2"}}]})
        if url.endswith("/videos"):
            return Response({"items": [{"id": identifier, "snippet": {
                "channelId": "c" + identifier[-1], "title": "AI jobs and workers", "description": "",
                "publishedAt": "2025-01-01T00:00:00Z"}, "statistics": {"commentCount": "5"}}
                for identifier in ("v1", "v2")]})
        return Response({"items": [comment(params["videoId"] + str(n)) for n in range(5)]})
    monkeypatch.setattr("collect.requests.get", request)
    client = Client(tmp_path, config, "SYNTHETIC_SECRET")
    videos = discover(client, config)
    rows, counts = collect(client, config, videos, lambda text: ("en", 0.99))
    original = outputs(tmp_path, config, videos, rows, counts, "synthetic_model_hash")
    assert original["target_met"] is True and original["selected_comments"] == 4
    assert original["missing_engagement_rows"] == 4
    def no_network(*args, **kwargs):
        raise AssertionError("Replay must not make API requests")
    monkeypatch.setattr("collect.requests.get", no_network)
    offline = Client(tmp_path, config, offline=True)
    replay_videos = discover(offline, config)
    replay_rows, replay_counts = collect(offline, config, replay_videos, lambda text: ("en", 0.99))
    replay = outputs(tmp_path, config, replay_videos, replay_rows, replay_counts, "synthetic_model_hash")
    assert original["processed_sha256"] == replay["processed_sha256"]
    assert original == replay
    frame = pd.read_parquet(tmp_path / "processed/comments.parquet")
    assert frame["like_count"].isna().all() and str(frame["like_count"].dtype) == "Int64"
    assert frame["comment_id"].is_unique
