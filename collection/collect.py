"""A versioned YouTube collection pipeline; no narrative-model inference."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
API = "https://www.googleapis.com/youtube/v3"


def utc():
    return datetime.now(timezone.utc).isoformat()


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class APIError(RuntimeError):
    def __init__(self, status, reason):
        self.status, self.reason = status, reason
        super().__init__(f"YouTube HTTP {status}: {reason}")


class Client:
    def __init__(self, run, config, key=None, offline=False):
        self.run, self.config, self.key, self.offline = Path(run), config, key, offline
        log = self.run / "requests.jsonl"
        self.requests = len(log.read_text().splitlines()) if log.exists() else 0

    def get(self, resource, parameters):
        fingerprint = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
        path = self.run / "raw" / resource / f"{fingerprint}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["parameters"] != parameters:
                raise RuntimeError("Cache parameters do not match")
            if record.get("http_status", 200) >= 400:
                raise APIError(record["http_status"], record["error_reason"])
            return record
        if self.offline:
            raise RuntimeError(f"Offline snapshot is incomplete for {resource}")
        if not self.key:
            raise RuntimeError("Set YOUTUBE_API_KEY or YT_API_KEY; credentials are never saved")
        for attempt in range(5):
            if self.requests >= self.config["max_api_requests"]:
                raise APIError(429, "local_request_budget_exhausted")
            self.requests += 1
            try:
                response = requests.get(API + "/" + resource, params={**parameters, "key": self.key}, timeout=30)
            except (requests.ConnectionError, requests.Timeout):
                with (self.run / "requests.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"at": utc(), "resource": resource, "status": 0,
                                          "reason": "connection_or_timeout"}) + "\n")
                if attempt == 4:
                    raise APIError(0, "connection_or_timeout") from None
                time.sleep(2 ** attempt)
                continue
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            error = payload.get("error", {})
            reasons = error.get("errors", [])
            reason = reasons[0].get("reason", "http_error") if reasons else "http_error"
            with (self.run / "requests.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({"at": utc(), "resource": resource, "status": response.status_code,
                                      "reason": reason if response.status_code >= 400 else None}) + "\n")
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                retry_after = response.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else 2 ** attempt
                time.sleep(min(delay, 60))
                continue
            if response.status_code != 200:
                if reason in ("commentsDisabled", "videoNotFound", "forbidden"):
                    write_json(path, {"resource": resource, "parameters": parameters, "collected_at": utc(),
                                      "http_status": response.status_code, "error_reason": reason, "response": {}})
                raise APIError(response.status_code, reason)
            record = {"resource": resource, "parameters": parameters, "collected_at": utc(), "response": payload}
            write_json(path, record)
            time.sleep(self.config.get("request_pause_seconds", 0))
            return record
        raise APIError(0, "retry_exhausted")


def eligibility(title, description):
    """Documented metadata screening, without inspecting D/A comment outcomes."""
    text = title + " " + description[:1500]
    ai = r"\b(ai|artificial intelligence|chatgpt|claude|copilot|llms?|automation|robots?)\b"
    recruitment = r"\b(remote (?:ai )?jobs?|ai training jobs?|get hired|job search|job hunter|apply for \d+ jobs|interview me for a job|tech careers.*ranked|ai job paid me|jobs? for students|no degree|no experience|hiring (?:right )?now|beginner.friendly jobs?|typing jobs?|earn up to|high.paying roles|career paths explained|choose the (?:wrong |right )?ai career|side hustles?|ai engineer roadmap|become an ai engineer)\b"
    personal = r"\b(life coach|personal life|study tips|miniature|image generator)\b"
    labour = r"\b(jobs?|workers?|workforce|employment|unemployment|layoffs?|hiring|careers?|professions?|white.collar|blue.collar|labor|labour|future of work)\b"
    professional = r"\b(at work|workplace|professional|business|companies|company|accountants?|programmers?|developers?|lawyers?|teachers?|doctors?|analysts?|marketing|office|workflow)\b"
    if not re.search(ai, text, re.I):
        return False, "no_ai_context"
    if re.search(recruitment, title, re.I):
        return False, "recruitment_or_generic_career_advice"
    if re.search(personal, title, re.I) or re.search(r"\bsteve jobs\b", title, re.I):
        return False, "personal_or_generic_tutorial"
    if re.search(labour, title, re.I):
        return True, "labour_impact"
    if re.search(ai, title, re.I) and re.search(professional, title, re.I):
        return True, "professional_ai_use"
    return False, "no_explicit_work_context_in_title"


def discover(client, config):
    origins = defaultdict(set)
    for query in config["queries"]:
        for order in config["orders"]:
            token, count = None, 0
            while count < config["max_results_per_query_order"]:
                params = {"part": "snippet", "type": "video", "q": query, "order": order,
                          "publishedAfter": config["published_after"], "publishedBefore": config["published_before"],
                          "relevanceLanguage": "en", "maxResults": min(50, config["max_results_per_query_order"] - count),
                          "fields": "nextPageToken,items(id/videoId)"}
                if token:
                    params["pageToken"] = token
                result = client.get("search", params)["response"]
                items = result.get("items", [])
                for item in items:
                    if item.get("id", {}).get("videoId"):
                        origins[item["id"]["videoId"]].add(f"{query}|{order}")
                count += len(items)
                token = result.get("nextPageToken")
                if not items or not token:
                    break
    videos, ids = [], sorted(origins)
    for start in range(0, len(ids), 50):
        record = client.get("videos", {"part": "snippet,statistics", "id": ",".join(ids[start:start + 50]),
                                      "fields": "items(id,snippet(channelId,channelTitle,title,description,publishedAt),statistics(commentCount))"})
        for item in record["response"].get("items", []):
            snippet, stats = item["snippet"], item.get("statistics", {})
            allowed, reason = eligibility(snippet["title"], snippet.get("description", ""))
            count = int(stats["commentCount"]) if "commentCount" in stats else None
            if not config["published_after"] <= snippet["publishedAt"] < config["published_before"]:
                allowed, reason = False, "outside_video_period"
            if count is None or count < config["minimum_english_comments_per_video"]:
                allowed, reason = False, "insufficient_or_missing_total_comments"
            videos.append({"video_id": item["id"], "channel_id": snippet["channelId"], "channel_title": snippet.get("channelTitle"), "title": snippet["title"],
                           "description": snippet.get("description", ""), "video_published_at": snippet["publishedAt"],
                           "total_comments_at_discovery": count, "metadata_observed_at": record["collected_at"],
                           "query_origins": ";".join(sorted(origins[item["id"]])), "metadata_eligible": allowed,
                           "eligibility_reason": reason, "harvest_status": "not_started", "selected": False})
    return sorted(videos, key=lambda row: row["video_id"])


def channel_order(videos, seed):
    groups = defaultdict(list)
    for video in sorted(videos, key=lambda row: row["video_id"]):
        if video["metadata_eligible"]:
            groups[video["channel_id"]].append(video)
    rng = random.Random(seed)
    channels = sorted(groups)
    rng.shuffle(channels)
    for channel in channels:
        rng.shuffle(groups[channel])
    for position in range(max((len(group) for group in groups.values()), default=0)):
        for channel in channels:
            if position < len(groups[channel]):
                yield groups[channel][position]


def harvest(client, video, config):
    rows, token, seen = [], None, set()
    for page in range(config["max_pages_per_video"]):
        params = {"part": "snippet", "videoId": video["video_id"], "maxResults": 100,
                  "order": "time", "textFormat": "plainText",
                  "fields": "nextPageToken,items(snippet(totalReplyCount,topLevelComment(id,snippet(textOriginal,textDisplay,publishedAt,likeCount))))"}
        if token:
            params["pageToken"] = token
        try:
            record = client.get("commentThreads", params)
        except APIError as error:
            if error.reason in ("commentsDisabled", "videoNotFound", "forbidden"):
                return [], error.reason
            raise
        result = record["response"]
        for item in result.get("items", []):
            thread = item["snippet"]
            top = thread["topLevelComment"]
            snippet = top["snippet"]
            if top["id"] in seen:
                continue
            seen.add(top["id"])
            rows.append({"comment_id": top["id"], "video_id": video["video_id"], "channel_id": video["channel_id"],
                         "text_original": snippet.get("textOriginal", snippet.get("textDisplay")),
                         "comment_published_at": snippet.get("publishedAt"), "video_published_at": video["video_published_at"],
                         "like_count": snippet.get("likeCount"), "total_reply_count": thread.get("totalReplyCount"),
                         "observed_at": record["collected_at"]})
        token = result.get("nextPageToken")
        write_json(client.run / "checkpoints" / f"{video['video_id']}.json",
                   {"pages": page + 1, "complete": not bool(token), "next_page_token": token,
                    "unique_comments": len(rows), "last_observed_at": record["collected_at"]})
        if not token:
            return rows, "complete"
    return [], "incomplete_page_budget"


def prepare_rows(rows, config, predict):
    eligible, counts = [], Counter()
    for row in rows:
        counts["raw_unique_comments"] += 1
        text = row["text_original"]
        try:
            posted, uploaded = timestamp(row["comment_published_at"]), timestamp(row["video_published_at"])
        except (TypeError, ValueError, AttributeError):
            counts["invalid_timestamp"] += 1
            continue
        if not isinstance(text, str) or not text.strip():
            counts["empty_text"] += 1
            continue
        if any(value is not None and (not isinstance(value, int) or value < 0)
               for value in (row["like_count"], row["total_reply_count"])):
            counts["invalid_engagement"] += 1
            continue
        delay = (posted - uploaded).total_seconds() / 3600
        if not 0 <= delay < config["comment_window_hours"]:
            counts["outside_comment_window"] += 1
            continue
        counts["valid_in_window"] += 1
        language, score = predict(" ".join(text.split()))
        if language != "en" or score < config["language_threshold"]:
            counts["non_english_or_uncertain"] += 1
            continue
        counts["eligible_english"] += 1
        normalized = " ".join(text.split())
        eligible.append({**row, "delay_hours": delay, "word_count": len(text.split()),
                         "language": language, "language_score": score,
                         "duplicate_text_group": hashlib.sha256(normalized.encode()).hexdigest(),
                         "engagement_missing": row["like_count"] is None or row["total_reply_count"] is None})
    return sorted(eligible, key=lambda row: row["comment_id"]), counts


def sample_rows(rows, video_id, config):
    seed = int(hashlib.sha256(f"{config['seed']}|{video_id}".encode()).hexdigest(), 16)
    chosen = random.Random(seed).sample(sorted(rows, key=lambda row: row["comment_id"]),
                                       min(len(rows), config["max_sample_per_video"]))
    return sorted(chosen, key=lambda row: row["comment_id"])


def language_model(config, models, offline=False):
    import fasttext
    models.mkdir(parents=True, exist_ok=True)
    path = models / "lid.176.bin"
    if not path.exists():
        if offline:
            raise RuntimeError("Offline replay requires the documented fastText model")
        temporary = path.with_suffix(".download")
        with requests.get(config["language_model_url"], stream=True, timeout=60) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    handle.write(chunk)
        temporary.replace(path)
    model = fasttext.load_model(str(path))
    def predict(text):
        labels, scores = model.predict(text or " ", k=1)
        return labels[0].removeprefix("__label__"), float(scores[0])
    return predict, digest(path)


def collect(client, config, videos, predict):
    selected, totals, channels = [], Counter(), Counter()
    for video in channel_order(videos, config["seed"]):
        if channels[video["channel_id"]] >= config["max_videos_per_channel"]:
            video["harvest_status"] = "channel_cap"
            continue
        print(f"Harvest {video['video_id']} | selected {len(channels)} channels / {len(selected)} comments", flush=True)
        raw, status = harvest(client, video, config)
        video["harvest_status"] = status
        if status != "complete":
            continue
        rows, counts = prepare_rows(raw, config, predict)
        totals.update(counts)
        video["raw_unique_comments"] = len(raw)
        video["eligible_english_comments"] = len(rows)
        if len(rows) < config["minimum_english_comments_per_video"]:
            video["eligibility_reason"] = "insufficient_english_in_window"
            continue
        chosen = sample_rows(rows, video["video_id"], config)
        video["selected"], video["sample_comments"] = True, len(chosen)
        channels[video["channel_id"]] += 1
        selected.extend(chosen)
        if sum(channels.values()) >= config["target_videos"]:
            break
    return sorted(selected, key=lambda row: (row["video_id"], row["comment_id"])), dict(totals)


def outputs(run, config, videos, rows, counts, model_hash):
    processed, evidence = run / "processed", run / "evidence"
    processed.mkdir(exist_ok=True)
    evidence.mkdir(exist_ok=True)
    pd.DataFrame(videos).to_csv(processed / "video_manifest.csv", index=False)
    public_schema = {}
    if rows:
        frame = pd.DataFrame(rows)
        for column in ("like_count", "total_reply_count"):
            frame[column] = frame[column].astype("Int64")
        frame.to_parquet(processed / "comments.parquet", index=False)
        frame.to_csv(processed / "comments.csv", index=False)
        public_schema = {name: str(dtype) for name, dtype in frame.dtypes.items()}
    chosen = [video for video in videos if video["selected"]]
    channel_counts = Counter(video["channel_id"] for video in chosen)
    missing = sum(row["engagement_missing"] for row in rows)
    observed = sorted(row["observed_at"] for row in rows)
    report = {"protocol_version": config["protocol_version"], "target_videos": config["target_videos"],
              "discovered_videos": len(videos), "metadata_eligible_videos": sum(video["metadata_eligible"] for video in videos),
              "harvest_attempts": sum(video["harvest_status"] not in ("not_started", "channel_cap") for video in videos),
              "selected_videos": len(chosen), "selected_channels": len(channel_counts), "selected_comments": len(rows),
              "target_met": len(chosen) == config["target_videos"], "filter_counts_across_completed_harvests": counts,
              "selected_contexts": dict(Counter(video["eligibility_reason"] for video in chosen)),
              "comments_per_video": {video["video_id"]: video["sample_comments"] for video in chosen},
              "missing_engagement_rows": missing,
              "duplicate_selected_ids": len(rows) - len({row["comment_id"] for row in rows}),
              "repeated_text_rows": len(rows) - len({row["duplicate_text_group"] for row in rows}),
              "observation_start": observed[0] if observed else None, "observation_end": observed[-1] if observed else None,
              "max_selected_videos_per_channel": max(channel_counts.values(), default=0),
              "minimum_selected_comments_per_video": min((video["sample_comments"] for video in chosen), default=0),
              "maximum_selected_comments_per_video": max((video["sample_comments"] for video in chosen), default=0),
              "selected_delay_min_hours": min((row["delay_hours"] for row in rows), default=None),
              "selected_delay_max_hours": max((row["delay_hours"] for row in rows), default=None),
              "api_request_attempts": len((run / "requests.jsonl").read_text().splitlines()) if (run / "requests.jsonl").exists() else 0,
              "environment": {"python": sys.version.split()[0], **{name: importlib.metadata.version(name)
                              for name in ("requests", "pandas", "numpy", "pyarrow", "fasttext-wheel")}},
              "language_model_sha256": model_hash, "collector_sha256": digest(Path(__file__)),
              "config_sha256": digest(run / "config.json"),
              "processed_sha256": {path.name: digest(path) for path in sorted(processed.iterdir()) if path.is_file()},
              "scope": "collection_and_preparation_only_no_DA_predictions"}
    write_json(evidence / "collection_report.json", report)
    write_json(evidence / "dataset_schema.json", public_schema)
    write_json(evidence / "raw_manifest.json", [{"path": str(path.relative_to(run)), "sha256": digest(path)}
                                                for path in sorted((run / "raw").rglob("*.json"))])
    print(json.dumps({key: report[key] for key in ("discovered_videos", "metadata_eligible_videos", "selected_videos",
                                                 "selected_channels", "selected_comments", "target_met")}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["discover", "collect", "replay"])
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    saved = run / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != config:
        raise RuntimeError("Configuration changed; choose a new run directory")
    write_json(saved, config)
    load_dotenv(args.env)
    client = Client(run, config, os.getenv("YOUTUBE_API_KEY") or os.getenv("YT_API_KEY"), args.command == "replay")
    videos = discover(client, config)
    pd.DataFrame(videos).to_csv(run / "candidates.csv", index=False)
    print(f"Discovery: {len(videos)} videos, {sum(v['metadata_eligible'] for v in videos)} metadata eligible", flush=True)
    if args.command == "discover":
        return
    predict, model_hash = language_model(config, ROOT / "models", client.offline)
    try:
        rows, counts = collect(client, config, videos, predict)
    except APIError as error:
        write_json(run / "interruption.json", {"at": utc(), "status": error.status, "reason": error.reason,
                                               "action": "resume_same_run_after_cause_resolved"})
        raise
    outputs(run, config, videos, rows, counts, model_hash)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, requests.RequestException) as error:
        message = str(error) if isinstance(error, RuntimeError) else type(error).__name__
        print(message, file=sys.stderr)
        sys.exit(1)
