import argparse
import csv
import io
import json
import re
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
ASPECTS = ("성능·버그", "플레이", "콘텐츠", "스토리·연출", "운영")
SCHEMA_VERSION = 3
DEFAULT_MODEL = ROOT / "klue-v3-experiment-e" / "model"
SENTIMENTS = ("positive", "negative", "mixed")
NAMES = {"1091500": "Cyberpunk 2077", "949230": "Cities: Skylines II"}


def parse_app_id(value):
    value = str(value).strip()
    if value.isdecimal() and 0 < int(value) <= 4294967295:
        return str(int(value))
    match = re.fullmatch(
        r"https?://store\.steampowered\.com/app/(\d+)(?:[/?#].*)?", value, re.IGNORECASE
    )
    if match and 0 < int(match[1]) <= 4294967295:
        return str(int(match[1]))
    raise ValueError("Steam 게임 URL 또는 숫자 App ID를 입력해 주세요.")


def count_limit(value):
    try:
        count = int(value)
    except (ValueError, TypeError):
        raise ValueError("리뷰 수는 1~1,000 사이의 정수로 입력해 주세요.") from None
    if not 1 <= count <= 1000:
        raise ValueError("리뷰 수는 1~1,000 사이로 입력해 주세요.")
    return count


def summarize(reviews):
    result = []
    for aspect in ASPECTS:
        counts = Counter(r["aspects"][aspect]["label"] for r in reviews)
        total = sum(counts[label] for label in SENTIMENTS)
        result.append({
            "aspect": aspect, "mentioned": total,
            **{label: counts[label] for label in SENTIMENTS},
            "ratios": {label: round(100 * counts[label] / total, 2) if total else 0
                       for label in SENTIMENTS},
        })
    return result


class AnalysisService:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.device = "준비 중"
        self.training_reviews = None
        if model_path.resolve() == DEFAULT_MODEL.resolve():
            manifest = ROOT / "dataset-experiments-v3" / "split-manifest.json"
            if manifest.exists():
                data = json.loads(manifest.read_text(encoding="utf-8"))
                self.training_reviews = data.get("splits", {}).get("train-e.csv", {}).get("reviews")
        self.jobs = {}
        self.game_names = dict(NAMES)
        self.search_cache = {}
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1)

    def update(self, job_id, **changes):
        with self.lock:
            self.jobs[job_id].update(changes)

    def search_games(self, query):
        query = query.strip()
        if len(query) > 80:
            raise ValueError("게임 이름은 80자 이내로 입력해 주세요.")
        if len(query) < 2:
            return []
        key = query.casefold()
        with self.lock:
            cached = self.search_cache.get(key)
            if cached and time.monotonic() - cached[0] < 300:
                return cached[1]
        # Steam lists these titles in English even on its Korean storefront.
        term = re.sub(r"사이버\s*펑크", "Cyberpunk", query, flags=re.IGNORECASE)
        term = re.sub(r"시티즈(?:\s*스카이\s*라인)?", "Cities Skylines", term)
        if re.fullmatch(r"Cities Skylines\s*2", term, re.IGNORECASE):
            term = "Cities Skylines II"
        url = "https://store.steampowered.com/api/storesearch/?" + urlencode(
            {"term": term, "l": "koreana", "cc": "KR"}
        )
        try:
            with urlopen(url, timeout=12) as response:
                data = json.load(response)
        except (URLError, TimeoutError, OSError, ValueError) as error:
            raise RuntimeError("Steam 게임 검색에 연결하지 못했습니다. 잠시 후 다시 검색해 주세요.") from error
        games = [
            {"app_id": str(item["id"]), "name": item["name"], "image": item.get("tiny_image", "")}
            for item in data.get("items", [])
            if item.get("type") == "app" and not item.get("streamingvideo")
        ][:10]
        with self.lock:
            if len(self.search_cache) >= 64:
                del self.search_cache[next(iter(self.search_cache))]
            self.search_cache[key] = (time.monotonic(), games)
            for game in games:
                self.game_names[game["app_id"]] = game["name"]
            while len(self.game_names) > 512:
                oldest = next(key for key in self.game_names if key not in NAMES)
                del self.game_names[oldest]
        return games

    def submit(self, payload):
        mode = payload.get("mode", "steam")
        if mode not in ("steam", "text"):
            raise ValueError("지원하지 않는 입력 방식입니다.")
        count = count_limit(payload.get("count", 500))
        if mode == "steam":
            payload["app_id"] = parse_app_id(payload.get("app_id", ""))
        if mode == "text":
            text = payload.get("text", "")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("분석할 리뷰를 입력해 주세요.")
            if len(text) > 20000:
                raise ValueError("리뷰 문장은 20,000자 이내로 입력해 주세요.")
        job_id = uuid.uuid4().hex
        with self.lock:
            if sum(j["status"] in ("queued", "running") for j in self.jobs.values()) >= 3:
                raise ValueError("분석 대기열이 찼습니다. 진행 중인 분석이 끝난 뒤 다시 시도해 주세요.")
            for old_id in list(self.jobs):
                if len(self.jobs) < 10:
                    break
                if self.jobs[old_id]["status"] in ("completed", "failed"):
                    del self.jobs[old_id]
            self.jobs[job_id] = dict(id=job_id, status="queued", progress=0, message="분석 대기 중")
        self.executor.submit(self.run, job_id, {**payload, "mode": mode, "count": count})
        return job_id

    def snapshot(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            return dict(job) if job else None

    def load_model(self, job_id):
        if self.model is not None:
            return
        self.update(job_id, message="학습된 BERT를 불러오는 중", progress=15)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not (self.model_path / "config.json").exists():
            raise ValueError(f"모델 폴더를 찾을 수 없습니다. {self.model_path}")
        tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path, local_files_only=True
        )
        required = {"positive", "negative", "mixed", "not_mentioned"}
        if set(model.config.id2label.values()) != required or tuple(
            getattr(model.config, "review_aspects", [])
        ) != ASPECTS or getattr(model.config, "review_schema_version", None) != SCHEMA_VERSION:
            raise ValueError("성능·버그 / 플레이 / 콘텐츠 / 스토리·연출 / 운영으로 학습한 v3 모델을 선택해 주세요.")
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model.to(self.device).eval()
        self.tokenizer, self.model = tokenizer, model

    def steam_reviews(self, job_id, app_id, count):
        reviews, seen, cursor = [], set(), "*"
        for page in range(max(10, (count + 99) // 100 + 5)):
            params = dict(appid=int(app_id), languages=["koreana"], filter=1,
                          purchase_type=1, num_per_page=min(100, count - len(reviews)), cursor=cursor)
            url = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/?" + urlencode(
                {"input_json": json.dumps(params)}
            )
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=20) as response:
                        data = json.load(response)
                    break
                except HTTPError as error:
                    if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                        raise ValueError(f"Steam API 오류가 발생했습니다. HTTP {error.code}") from error
                    time.sleep(2 ** attempt)
                except (URLError, TimeoutError, OSError) as error:
                    if attempt == 2:
                        raise ValueError("Steam에 연결하지 못했습니다. 네트워크 연결을 확인해 주세요.") from error
                    time.sleep(2 ** attempt)
            data = data.get("response", data)
            batch = data.get("reviews", [])
            for review in batch:
                review_id = str(review["recommendationid"])
                if review_id in seen or not review["review"].strip():
                    continue
                seen.add(review_id)
                author_id = review.get("author", {}).get("steamid")
                reviews.append(dict(
                    review_id=review_id, text=review["review"], voted_up=review.get("voted_up"),
                    timestamp_created=review.get("timestamp_created"),
                    review_url=f"https://steamcommunity.com/profiles/{author_id}/recommended/{app_id}/"
                    if author_id else "",
                ))
                if len(reviews) == count:
                    break
            self.update(job_id, message=f"Steam 리뷰 수집 중 · {len(reviews)} / {count}개",
                        progress=round(12 * len(reviews) / count))
            if len(reviews) >= count or not batch or not data.get("cursor") or data["cursor"] == cursor:
                break
            cursor = data["cursor"]
            time.sleep(0.3)
        if not reviews:
            raise ValueError("이 게임에서 한국어 리뷰를 찾지 못했습니다. App ID를 확인해 주세요.")
        return reviews

    def chunks(self, text):
        passages = re.split(r"\n+|(?<=[.!?。！？])\s+", text)
        for passage in passages:
            passage = passage.strip()
            if not passage:
                continue
            offsets = self.tokenizer(
                passage, add_special_tokens=False, return_offsets_mapping=True, truncation=False
            )["offset_mapping"]
            for start in range(0, len(offsets), 220):
                window = offsets[start:start + 220]
                chunk = passage[window[0][0]:window[-1][1]].strip()
                if chunk:
                    yield chunk

    def analyze(self, job_id, reviews):
        import torch

        evidence = [{a: [] for a in ASPECTS} for _ in reviews]
        passages = [(i, chunk) for i, r in enumerate(reviews) for chunk in self.chunks(r["text"])]
        inputs = [(i, text, aspect) for i, text in passages for aspect in ASPECTS]
        for start in range(0, len(inputs), 24):
            batch = inputs[start:start + 24]
            tokens = self.tokenizer(
                [b[1] for b in batch], [b[2] for b in batch], padding=True,
                truncation="only_first", max_length=256, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                scores, predictions = self.model(**tokens).logits.softmax(-1).max(-1)
            for (i, text, aspect), label_id, score in zip(
                batch, predictions.tolist(), scores.tolist()
            ):
                label = self.model.config.id2label[label_id]
                if label != "not_mentioned":
                    evidence[i][aspect].append(dict(text=text, label=label, score=round(score, 4)))
            completed = min(start + len(batch), len(inputs))
            self.update(job_id, progress=20 + round(78 * completed / max(len(inputs), 1)),
                        message=f"BERT 분석 중 · {completed:,} / {len(inputs):,}개 항목 조합")
        analyzed = []
        for review, predictions in zip(reviews, evidence):
            aspects = {}
            for aspect, items in predictions.items():
                labels = {item["label"] for item in items}
                if "mixed" in labels or {"positive", "negative"} <= labels:
                    label = "mixed"
                elif "negative" in labels:
                    label = "negative"
                elif "positive" in labels:
                    label = "positive"
                else:
                    label = "not_mentioned"
                # Retain evidence for both polarities when an aspect has mixed feedback.
                selected = []
                for polarity in SENTIMENTS:
                    selected.extend(sorted(
                        (item for item in items if item["label"] == polarity),
                        key=lambda item: item["score"], reverse=True
                    )[:2])
                aspects[aspect] = dict(label=label, evidence=selected)
            analyzed.append({**review, "aspects": aspects})
        return analyzed, len(passages)

    def run(self, job_id, payload):
        started = time.monotonic()
        try:
            self.update(job_id, status="running", message="리뷰 준비 중")
            mode, count = payload["mode"], payload["count"]
            app_id = None
            if mode == "steam":
                app_id = payload["app_id"]
                with self.lock:
                    title = self.game_names.get(app_id, f"Steam App {app_id}")
                reviews = self.steam_reviews(job_id, app_id, count)
                source = "Steam 최신 한국어 리뷰"
            else:
                title, source = "직접 입력한 리뷰", "직접 입력"
                reviews = [dict(review_id="manual", text=payload["text"].strip(), review_url="")]
            self.load_model(job_id)
            reviews, passage_count = self.analyze(job_id, reviews)
            result = dict(
                title=title, app_id=app_id, source=source, requested_count=count,
                review_count=len(reviews), passage_count=passage_count, device=self.device,
                elapsed_seconds=round(time.monotonic() - started, 1),
                model=str(self.model_path.relative_to(ROOT)) if self.model_path.is_relative_to(ROOT) else str(self.model_path),
                schema_version=SCHEMA_VERSION, training_reviews=self.training_reviews,
                categories=summarize(reviews), reviews=reviews,
                generated_at=time.time(),
            )
            self.update(job_id, status="completed", message="분석 완료", progress=100, result=result)
        except Exception as error:
            self.update(job_id, status="failed", message=str(error), progress=0)
            import traceback
            traceback.print_exc()


class Handler(BaseHTTPRequestHandler):
    service = None

    def send_bytes(self, content, mime, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, data, status=200):
        self.send_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8", status)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/games":
            query = parse_qs(urlparse(self.path).query).get("q", [""])[0]
            try:
                return self.send_json({"games": self.service.search_games(query)})
            except ValueError as error:
                return self.send_json({"error": str(error)}, 400)
            except RuntimeError as error:
                return self.send_json({"error": str(error)}, 502)
        if path == "/api/health":
            return self.send_json(dict(
                model_available=(self.service.model_path / "config.json").exists(),
                model_loaded=self.service.model is not None, device=self.service.device,
                model_path=str(self.service.model_path), aspects=ASPECTS,
                schema_version=SCHEMA_VERSION, training_reviews=self.service.training_reviews,
                labels=[*SENTIMENTS, "not_mentioned"]
            ))
        if path.startswith("/api/jobs/"):
            job = self.service.snapshot(path.rsplit("/", 1)[-1])
            return self.send_json(job if job else {"error": "분석을 찾지 못했습니다."},
                                  200 if job else 404)
        if path.startswith("/api/export/"):
            job = self.service.snapshot(path.rsplit("/", 1)[-1])
            if not job or job["status"] != "completed":
                return self.send_json({"error": "완료된 분석을 선택해 주세요."}, 404)
            buffer = io.StringIO(newline="")
            writer = csv.writer(buffer)
            writer.writerow(["review_id", "text", "aspect", "label", "evidence"])
            for review in job["result"]["reviews"]:
                for aspect, item in review["aspects"].items():
                    values = [review["review_id"], review["text"], aspect, item["label"],
                              "\n".join(e["text"] for e in item["evidence"])]
                    # Prefix spreadsheet formula triggers in user-authored review text.
                    writer.writerow(["'" + str(v) if str(v).startswith(("=", "+", "-", "@"))
                                     else v for v in values])
            return self.send_bytes(buffer.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8",
                                   filename="review-analysis.csv")
        files = {"/": ("index.html", "text/html; charset=utf-8"),
                 "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                 "/style.css": ("style.css", "text/css; charset=utf-8")}
        if path not in files:
            return self.send_json({"error": "페이지를 찾지 못했습니다."}, 404)
        filename, mime = files[path]
        self.send_bytes((STATIC / filename).read_bytes(), mime)

    def do_POST(self):
        if self.path != "/api/jobs":
            return self.send_json({"error": "경로를 찾지 못했습니다."}, 404)
        # Browser requests must originate from this local service.
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            return self.send_json({"error": "허용되지 않은 요청입니다."}, 403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 100000:
                raise ValueError("입력 크기가 너무 크거나 비어 있습니다.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("요청 형식을 확인해 주세요.")
            job_id = self.service.submit(payload)
            self.send_json({"id": job_id}, 202)
        except (ValueError, UnicodeDecodeError) as error:
            self.send_json({"error": str(error)}, 400)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    Handler.service = AnalysisService(args.model.resolve())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"ReviewScope running at http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        Handler.service.executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
