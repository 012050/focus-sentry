"""인터넷(CC 라이선스) 이미지 다운로드 → data/processed/<클래스>/ (224×224).

소스:
    1순위 Wikimedia Commons API (키 불필요, CC 라이선스)
    2순위 Openverse API (키 불필요, CC 라이선스 집계)

출력:
    data/processed/<클래스>/NNNNNN.jpg   (224×224 리사이즈)
    data/sources.csv                     (class, file, source, url, license) — 보고서용 출처 기록

사용법:
    python scripts/download_web.py                 # 클래스당 350장
    python scripts/download_web.py --target 50     # 소량 테스트
"""
import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CLASSES, IMG_DIR, IMG_SIZE, ROOT

UA = "focus-sentry-classproject/1.0 (Korean university embedded systems final project; contact: team3)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"

# 클래스별 검색 키워드 (Commons는 영어 검색이 효과적)
# 스크린샷 검증: "person+laptop+desk"(focusing), "empty classroom/empty chair laptop desk"(absent)
KEYWORDS = {
    "focusing": [
        "student using laptop", "person using laptop at desk",
        "man using laptop at desk", "woman using laptop at desk",
        "student reading book at desk", "person writing at desk",
        "studying at desk with laptop", "student studying library",
        "person reading book library", "writing notes at desk",
    ],
    "phone": [
        "person using smartphone at desk", "man using smartphone",
        "woman using smartphone", "looking at phone at table",
        "using phone at desk", "texting on phone at table",
        "person holding smartphone hands", "checking phone at desk",
    ],
    "absent": [
        "empty classroom", "empty desk with laptop",
        "empty chair laptop desk", "empty office desk",
        "vacant seat classroom", "empty school desk",
        "desk with laptop no person", "empty study room",
    ],
    "drowsy": [
        "sleeping at desk", "asleep at desk", "napping at desk",
        "student asleep at desk", "head down desk sleeping",
        "sleeping in classroom", "student sleeping on desk",
        "dozing at table", "sleeping student head down",
        "asleep at table head down", "napping student",
    ],
}


def http_get_json(url: str, params: dict | None = None) -> dict:
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get_bytes(url: str) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()
    except Exception:
        return None


def search_commons(keyword: str, limit: int):
    """Commons 검색 → (page_title, thumb_url, license) 생성기."""
    offset = 0
    while offset < limit:
        batch = min(50, limit - offset)
        data = http_get_json(COMMONS_API, {
            "action": "query", "format": "json",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {keyword}",
            "gsrlimit": batch, "gsroffset": offset, "gsrnamespace": 6,
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata",
            "iiurlwidth": 640,
        })
        pages = data.get("query", {}).get("pages", {})
        for p in pages.values():
            ii = p.get("imageinfo", [{}])[0]
            url = ii.get("thumburl") or ii.get("url")
            w, h = ii.get("width", 0), ii.get("height", 0)
            if not url or min(w, h) < 400:
                continue
            lic = ii.get("extmetadata", {}).get(
                "LicenseShortName", {}).get("value", "?")
            yield p.get("title", "?"), url, lic
        offset += batch
        cont = data.get("continue")
        if not cont:
            break
        offset = cont.get("gsroffset", offset)
        time.sleep(0.2)


def search_openverse(keyword: str, limit: int):
    """Openverse 검색 → (title, url, license) 생성기."""
    offset = 0
    while offset < limit:
        batch = min(100, limit - offset)
        data = http_get_json(OPENVERSE_API, {
            "q": keyword, "page_size": batch, "page": offset // 100 + 1,
        })
        for r in data.get("results", []):
            url = r.get("thumbnail") or r.get("url")
            if not url:
                continue
            yield r.get("title", "?"), url, f"CC {r.get('license', '?')}"
        if data.get("next") is None:
            break
        offset += batch
        time.sleep(0.5)


def download_image(url: str, dest: Path) -> str | None:
    """다운로드 → 224×224 저장. 성공 시 콘텐츠 해시, 실패 None."""
    raw = http_get_bytes(url)
    if not raw:
        return None
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 200:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    dest.write_bytes(buf.tobytes())
    return hashlib.md5(buf.tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=350,
                    help="클래스당 목표 장수")
    args = ap.parse_args()

    sources_path = ROOT / "data" / "sources.csv"
    new_rows = []
    seen_hashes: set[str] = set()

    # 기존 sources.csv에서 이미 다운로드한 해시 복원 (재실행 안전)
    if sources_path.exists():
        import csv as _csv
        with open(sources_path, newline="", encoding="utf-8-sig") as f:
            for row in _csv.DictReader(f):
                if row.get("file") and (IMG_DIR / row["class"] / row["file"]).exists():
                    seen_hashes.add(row.get("hash", ""))

    for cls in CLASSES:
        dest_dir = IMG_DIR / cls
        dest_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(dest_dir.glob("*.jpg"))
        if len(existing) >= args.target:
            print(f"[{cls}] 이미 {len(existing)}장 목표 달성 — 스킵")
            continue

        idx = len(existing)
        got = 0
        print(f"\n[{cls}] 기존 {len(existing)}장 → {args.target}장까지 다운로드")

        # 1순위 Commons, 2순위 Openverse
        for source_name, searcher in (
            ("commons", lambda kw: search_commons(kw, args.target)),
            ("openverse", lambda kw: search_openverse(kw, args.target)),
        ):
            for kw in KEYWORDS[cls]:
                if len(list(dest_dir.glob("*.jpg"))) >= args.target:
                    break
                try:
                    items = list(searcher(kw))
                except Exception as e:
                    print(f"  검색 실패 ({source_name} '{kw}'): {e}")
                    continue
                for title, url, lic in items:
                    if len(list(dest_dir.glob("*.jpg"))) >= args.target:
                        break
                    fname = f"{idx:06d}.jpg"
                    h = download_image(url, dest_dir / fname)
                    if h is None or h in seen_hashes:
                        (dest_dir / fname).unlink(missing_ok=True)
                        continue
                    seen_hashes.add(h)
                    new_rows.append({
                        "class": cls, "file": fname, "source": source_name,
                        "page": title, "url": url, "license": lic,
                        "hash": h,
                    })
                    idx += 1
                    got += 1
                    if got % 25 == 0:
                        print(f"  +{got}장 ({source_name} '{kw}')")
                    time.sleep(0.12)  # 정중하게

        total = len(list(dest_dir.glob("*.jpg")))
        flag = "OK" if total >= args.target else f"!! 목표 미달 ({total}장)"
        print(f"[{cls}] 완료: {total}장  {flag}")

    if new_rows:
        write_header = not sources_path.exists()
        with open(sources_path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=[
                "class", "file", "source", "page", "url", "license", "hash"])
            if write_header:
                w.writeheader()
            w.writerows(new_rows)
        print(f"\n출처 기록 추가: {len(new_rows)}건 → {sources_path.name}")

    print("\n클래스별 최종 이미지 수:")
    for cls in CLASSES:
        n = len(list((IMG_DIR / cls).glob("*.jpg")))
        print(f"  {cls:<10} {n:>5}장")


if __name__ == "__main__":
    main()
