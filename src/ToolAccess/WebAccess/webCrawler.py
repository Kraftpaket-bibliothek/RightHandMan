from asyncio import subprocess
from html.parser import HTMLParser
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Dict, List, Optional
import urllib.parse
import urllib.request
import wave


# ================== Standalone Functions ==================
def search_web_pages(keyword: str, max_results: int = 5) -> List[str]:
    """Searches for web pages matching a keyword using Playwright and returns result URLs."""
    from playwright.sync_api import sync_playwright

    query = urllib.parse.quote_plus(keyword)
    url = f"https://www.bing.com/search?q={query}"
    results: List[str] = []
    seen = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=15000)
        page.wait_for_selector("li.b_algo h2 a", state="attached", timeout=10000)
        for link in page.locator("li.b_algo h2 a").all():
            href = link.get_attribute("href")
            if href and href.startswith("http") and href not in seen:
                seen.add(href)
                results.append(href)
                if len(results) >= max_results:
                    break
        browser.close()
    return results


def extract_web_pages(urls: List[str]) -> List[Dict[str, str]]:
    from playwright.sync_api import sync_playwright

    pages: List[Dict[str, str]] = []
    if not urls:
        return pages

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        for url in urls:
            page.goto(url, wait_until="networkidle", timeout=20000)
            pages.append({"url": page.url, "html": page.content()})
        browser.close()
    return pages


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            stripped = data.strip()
            if stripped:
                self._chunks.append(stripped)

    def get_text(self) -> str:
        return " ".join(self._chunks)


def clean_and_convert_to_text(raw_html: str) -> str:
    parser = _TextExtractor()
    parser.feed(raw_html)
    return re.sub(r"\s+", " ", parser.get_text()).strip()


def extract_video_to_text(video_url: str, model_path: Optional[str] = None) -> str:
    """Downloads a video, extracts 16kHz mono audio via ffmpeg, and transcribes it with Vosk."""
    vosk_model = model_path or os.environ.get("VOSK_MODEL_PATH", "")
    if not vosk_model:
        raise RuntimeError("VOSK_MODEL_PATH is required for extract_video_to_text().")

    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = Path(tmpdir) / "video.mp4"
        wav_path = Path(tmpdir) / "audio.wav"

        urllib.request.urlretrieve(video_url, str(video_path))
        subprocess.run( # type: ignore
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(wav_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        import json
        from vosk import KaldiRecognizer, Model  # type: ignore

        model = Model(vosk_model)
        rec = KaldiRecognizer(model, 16000)
        parts: List[str] = []

        with wave.open(str(wav_path), "rb") as wf:
            while True:
                data = wf.readframes(4000)
                if not data:
                    break
                if rec.AcceptWaveform(data):
                    res = json.loads(rec.Result())
                    if res.get("text"):
                        parts.append(res["text"])
            final_res = json.loads(rec.FinalResult())
            if final_res.get("text"):
                parts.append(final_res["text"])

        return " ".join(parts).strip()


# ================== Base Crawler Class ==================
class webCrawler:

    def __init__(self) -> None:
        self._plugins: Dict[str, Callable[..., Any]] = {}

    def register_plugin(self, name: str, fn: Callable[..., Any]) -> None:
        """Plugs a function into the crawler under the given capability name."""
        self._plugins[name] = fn

    def has_plugin(self, name: str) -> bool:
        """Returns True if a plugin is currently registered."""
        return name in self._plugins

    def execute_plugin(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Executes a registered plugin by name."""
        if name not in self._plugins:
            raise KeyError(f"Plugin '{name}' is not enabled on this webCrawler instance.")
        return self._plugins[name](*args, **kwargs)

    def run(self, target: str, max_results: int = 5) -> Dict[str, Any]:
        """Runs the enabled pipeline stages in order."""
        result: Dict[str, Any] = {"target": target, "urls": [], "pages": [], "texts": [], "video_text": None}

        if self.has_plugin("search_web_pages"):
            result["urls"] = self.execute_plugin("search_web_pages", target, max_results)
        elif target.startswith("http"):
            result["urls"] = [target]

        if self.has_plugin("extract_web_pages") and result["urls"]:
            result["pages"] = self.execute_plugin("extract_web_pages", result["urls"])

        if self.has_plugin("clean_and_convert_to_text") and result["pages"]:
            result["texts"] = [
                {"url": p["url"], "text": self.execute_plugin("clean_and_convert_to_text", p["html"])}
                for p in result["pages"]
            ]

        if self.has_plugin("extract_video_to_text"):
            result["video_text"] = self.execute_plugin("extract_video_to_text", target)

        return result


# ================== Interface / Assembler Class ==================
class WebCrawlerAssembler:
    def __init__(self) -> None:
        self._registry: Dict[str, Callable[..., Any]] = {
            "search_web_pages": search_web_pages,
            "extract_web_pages": extract_web_pages,
            "clean_and_convert_to_text": clean_and_convert_to_text,
            "extract_video_to_text": extract_video_to_text,
        }

    def register_capability(self, tool_name: str, fn: Callable[..., Any]) -> None:
        self._registry[tool_name] = fn

    def assemble(self, bert_tool_selection: Dict[str, Any]) -> webCrawler:
        crawler = webCrawler()
        selected = bert_tool_selection.get("selected_tools", [])
        enabled_names = {
            t["name"] if isinstance(t, dict) else str(t)
            for t in selected
        }
        for name in enabled_names:
            if name in self._registry:
                crawler.register_plugin(name, self._registry[name])
        return crawler
