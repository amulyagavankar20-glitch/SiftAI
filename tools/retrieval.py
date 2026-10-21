import io
from collections import OrderedDict
from typing import Any, Dict

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from schemas.evidence import PDFParseInput, PageFetchInput
from tools.security import safe_get

PAGE_CACHE: "OrderedDict[str, str]" = OrderedDict()
PAGE_CACHE_MAX = 200
USER_AGENT = "ResearchAgent/1.0"


@tool("fetch_page", args_schema=PageFetchInput)
def fetch_page(url: str) -> Dict[str, Any]:
    """Fetch and clean readable text from an HTTP(S) page."""
    if not url.startswith(("http://", "https://")):
        return {"url": url, "text": "", "error": "Invalid URL scheme. Only HTTP and HTTPS are supported."}

    if url in PAGE_CACHE:
        PAGE_CACHE.move_to_end(url)
        return {"url": url, "text": PAGE_CACHE[url], "cached": True}

    try:
        body = safe_get(url, {"User-Agent": USER_AGENT}, timeout=15)
    except (requests.RequestException, ValueError) as exc:
        return {"url": url, "text": "", "error": f"Page fetch failed: {exc}"}

    soup = BeautifulSoup(body.decode("utf-8", errors="replace"), "html.parser")
    for element in soup(["script", "style", "nav", "footer", "header", "aside"]):
        element.decompose()
    text = " ".join(soup.stripped_strings)[:6000]
    PAGE_CACHE[url] = text
    while len(PAGE_CACHE) > PAGE_CACHE_MAX:
        PAGE_CACHE.popitem(last=False)
    return {"url": url, "text": text, "status": "success"}


@tool("parse_pdf", args_schema=PDFParseInput)
def parse_pdf(url_or_path: str) -> Dict[str, Any]:
    """Download a public PDF URL and extract text from its first pages."""
    if not url_or_path.startswith(("http://", "https://")):
        return {
            "source": url_or_path,
            "text": "",
            "error": f"File not found: {url_or_path} (local paths are not supported)",
        }
    try:
        reader = PdfReader(
            io.BytesIO(safe_get(url_or_path, {"User-Agent": USER_AGENT}, timeout=20))
        )
    except (requests.RequestException, OSError, ValueError, PdfReadError) as exc:
        return {"source": url_or_path, "text": "", "error": f"PDF access failed: {exc}"}

    pages = []
    try:
        total_pages = len(reader.pages)
        for index, page in enumerate(reader.pages[:6]):
            page_text = page.extract_text()
            if page_text:
                pages.append(f"--- Page {index + 1} ---\n{page_text}")
    except (OSError, ValueError, PdfReadError) as exc:
        return {"source": url_or_path, "text": "", "error": f"PDF text extraction failed: {exc}"}

    return {
        "source": url_or_path,
        "pages_parsed": min(total_pages, 6),
        "text": "\n".join(pages)[:8000],
    }
