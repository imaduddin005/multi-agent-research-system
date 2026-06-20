from langchain_core.tools import tool
from tavily import TavilyClient
from dotenv import load_dotenv
import os
import re
import io
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader


load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information."""

    results = tavily.search(query=query, max_results=5)

    out = []

    for r in results["results"]:
        out.append(
            f"Title: {r['title']}\n"
            f"URL: {r['url']}\n"
            f"Content: {r['content'][:300]}\n"
        )

    return "\n--------------------\n".join(out)


def _normalize_arxiv_url(url: str) -> str:
    """arXiv abstract pages (/abs/...) only contain metadata. Redirect to
    the actual PDF so we can extract the full paper text instead."""
    match = re.match(r"https?://arxiv\.org/abs/([^/?#]+)", url.strip())
    if match:
        paper_id = match.group(1)
        return f"https://arxiv.org/pdf/{paper_id}"
    return url


def _looks_like_pdf(url: str, response: requests.Response) -> bool:
    if url.lower().endswith(".pdf"):
        return True
    content_type = response.headers.get("Content-Type", "").lower()
    return "application/pdf" in content_type


def _extract_pdf_text(raw_bytes: bytes, max_chars: int) -> str:
    if not raw_bytes.startswith(b"%PDF"):
        raise ValueError("response did not start with a valid PDF header")

    reader = PdfReader(io.BytesIO(raw_bytes))
    chunks = []
    total_len = 0
    for page in reader.pages:
        page_text = page.extract_text() or ""
        chunks.append(page_text)
        total_len += len(page_text)
        if total_len >= max_chars:
            break
    text = "\n".join(chunks)
    return text[:max_chars]


@tool(description="Scrape a webpage or PDF and return cleaned text content (up to 8000 characters). Input must be a valid http/https URL. Automatically follows arXiv abstract pages to the full PDF.")
def scrape_webpage(url: str) -> str:
    MAX_CHARS = 8000

    try:
        # Defensive check: make sure the model actually passed a real URL,
        # not a sentence or a made-up string.
        if not re.match(r"^https?://", url.strip()):
            return f"Error scraping page: '{url}' is not a valid URL."

        target_url = _normalize_arxiv_url(url)

        response = requests.get(
            target_url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0 (research-agent)"}
        )
        response.raise_for_status()

        if _looks_like_pdf(target_url, response):
            text = _extract_pdf_text(response.content, MAX_CHARS)
            if not text.strip():
                return "Error scraping page: PDF returned no extractable text (may be a scanned/image-only PDF)."
            return text

        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)

        if not text.strip():
            return "Error scraping page: page returned no readable text content."

        return text[:MAX_CHARS]

    except Exception as e:
        return f"Error scraping page: {str(e)}"


# Test block — only runs when you execute `python tools.py` directly,
# never when these tools are imported by agents.py
if __name__ == "__main__":
    print(web_search.invoke("latest AI news"))
    print("\n" + "=" * 80 + "\n")
    print(scrape_webpage.invoke("https://www.bbc.com/news"))