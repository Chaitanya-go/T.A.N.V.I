import urllib.parse
import xml.etree.ElementTree as ET
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from tanvi.utils.logger import get_logger

logger = get_logger("Internet")

class WebSearcher:
    def __init__(self, tavily_api_key: str = "", max_results: int = 4):
        self.tavily_api_key = tavily_api_key.strip() if tavily_api_key else ""
        self.max_results = max_results
        self.tavily_client = None

        if self.tavily_api_key:
            try:
                from tavily import TavilyClient
                self.tavily_client = TavilyClient(api_key=self.tavily_api_key)
                logger.info("⚡ Tavily AI Search Mode enabled.")
            except Exception as e:
                logger.warning(f"Failed to initialize Tavily client: {e}")

    def _search_tavily(self, query: str) -> str:
        """Searches using Tavily AI Search, returning synthesis summary and citations."""
        try:
            logger.info(f"🤖 Querying Tavily AI Search: '{query}'")
            res = self.tavily_client.search(
                query=query,
                search_depth="advanced",
                include_answer=True,
                max_results=self.max_results
            )
            out = []
            if res.get("answer"):
                out.append(f"AI Synthesis Summary:\n{res['answer']}\n")
            
            out.append("Search Sources (Untrusted External Snippets):")
            for i, r in enumerate(res.get("results", [])):
                title = r.get("title", "No Title")
                content = r.get("content", "")
                url = r.get("url", "")
                out.append(f"{i+1}. {title}\nSummary: {content}\nURL: {url}")
            
            return "\n\n".join(out)
        except Exception as e:
            logger.warning(f"Tavily search failed: {e}. Falling back to Google News...")
            return ""

    def _search_google_news(self, query: str) -> list:
        """
        Fetches official, real-time timestamped news from Google News RSS.
        Free, reliable, no API key needed, never rate-limited.
        """
        try:
            logger.info(f"📰 Querying Google News RSS: '{query}'")
            encoded = urllib.parse.quote(query)
            url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            resp = requests.get(url, headers=headers, timeout=5)
            if resp.status_code != 200:
                return []
            
            root = ET.fromstring(resp.content)
            items = root.findall('.//item')
            results = []
            for item in items[:self.max_results]:
                title = item.find('title').text if item.find('title') is not None else ''
                pub_date = item.find('pubDate').text if item.find('pubDate') is not None else ''
                desc = item.find('description').text if item.find('description') is not None else ''
                clean_desc = BeautifulSoup(desc, 'html.parser').get_text(separator=' ').strip()
                results.append({
                    'source': 'Google News',
                    'date': pub_date,
                    'title': title,
                    'body': clean_desc
                })
            return results
        except Exception as e:
            logger.debug(f"Google News search error: {e}")
            return []

    def _search_duckduckgo(self, query: str) -> list:
        """Fetches general web results from DuckDuckGo."""
        ddg = DDGS()
        results = []
        try:
            for r in ddg.text(query, max_results=self.max_results):
                results.append({
                    'source': 'DuckDuckGo',
                    'date': '',
                    'title': r.get('title', ''),
                    'body': r.get('body', '')
                })
        except Exception as e:
            logger.debug(f"DDG text error: {e}")

        if not results:
            try:
                for r in ddg.news(query, max_results=self.max_results):
                    results.append({
                        'source': 'DuckDuckGo News',
                        'date': r.get('date', ''),
                        'title': r.get('title', ''),
                        'body': r.get('body', '')
                    })
            except Exception as e:
                logger.debug(f"DDG news error: {e}")

        return results

    def search(self, query: str) -> str:
        """
        Unified high-precision search pipeline:
        1. Tavily AI Search (if API key provided)
        2. Google News RSS (for real-time news, live events, sports, TV shows, current updates)
        3. DuckDuckGo (fallback for general web queries)
        """
        logger.info(f"🌐 Searching web for: '{query}'")

        # 1. Tavily AI Search Mode (Highest Quality if key provided)
        if self.tavily_client:
            res = self._search_tavily(query)
            if res:
                return res

        # 2. Priority Search with Google News RSS
        # Best for recent updates, entertainment, sports, politics, live events
        is_recency_query = any(k in query.lower() for k in [
            'latest', 'recent', 'today', 'news', 'update', 'highlights', 
            'winner', 'contestants', 'current', 'score', 'ipl', 'match',
            'season', 'boss', 'tank', 'election', 'who won', 'who is'
        ])

        results = []
        if is_recency_query:
            results = self._search_google_news(query)

        # 3. If no results or general query, try DuckDuckGo
        if not results:
            results = self._search_duckduckgo(query)

        # 4. If DuckDuckGo failed, try Google News as universal fallback
        if not results and not is_recency_query:
            results = self._search_google_news(query)

        if not results:
            logger.warning(f"All search strategies exhausted for: '{query}'")
            return "No live search results found. State clearly that current information could not be retrieved."

        formatted_lines = ["[UNTRUSTED WEB SEARCH RESULTS]"]
        for i, r in enumerate(results):
            date_info = f" | Date: {r['date']}" if r.get('date') else ""
            formatted_lines.append(f"{i+1}. [{r['source']}{date_info}] {r['title']}\n   Details: {r['body']}")

        return "\n\n".join(formatted_lines)
