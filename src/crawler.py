import asyncio
from urllib.parse import urldefrag, urlparse
from typing import List, Optional, Dict 
from crawl4ai import (
    AsyncWebCrawler, 
    BrowserConfig, 
    CrawlerRunConfig, 
    CacheMode, 
    MemoryAdaptiveDispatcher
)

root = "https://huggingface.co/docs"
blocked = [
    "login", "settings", "spaces", "pricing", "search", "blog", "posts", "papers", 
    "languages", "organizations", "enterprise", "pro", "support", "inference"
]

async def recursive_crawl(urls: List[str], max_depth: Optional[int] = None) -> Dict[str, str]:
    
    # Normalize URL to avoid multiple scraping
    def normalize_URL(url: str) -> str:
        return urldefrag(url)[0]
    
    # Decide whether to visit a URL
    def should_visit(url: str) -> bool:
        if not url.startswith(root):
            return False
        path = urlparse(url).path.lower()
        for word in blocked:
            if word.lower() in path:
                return False
        return True
    
    # Keep track of visited URLs
    visited = set()
    # Keep track of URL : Markdown
    collectedPages = {}
    givenUrls = {normalize_URL(url) for url in urls if should_visit(url)}

    browserConfig = BrowserConfig(
        headless=True,
        verbose=False
    )

    runConfig = CrawlerRunConfig(
        wait_for="js:() => document.body.innerText.length > 2000",
        excluded_tags=["nav", "footer"],
        cache_mode=CacheMode.BYPASS,
        page_timeout = 120000 #ms
    )

    dispatcher = MemoryAdaptiveDispatcher(
        memory_threshold_percent=80.0,
        check_interval=1.0,
        max_session_permit=10
    )

    async with AsyncWebCrawler(config=browserConfig) as crawler:
        depth = 0
        while max_depth is None or depth < max_depth:
            urlsToVisit = {url for url in givenUrls if url not in visited}
            if not urlsToVisit:
                print("Crawling complete !")
                break
            
            # Visit the URLs
            results = await crawler.arun_many(
                urls=urlsToVisit,
                config=runConfig,
                dispatcher = dispatcher
            )

            # Keep track of URLs to visit for next depth
            nextVisitUrls = set()
            for result in results:
                visitedUrl = normalize_URL(result.url)
                visited.add(visitedUrl)
                if result.success and result.markdown:
                    # Store extracted content
                    collectedPages[result.url] = result.markdown
                    print(f"URL : {result.url}\t\t Extracted : {len(result.markdown) if result.markdown else 0} characters")
                    # Collect URLs to visit next
                    for url in result.links.get("internal", []):
                        nextUrl = normalize_URL(url["href"])
                        if should_visit(nextUrl) and nextUrl not in visited:
                            nextVisitUrls.add(nextUrl)
                else:
                    print(f"ERROR : Visiting {result.url} : {result.error_message}")

            # Move to next set of URLs
            givenUrls = nextVisitUrls
            depth += 1
        
        print(f"Crawled {len(visited)} pages !\n")
        return collectedPages

# if __name__ == "__main__":
#     result = asyncio.run(recusrive_crawl(["https://huggingface.co/docs/transformers"], 1))
#     print(result)
