import requests
from bs4 import BeautifulSoup

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

URLS = [
    'https://www.promptingguide.ai/introduction',
    'https://www.promptingguide.ai/techniques/cot',
    'https://www.promptingguide.ai/techniques/fewshot',
    'https://www.promptingguide.ai/techniques/zeroshot',
    'https://www.promptingguide.ai/techniques/react',
]

def fetch_page_text(url):
    print(f"Fetching {url}")
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, 'html.parser')
    article = soup.find('article')
    if article:
        text = article.get_text(separator='\n')
    else:
        main = soup.find('main') or soup
        text = main.get_text(separator='\n')
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return '\n'.join(lines)

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+size]
        chunks.append(' '.join(chunk))
        i += size - overlap
    return chunks

def load_kb():
    all_chunks = []
    for url in URLS:
        try:
            text = fetch_page_text(url)
            chunks = chunk_text(text)
            for i, ch in enumerate(chunks):
                all_chunks.append({'text': ch, 'meta': {'url': url, 'chunk_id': i}})
        except Exception as e:
            print(f"Failed to fetch {url}: {e}")
    print(f"Loaded {len(all_chunks)} chunks from KB")
    return all_chunks
