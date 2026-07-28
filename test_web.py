"""
Tavily 웹 검색 단독 진단
실행: python test_web.py
"""
import os

from tavily import TavilyClient


def main():
    key = os.environ.get("TAVILY_API_KEY", "")
    if not key:
        import getpass
        key = getpass.getpass("Tavily API 키 입력 (tvly-...): ").strip()

    print(f"키 확인: {key[:8]}... (길이 {len(key)})")
    if not key.startswith("tvly-"):
        print("경고: 키가 'tvly-'로 시작하지 않습니다. 복사가 잘못됐을 가능성이 큽니다.")

    try:
        client = TavilyClient(api_key=key)
        res = client.search(query="AI news", max_results=2)
        items = res.get("results", [])
        print(f"\n검색 성공! 결과 {len(items)}건:")
        for r in items:
            print(f"- {r.get('title', '')} ({r.get('url', '')})")
    except Exception as e:
        print(f"\n검색 실패. 에러 내용:\n{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
