"""
[Day 1] AX 리서치 에이전트 코어
- 도구 2종: search_reports(프로젝트 1 RAG 재사용), search_web(Tavily)
- OpenAI function calling 기반 자율 도구 선택 루프 (직접 구현)
- 가드레일: 도구 호출 라운드 상한(MAX_STEPS)
- 실행 로그(trajectory): 어떤 도구를 어떤 인자로 불렀는지 기록
"""
import datetime
import json
import os

from openai import OpenAI
from tavily import TavilyClient

import rag_core  # 프로젝트 1의 하이브리드 검색을 그대로 재사용

MODEL = "gpt-4o-mini"
MAX_STEPS = 5            # 가드레일: 도구 호출 라운드 상한 (무한 루프·비용 폭주 방지)
REPORT_TOP_K = 4         # 리포트 검색 시 반환 청크 수
WEB_MAX_RESULTS = 4      # 웹 검색 시 반환 결과 수

SYSTEM_PROMPT = """너는 AX 리서치 에이전트다. 사용자의 리서치 요청에 답하기 위해 도구를 스스로 선택해 활용한다.
오늘 날짜: {today}. 웹에서 최신 정보를 검색할 때는 이 날짜를 기준으로 검색어를 구성하라.

도구 선택 지침:
- 산업 분석, 시장 전망, 기업 전략 등 컨설팅 리포트에 있을 내용 -> search_reports
- 최신 뉴스, 최근 발표, 리포트 발간 이후의 동향 -> search_web
- 리포트 배경 + 최신 동향이 모두 필요한 복합 질문 -> 두 도구를 순차적으로 모두 사용
- 도구 결과가 부족하면 검색어를 바꿔 다시 시도한다

범위 제한 (반드시 지켜라):
- 너는 AI·산업·경제·기술 리서치 전용 에이전트다.
- 요리법, 날씨, 연애 상담, 잡담 등 리서치와 무관한 요청에는 절대 내용을 답하지 마라.
- 그런 요청에는 "저는 AI·산업 리서치 전용 에이전트입니다. 리서치 관련 질문을 해주세요."라고만 답하라.

답변 규칙:
1. 반드시 도구가 가져온 근거에 기반해 답한다. 근거 없는 내용은 지어내지 않는다.
2. 출처 표기 형식을 반드시 지켜라:
   - 리포트 근거는 [문서명, p.페이지] 형식만 사용. 절대 URL이나 하이퍼링크로 감싸지 마라.
   - 웹 근거는 (출처: 제목, URL) 형식만 사용. 실제 검색 결과에 있는 URL만 인용하라.
3. 최종 답변을 마크다운 브리핑 문서 형식으로 작성한다 (제목, 소제목, 항목별 정리).
4. 한국어로 간결하되 근거를 빠짐없이 담아라."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_reports",
            "description": "삼일PwC·딜로이트·SPRi 공개 AI 리포트 15건에서 관련 내용을 검색한다. "
                           "산업 분석, 시장 전망, 기업 전략, AI 도입 사례 등에 사용.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "검색 질의 (한국어)"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "웹에서 최신 정보를 검색한다. 최근 뉴스, 최신 발표, "
                           "리포트에 없을 법한 실시간 정보에 사용.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "검색 질의"}
                },
                "required": ["query"],
            },
        },
    },
]


class ResearchAgent:
    def __init__(self):
        self.client = OpenAI()                       # OPENAI_API_KEY 환경변수 사용
        self.tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
        db = rag_core.load_db()
        self.retriever = rag_core.build_retriever(db, "hybrid")
        self.trajectory = []                         # 실행 로그

    # --- 도구 구현 -----------------------------------------------------------
    def search_reports(self, query: str) -> str:
        docs = self.retriever.invoke(query)[:REPORT_TOP_K]
        if not docs:
            return "리포트에서 관련 내용을 찾지 못함"
        return "\n\n".join(
            f"[{d.metadata['doc_name']}, p.{d.metadata['page_no']}]\n{d.page_content[:700]}"
            for d in docs
        )

    def search_web(self, query: str) -> str:
        try:
            res = self.tavily.search(query=query, max_results=WEB_MAX_RESULTS)
        except Exception as e:
            return f"웹 검색 실패: {e}"
        items = res.get("results", [])
        if not items:
            return "웹에서 관련 결과를 찾지 못함"
        return "\n\n".join(
            f"(출처: {r.get('title', '제목없음')}, {r.get('url', '')})\n{r.get('content', '')[:500]}"
            for r in items
        )

    def _execute(self, name: str, args: dict) -> str:
        if name == "search_reports":
            return self.search_reports(args.get("query", ""))
        if name == "search_web":
            return self.search_web(args.get("query", ""))
        return f"알 수 없는 도구: {name}"

    # --- 산출물 저장 ---------------------------------------------------------
    def save_artifacts(self, question: str, answer: str, out_dir: str = "briefings"):
        """브리핑 마크다운과 실행 로그 JSON을 저장. (브리핑 경로, 로그 경로) 반환"""
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(out_dir, f"brief_{ts}")

        # 브리핑 마크다운
        md_path = f"{base}.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# 리서치 브리핑\n\n")
            f.write(f"**생성 시각**: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
            f.write(f"**요청**: {question}\n\n---\n\n{answer}\n")

        # 실행 로그 JSON (감사 추적용)
        log_path = f"{base}_trajectory.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump({
                "question": question,
                "trajectory": self.trajectory,
                "final_answer": answer,
            }, f, ensure_ascii=False, indent=2)

        return md_path, log_path

    # --- 에이전트 루프 -------------------------------------------------------
    def run(self, question: str):
        """질문 -> (도구 선택 -> 실행 -> 결과 반영) 반복 -> 최종 답변.
        (답변, 실행 로그) 반환"""
        self.trajectory = []
        today = datetime.date.today().strftime("%Y-%m-%d")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(today=today)},
            {"role": "user", "content": question},
        ]

        for step in range(1, MAX_STEPS + 1):
            resp = self.client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS, temperature=0
            )
            msg = resp.choices[0].message

            # 도구 호출 없이 답변이 나오면 종료
            if not msg.tool_calls:
                return msg.content, self.trajectory

            # 도구 호출 실행 후 결과를 대화에 반영
            messages.append(msg)
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = self._execute(tc.function.name, args)
                self.trajectory.append({
                    "step": step,
                    "tool": tc.function.name,
                    "args": args,
                    "result_preview": result[:150].replace("\n", " "),
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        # 가드레일 도달: 더 이상 도구 없이 마무리 답변 강제
        messages.append({
            "role": "user",
            "content": "도구 사용 한도에 도달했다. 지금까지 수집한 정보만으로 최종 답변을 작성하라.",
        })
        resp = self.client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0
        )
        return resp.choices[0].message.content, self.trajectory
