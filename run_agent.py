"""
[Day 1] 에이전트 CLI 실행기
실행: python run_agent.py
종료: exit 입력
"""
import os

from agent_core import ResearchAgent


def ensure_keys():
    import getpass
    if not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API 키 입력: ").strip()
    if not os.environ.get("TAVILY_API_KEY"):
        os.environ["TAVILY_API_KEY"] = getpass.getpass("Tavily API 키 입력 (tvly-...): ").strip()


def main():
    ensure_keys()
    print("에이전트 로딩 중... (인덱스 + BM25 준비, 수십 초)")
    agent = ResearchAgent()
    print("준비 완료. 리서치 요청을 입력하세요. (종료: exit)")

    while True:
        question = input("\n질문 > ").strip()
        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue

        answer, trajectory = agent.run(question)

        print("\n--- 실행 로그 (에이전트의 판단 과정) ---")
        if not trajectory:
            print("  (도구 호출 없이 바로 답변)")
        for t in trajectory:
            print(f"  [라운드 {t['step']}] {t['tool']}(\"{t['args'].get('query', '')}\")")
            print(f"      -> {t['result_preview'][:100]}")
        print("\n--- 최종 답변 ---")
        print(answer)

        # 리서치 답변만 파일 저장 (거절 답변은 스킵)
        if trajectory:
            md_path, log_path = agent.save_artifacts(question, answer)
            print(f"\n[저장] 브리핑: {md_path}")
            print(f"[저장] 실행 로그: {log_path}")


if __name__ == "__main__":
    main()
