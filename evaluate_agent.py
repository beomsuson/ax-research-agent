"""
[Day 3] 에이전트 시나리오 평가
- 시나리오 10종에서 에이전트가 기대한 도구를 선택했는지 자동 채점
- 도구 선택 정확도 + 카테고리별 정확도 + 평균 도구 호출 수 산출
실행: python evaluate_agent.py
"""
import csv
import getpass
import json
import os
import time
from collections import defaultdict

from agent_core import ResearchAgent

SCENARIO_FILE = "agent_scenarios.json"
RESULT_FILE = "agent_eval_results.csv"


def ensure_keys():
    for name in ("OPENAI_API_KEY", "TAVILY_API_KEY"):
        if not os.environ.get(name):
            os.environ[name] = getpass.getpass(f"{name} 입력: ").strip()


def score(scenario, trajectory):
    """도구 선택 채점.
    정답 = expected_tools의 모든 도구가 호출되었고, expected_no_tools 중 어느 것도 호출되지 않음.
    """
    called = {t["tool"] for t in trajectory}
    expected = set(scenario["expected_tools"])
    forbidden = set(scenario.get("expected_no_tools", []))

    missing = expected - called          # 호출됐어야 하는데 안 된 것
    over = called & forbidden            # 호출되면 안 되는데 된 것
    correct = not missing and not over

    return correct, sorted(called), sorted(missing), sorted(over)


def main():
    ensure_keys()

    with open(SCENARIO_FILE, encoding="utf-8") as f:
        scenarios = json.load(f)

    print(f"에이전트 로딩 중...")
    agent = ResearchAgent()
    print(f"시나리오 평가 시작: {len(scenarios)}개\n" + "=" * 70)

    results = []
    n_correct = 0
    by_cat = defaultdict(lambda: [0, 0])   # [정답 수, 전체 수]
    tot_calls, tot_sec = 0, 0.0

    for sc in scenarios:
        t0 = time.perf_counter()
        answer, trajectory = agent.run(sc["question"])
        sec = time.perf_counter() - t0

        correct, called, missing, over = score(sc, trajectory)
        n_correct += int(correct)
        by_cat[sc["category"]][1] += 1
        by_cat[sc["category"]][0] += int(correct)
        tot_calls += len(trajectory)
        tot_sec += sec

        mark = "O" if correct else "X"
        called_str = ",".join(t.replace("search_", "") for t in called) or "-"
        note = ""
        if missing: note += f" 누락={missing}"
        if over: note += f" 오호출={over}"
        print(f"[{mark}] S{sc['id']:>2} ({sc['category']:>5}) "
              f"호출={called_str:<18} {sec:>5.1f}s | {sc['question'][:32]}{note}")

        results.append({
            "id": sc["id"], "category": sc["category"], "question": sc["question"],
            "expected_tools": ",".join(sc["expected_tools"]) or "(없음)",
            "called_tools": ",".join(called) or "(없음)",
            "correct": correct,
            "n_calls": len(trajectory),
            "latency_sec": round(sec, 2),
        })

    total = len(scenarios)
    print("=" * 70)
    print(f"\n도구 선택 정확도: {n_correct}/{total} = {n_correct/total:.1%}")
    print(f"평균 도구 호출 수: {tot_calls/total:.1f}회/시나리오")
    print(f"평균 응답시간: {tot_sec/total:.1f}초/시나리오")
    print(f"\n카테고리별:")
    for cat, (c, n) in by_cat.items():
        print(f"  {cat:>6}: {c}/{n} = {c/n:.0%}")

    with open(RESULT_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n상세 결과 저장: {RESULT_FILE}")


if __name__ == "__main__":
    main()
