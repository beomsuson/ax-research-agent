"""
[Day 2] AX 리서치 에이전트 Streamlit UI
실행: streamlit run app_agent.py
"""
import os

import streamlit as st

from agent_core import ResearchAgent

st.set_page_config(page_title="AX 리서치 에이전트", page_icon="🤖", layout="wide")
st.title("🤖 AX 리서치 에이전트")
st.caption("리포트 검색과 웹 검색을 자율적으로 조합해 리서치 브리핑을 생성합니다")

# --- 키 확인 ---
missing = []
if not os.environ.get("OPENAI_API_KEY"):
    missing.append("OPENAI_API_KEY")
if not os.environ.get("TAVILY_API_KEY"):
    missing.append("TAVILY_API_KEY")
if missing:
    st.error(f"환경변수가 없습니다: {', '.join(missing)}. setx로 등록 후 새 창에서 실행하세요.")
    st.stop()


@st.cache_resource
def get_agent():
    return ResearchAgent()


with st.spinner("에이전트 로딩 중... (첫 실행 시 인덱스 + BM25 준비, 수십 초)"):
    agent = get_agent()

# --- 사이드바 ---
with st.sidebar:
    st.subheader("에이전트 정보")
    st.markdown(
        "**보유 도구**\n"
        "- 📄 search_reports — 삼일PwC·딜로이트·SPRi AI 리포트 15건\n"
        "- 🌐 search_web — Tavily 실시간 웹 검색\n"
    )
    st.markdown("**가드레일**\n- 도구 호출 라운드 최대 5회\n- 리서치 범위 밖 요청 자동 거절")
    st.divider()
    st.markdown("**예시 리서치 요청**")
    st.caption(
        "- Physical AI 로봇 시장 전망 정리해줘\n"
        "- 이번 주 발표된 AI 관련 최신 뉴스는?\n"
        "- AI 기본법 리포트 내용과 최신 동향을 종합 브리핑\n"
        "- 소버린 AI 경쟁 구도의 최근 변화는?"
    )

if "history" not in st.session_state:
    st.session_state.history = []

# --- 이전 대화 렌더링 ---
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        if turn["trajectory"]:
            with st.expander(f"🧭 실행 과정 ({len(turn['trajectory'])}단계 도구 호출)"):
                for t in turn["trajectory"]:
                    icon = "📄" if t["tool"] == "search_reports" else "🌐"
                    st.markdown(f"**{icon} 라운드 {t['step']} · `{t['tool']}`**")
                    st.code(t["args"].get("query", ""), language=None)
                    st.caption(f"→ {t['result_preview']}")
        st.markdown(turn["answer"])
        if turn.get("md_path"):
            with open(turn["md_path"], "rb") as f:
                st.download_button("📥 브리핑 다운로드 (.md)",
                                   data=f, file_name=os.path.basename(turn["md_path"]),
                                   key=f"dl_{turn['md_path']}")

# --- 새 질문 처리 ---
if question := st.chat_input("리서치 요청을 입력하세요"):
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("에이전트가 도구를 선택하고 리서치 중..."):
            answer, trajectory = agent.run(question)
            md_path, log_path = (None, None)
            if trajectory:
                md_path, log_path = agent.save_artifacts(question, answer)

        if trajectory:
            with st.expander(f"🧭 실행 과정 ({len(trajectory)}단계 도구 호출)", expanded=True):
                for t in trajectory:
                    icon = "📄" if t["tool"] == "search_reports" else "🌐"
                    st.markdown(f"**{icon} 라운드 {t['step']} · `{t['tool']}`**")
                    st.code(t["args"].get("query", ""), language=None)
                    st.caption(f"→ {t['result_preview']}")
        st.markdown(answer)
        if md_path:
            with open(md_path, "rb") as f:
                st.download_button("📥 브리핑 다운로드 (.md)",
                                   data=f, file_name=os.path.basename(md_path),
                                   key=f"dl_new_{md_path}")

    st.session_state.history.append({
        "question": question, "answer": answer,
        "trajectory": trajectory, "md_path": md_path,
    })
