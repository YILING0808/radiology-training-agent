"""Streamlit front-end for a radiology newcomer training teaching prototype."""
import os
import streamlit as st
from google.genai.errors import ServerError, ClientError
from core import (CASES, get_case, EMBEDDING_NAME, MODEL_NAME, PdfIndex, ask_sop,
                  evaluate_trainee, model_client, new_session, run_simulation)
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="放射科新人智慧訓練 Agent", page_icon="🏥", layout="wide")
st.title("🏥 放射科新人智慧訓練 Agent")
st.caption("SOP 指引問答 × 互動式臨床情境 × 學習回饋｜期末專案原型")
st.warning("教育展示用途：不取代臨床判斷、院內 SOP 或醫療人員監督。請勿輸入真實病人個資。", icon="⚠️")

@st.cache_resource(show_spinner="載入多語言 Embedding 模型中…")
def load_model():
    return SentenceTransformer(EMBEDDING_NAME)


def api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")

key = api_key()
with st.sidebar:
    st.header("操作選單")
    mode = st.radio("選擇功能", ["📖 SOP 智慧問答", "🩺 臨床情境模擬", "📊 學習報告"], label_visibility="collapsed")
    st.divider()
    st.caption(f"使用模型：{MODEL_NAME}")
    st.caption("Embedding：Multilingual MiniLM")
    if not key:
        st.error("管理員尚未設定 GEMINI_API_KEY。")
    else:
        st.success("已設定 API Key（不會顯示內容）")

if "simulation" not in st.session_state:
    st.session_state.simulation = new_session()
if "sop_history" not in st.session_state:
    st.session_state.sop_history = []
if "index" not in st.session_state:
    st.session_state.index = None

client = model_client(key) if key else None

if mode == "📖 SOP 智慧問答":
    st.subheader("📖 SOP 智慧問答")
    st.write("上傳合法取得的 ACR／ESUR 指引 PDF，建立此瀏覽工作階段的檢索索引，再以中文提問。")
    uploaded = st.file_uploader("上傳官方 PDF（不會由本專案公開散布）", type=["pdf"], accept_multiple_files=True)
    if st.button("建立／更新 RAG 知識庫", disabled=not bool(uploaded)):
        try:
            documents = [(f.name, f.getvalue()) for f in uploaded]
            with st.spinner("讀取 PDF、產生 Embedding，首次需要下載模型…"):
                st.session_state.index = PdfIndex.build(documents, load_model())
            st.success(f"完成：{len(st.session_state.index.chunks)} 個可檢索段落")
        except Exception as exc:
            st.session_state.index = None
            st.error(f"建立索引失敗：{exc}")
    if st.session_state.index:
        st.info(f"目前知識庫：{len(st.session_state.index.chunks)} 個段落。文件依上傳內容建立，索引儲存在這次瀏覽工作階段。")

    question = st.chat_input("例如：以前打含碘顯影劑曾呼吸困難，檢查前應評估什麼？")
    if question:
        if not client:
            st.error("請先由管理員設定 API Key。")
        elif not st.session_state.index:
            st.error("請先上傳 PDF 並建立 RAG 知識庫。")
        else:
            with st.spinner("檢索官方文件並生成回答…"):
                try:
                    output = ask_sop(client, st.session_state.index, question)
                    st.session_state.sop_history.append({"question": question, "result": output})
                except (ServerError, ClientError, ValueError, Exception) as exc:
                    st.error("本次 SOP 問答失敗，沒有生成醫療回答。可能是模型暫時繁忙或配額／模型存取問題。")
                    st.caption(str(exc)[:350])
    for item in reversed(st.session_state.sop_history):
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            output = item["result"]
            st.caption(f"情境分類：{output['category']}")
            st.markdown(output["answer"])
            if output["sources"]:
                with st.expander("查看原文引用段落（請人工核對）"):
                    for src in output["sources"]:
                        st.markdown(f"**[{src['id']}] {src['source']} — PDF 第 {src['page']} 頁**")
                        st.text(src["text"])
            else:
                st.info("本次沒有找到足以支持回答的相關段落。")

elif mode == "🩺 臨床情境模擬":
    st.subheader("🩺 互動式臨床情境模擬")
    case_options = list(CASES)
    selected_case = st.selectbox(
        "選擇訓練案例",
        options=case_options,
        format_func=lambda c: f"{c}｜{CASES[c]['title']}",
        index=case_options.index(st.session_state.simulation["case_id"]),
        key="case_selector",
    )
    if selected_case != st.session_state.simulation["case_id"]:
        st.session_state.simulation = new_session(selected_case)
        st.rerun()
    case = get_case(selected_case)
    st.caption(f"{case['title']}｜虛構教學案例")
    st.info(case["source_note"])
    if st.button("重新開始目前案例"):
        st.session_state.simulation = new_session(selected_case)
        st.rerun()
    session = st.session_state.simulation
    st.caption(f"Session：{session['id']} · 已回答 {sum(x['role']=='trainee' for x in session['dialogue'])}/6 回合")
    with st.chat_message("assistant"):
        st.write(case["intro"])
    for turn in session["dialogue"]:
        with st.chat_message("user" if turn["role"] == "trainee" else "assistant"):
            st.write(turn["text"])
    if session["finished"]:
        st.success("本次案例已結束，前往『學習報告』查看評分，或重新開始。")
    answer = st.chat_input("請輸入你會如何詢問或處理…", disabled=session["finished"])
    if answer:
        if not client:
            st.error("請先設定 API Key。")
        else:
            with st.spinner("分析回答並更新情境…"):
                try:
                    run_simulation(client, session, answer)
                    st.rerun()
                except Exception as exc:
                    st.error("本回合失敗，狀態未更新。請確認 Gemini API 狀態。")
                    st.caption(str(exc)[:350])
    if not session["finished"] and session["dialogue"]:
        if st.button("結束練習並查看報告"):
            session["finished"] = True
            st.success("已結束，請切換到學習報告。")

else:
    st.subheader("📊 臨床情境學習報告")
    current_case = get_case(st.session_state.simulation["case_id"])
    st.caption(f"目前案例：{current_case['id']}｜{current_case['title']}")
    report = evaluate_trainee(st.session_state.simulation)
    if not report["details"]:
        st.info("請先至「臨床情境模擬」完成至少一輪作答。")
    else:
        st.metric("原型學習分數", f'{report["score"]}/100')
        if report["unsafe"]:
            st.error("偵測到不安全的處理意圖：原型規則不列為通過，請人工檢討。")
        elif report["passed"]:
            st.success("達到原型評分條件（不等於臨床操作合格）。")
        else:
            st.warning("尚未達到原型評分條件。")
        for d in report["details"]:
            st.write(("✅ " if d["completed"] else "⬜ ") + f'{d["item"]}：{d["score"]}/{d["max_score"]}')
        st.info(report["note"])
        st.write("**訓練建議**")
        missed = [d["item"] for d in report["details"] if not d["completed"]]
        st.write("建議補強：" + "、".join(missed) if missed else "各項學習重點均有提及，仍需人工核對內容與實際操作。")
        st.caption("此為固定原型規準及 LLM 行為辨識結果，尚未完成與 ACR／ESUR 的逐項人工驗證。")
