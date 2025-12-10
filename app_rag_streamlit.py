# app_rag_streamlit.py
# 실행:  streamlit run C:\streamlit\app_rag_streamlit.py
# (권장) 패키지 설치:
#   python -m pip install -U streamlit tiktoken loguru
#   python -m pip install -U "langchain>=0.2,<0.3" "langchain-community>=0.2,<0.3" langchain-google-genai
#   python -m pip install -U sentence-transformers faiss-cpu pypdf
#   python -m pip install -U google-generativeai google-ai-generativelanguage

import os
import re
import streamlit as st
import tiktoken
from loguru import logger

# LangChain (버전 호환 임포트)
try:
    from langchain.chains import ConversationalRetrievalChain
except ImportError:
    from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory, StreamlitChatMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI

# Google GenAI (모델 리스트 확인용)
import google.generativeai as genai


# ----------------------------
# 유틸 함수들
# ----------------------------
def tiktoken_len(text: str) -> int:
    tok = tiktoken.get_encoding("cl100k_base")
    return len(tok.encode(text))


def get_text(docs):
    """업로드 파일을 저장 후 페이지 단위 Document로 로드"""
    doc_list = []
    for doc in docs:
        file_name = doc.name
        with open(file_name, "wb") as f:
            f.write(doc.getvalue())
            logger.info(f"Uploaded {file_name}")

        lower = file_name.lower()
        if lower.endswith(".pdf"):
            loader = PyPDFLoader(file_name)
        elif lower.endswith(".docx"):
            loader = Docx2txtLoader(file_name)
        elif lower.endswith(".pptx"):
            loader = UnstructuredPowerPointLoader(file_name)
        else:
            logger.warning(f"Unsupported file type: {file_name}")
            continue

        documents = loader.load_and_split()
        doc_list.extend(documents)
    return doc_list


def get_text_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len,
    )
    return splitter.split_documents(documents)


def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return FAISS.from_documents(text_chunks, embeddings)


def pick_available_gemini_model() -> str:
    """
    현재 GOOGLE_API_KEY에서 generateContent를 지원하는 모델 중
    선호도 순으로 하나 골라 반환. (404 방지용)
    반환 예: 'gemini-1.5-pro-001' (접두사 models/ 제거된 이름)
    """
    assert os.environ.get("GOOGLE_API_KEY"), "GOOGLE_API_KEY가 설정되어야 합니다."
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

    supported = []
    for m in genai.list_models():
        methods = getattr(m, "supported_generation_methods", []) or getattr(m, "generation_methods", [])
        if "generateContent" in methods:
            supported.append(m.name)  # 예: 'models/gemini-1.5-pro-001'

    if not supported:
        raise RuntimeError("이 API 키로 generateContent 지원 모델을 찾지 못했습니다.")

    preferred_order = [
        r"gemini-2\.?5-.*",
        r"gemini-2\.0-.*",
        r"gemini-1\.5-flash-.*",
        r"gemini-1\.5-pro-.*",
        r"gemini-1\.5-flash",
        r"gemini-1\.5-pro",
        r"gemini-pro",
    ]
    chosen_full = None
    for pat in preferred_order:
        for name in supported:
            if re.search(pat, name):
                chosen_full = name
                break
        if chosen_full:
            break
    if not chosen_full:
        chosen_full = supported[0]

    return chosen_full.split("/")[-1]  # 'models/...' 접두사 제거


def get_conversation_chain(vectorstore):
    model_id = pick_available_gemini_model()  # ← 자동 탐색/선택
    llm = ChatGoogleGenerativeAI(model=model_id, temperature=0)

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_type="mmr", verbose=True),
        memory=ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        ),
        get_chat_history=lambda h: h,
        return_source_documents=True,
        verbose=True,
    )
    return chain


# ----------------------------
# 메인 앱
# ----------------------------
def main():
    st.set_page_config(page_title="Streamlit_RAG", page_icon="📚")
    st.title("_Private Data :red[Q/A Chat]_ 📚")

    # ✅ 세션 상태 기본값 (사용 전에 보장)
    st.session_state.setdefault(
        "messages",
        [{"role": "assistant", "content": "안녕하세요! 문서 업로드 후 질문해 주세요."}],
    )
    st.session_state.setdefault("conversation", None)
    st.session_state.setdefault("chat_history", None)
    st.session_state.setdefault("processComplete", False)

    # -------- Sidebar --------
    with st.sidebar:
        uploaded_files = st.file_uploader(
            "Upload your file", type=["pdf", "docx", "pptx"], accept_multiple_files=True
        )
        google_api_key = st.text_input(
            "Google API Key", key="chatbot_api_key", type="password"
        )
        if google_api_key:
            os.environ["GOOGLE_API_KEY"] = google_api_key

        process = st.button("Process")

    # -------- 파일 처리 --------
    if process:
        if not google_api_key:
            st.info("Please add your Google API key to continue.")
            st.stop()
        if not uploaded_files:
            st.info("Please upload at least one file.")
            st.stop()

        files_text = get_text(uploaded_files)
        if not files_text:
            st.warning("읽을 수 있는 문서가 없습니다. 파일 형식을 확인해 주세요.")
            st.stop()

        text_chunks = get_text_chunks(files_text)
        vectorstore = get_vectorstore(text_chunks)

        try:
            st.session_state["conversation"] = get_conversation_chain(vectorstore)
        except Exception as e:
            st.error(f"LLM 초기화 오류: {e}")
            st.stop()

        st.session_state["processComplete"] = True

    # -------- 메시지 렌더링 --------
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # (선택) 상태 기록 객체
    StreamlitChatMessageHistory(key="chat_messages")

    # -------- 채팅 입력 --------
    if query := st.chat_input("질문을 입력해주세요."):
        st.session_state["messages"].append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        response = ""  # 기본값
        with st.chat_message("assistant"):
            chain = st.session_state.get("conversation")
            if chain is None:
                st.warning("먼저 파일을 업로드하고 Process를 눌러주세요.")
            else:
                with st.spinner("Thinking..."):
                    try:
                        result = chain({"question": query})
                    except Exception as e:
                        st.error(f"호출 오류: {e}")
                        st.stop()

                    st.session_state["chat_history"] = result.get("chat_history")
                    response = result.get("answer", "")
                    st.markdown(response)

                    # 참고 문서(있을 때만, 최대 3개)
                    src_docs = result.get("source_documents") or []
                    if src_docs:
                        with st.expander("참고 문서 확인"):
                            for i, d in enumerate(src_docs[:3], start=1):
                                src = d.metadata.get("source", f"doc_{i}")
                                st.markdown(f"- **{src}**")
                                st.caption(
                                    d.page_content[:500]
                                    + ("..." if len(d.page_content) > 500 else "")
                                )

        st.session_state["messages"].append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
