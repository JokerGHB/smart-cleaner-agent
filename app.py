import os
# 强制 huggingface_hub/transformers 只使用本地缓存，不发起任何网络请求
os.environ["HF_HUB_OFFLINE"] = "1"

import streamlit as st
from agent.react_agent import ReactAgent

st.title("智扫通机器人智能客服")
st.divider()

if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()

if "message" not in st.session_state:
    st.session_state["message"] = [{"role":"ai","content":"你好，有什么可以帮助你的？"}]

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

prompt = st.chat_input("请输入您的问题")

if prompt:
    # 立即显示用户消息
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    with st.spinner("智能客服思考中..."):
        chat_history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["message"][:-1]]
        response = st.session_state["agent"].execute_stream(prompt, chat_history=chat_history)
        full_answer = st.chat_message("assistant").write_stream(response)
        st.session_state["message"].append({"role": "assistant", "content": full_answer})
