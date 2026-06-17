"""Streamlit 前端(Day 1 占位版,Day 4 完整化)"""
import streamlit as st
import requests

st.set_page_config(page_title="RAG 知识库", page_icon="📚")
st.title("📚 RAG 知识库问答系统")
st.caption("Day 1 骨架版 - 当前只测试服务连通性")

API_BASE = st.sidebar.text_input("API 地址", "http://localhost:8765")
API_KEY = st.sidebar.text_input("API Key", "change-me-in-prod", type="password")

if st.button("测试连接"):
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        st.success(f"后端在线: {r.json()}")

        r2 = requests.get(f"{API_BASE}/ping", headers={"X-Api-Key": API_KEY}, timeout=5)
        if r2.status_code == 200:
            st.success(f"认证通过: {r2.json()}")
        else:
            st.error(f"认证失败: {r2.json()}")
    except Exception as e:
        st.error(f"连接失败: {e}")

st.info("👉 Day 2 会在这里加上传文档 + 问答输入框")
