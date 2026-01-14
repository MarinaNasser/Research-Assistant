import streamlit as st

st.set_page_config(page_title="Test", page_icon="🧪")

st.title("🧪 Streamlit Test")
st.success("✅ Streamlit is working!")

st.write("Testing imports...")

try:
    import langchain
    st.write("✅ LangChain")
except:
    st.error("❌ LangChain failed to import")

try:
    import langchain_anthropic
    st.write("✅ LangChain Anthropic")
except:
    st.error("❌ LangChain Anthropic failed to import")

try:
    import langchain_community
    st.write("✅ LangChain Community")
except:
    st.error("❌ LangChain Community failed to import")

try:
    import faiss
    st.write("✅ FAISS")
except:
    st.error("❌ FAISS failed to import")

try:
    from sentence_transformers import SentenceTransformer
    st.write("✅ Sentence Transformers")
except:
    st.error("❌ Sentence Transformers failed to import")

try:
    from PyPDF2 import PdfReader
    st.write("✅ PyPDF")
except:
    st.error("❌ PyPDF failed to import")

st.write("---")
st.success("All tests completed!")