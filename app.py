import streamlit as st
import os
import tempfile
from pathlib import Path

# Try to import all dependencies
try:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_anthropic import ChatAnthropic
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
except ImportError as e:
    st.error(f"❌ Missing dependency: {str(e)}")
    st.info("Please install required packages:")
    st.code("pip install streamlit langchain langchain-anthropic langchain-community langchain-text-splitters faiss-cpu sentence-transformers pypdf")
    st.stop()

# Page config
st.set_page_config(
    page_title="Research Paper RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .answer-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-top: 1rem;
    }
    .citation-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-top: 1rem;
        border-left: 4px solid #2ca02c;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📚 Research Paper RAG System")
st.markdown("Upload research papers and ask intelligent questions powered by RAG and LangChain")

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "loaded_files" not in st.session_state:
    st.session_state.loaded_files = []
if "api_key_set" not in st.session_state:
    st.session_state.api_key_set = False

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    api_key = st.text_input("Enter your Anthropic API Key", type="password")
    
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key
        st.session_state.api_key_set = True
        st.success("✅ API Key set")
    else:
        st.warning("⚠️ API Key required to use the app")
    
    st.markdown("---")
    
    chunk_size = st.slider("Chunk Size", min_value=100, max_value=2000, value=500, step=100)
    chunk_overlap = st.slider("Chunk Overlap", min_value=0, max_value=500, value=100, step=50)
    
    st.markdown("---")
    st.subheader("📖 Loaded Documents")
    if st.session_state.loaded_files:
        for file in st.session_state.loaded_files:
            st.write(f"✅ {file}")
    else:
        st.info("No documents loaded yet")

# Main tabs
tab1, tab2 = st.tabs(["📤 Upload & Index", "❓ Ask Questions"])

with tab1:
    st.header("Upload Research Papers")
    
    st.markdown("Upload one or more PDF files to get started")
    
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    if uploaded_files:
        st.info(f"📄 {len(uploaded_files)} file(s) selected")
        
        if st.button("🔄 Process & Index Documents", use_container_width=True, type="primary"):
            if not st.session_state.api_key_set:
                st.error("❌ Please enter your Anthropic API Key in the sidebar first")
            else:
                with st.spinner("📖 Processing documents..."):
                    try:
                        # Load documents
                        documents = []
                        temp_dir = tempfile.mkdtemp()
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for idx, uploaded_file in enumerate(uploaded_files):
                            status_text.text(f"Loading {uploaded_file.name}...")
                            file_path = Path(temp_dir) / uploaded_file.name
                            file_path.write_bytes(uploaded_file.getbuffer())
                            
                            loader = PyPDFLoader(str(file_path))
                            docs = loader.load()
                            documents.extend(docs)
                            
                            progress_bar.progress((idx + 1) / len(uploaded_files))
                        
                        st.success(f"✅ Loaded {len(documents)} pages from {len(uploaded_files)} PDF(s)")
                        
                        # Split documents
                        status_text.text("Splitting documents into chunks...")
                        text_splitter = RecursiveCharacterTextSplitter(
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            separators=["\n\n", "\n", " ", ""]
                        )
                        
                        splits = text_splitter.split_documents(documents)
                        st.success(f"✅ Created {len(splits)} text chunks")
                        
                        # Create embeddings and vector store
                        status_text.text("Creating embeddings (this may take a moment)...")
                        embeddings = HuggingFaceEmbeddings(
                            model_name="sentence-transformers/all-MiniLM-L6-v2"
                        )
                        
                        st.info("🔄 Building FAISS vector store...")
                        st.session_state.vector_store = FAISS.from_documents(
                            splits,
                            embeddings
                        )
                        
                        # Initialize the LLM
                        status_text.text("Initializing AI model...")
                        st.session_state.llm = ChatAnthropic(model="claude-opus-4-1", temperature=0.7)
                        
                        st.session_state.loaded_files = [f.name for f in uploaded_files]
                        
                        progress_bar.empty()
                        status_text.empty()
                        
                        st.success("✅ Documents indexed successfully!")
                        st.info("🎉 Go to the 'Ask Questions' tab to get started!")
                        
                    except Exception as e:
                        st.error(f"❌ Error processing documents:")
                        st.error(str(e))
                        st.info("💡 Make sure all PDF files are valid and readable")

with tab2:
    st.header("Ask Questions About Your Research")
    
    if not st.session_state.vector_store:
        st.warning("⚠️ Please upload and process documents first in the 'Upload & Index' tab")
        
        with st.expander("Need help getting started?"):
            st.markdown("""
            1. **Prepare your PDFs** - Have your research papers ready as PDF files
            2. **Add API Key** - Enter your Anthropic API Key in the sidebar
            3. **Upload & Index** - Go to the 'Upload & Index' tab and process your documents
            4. **Ask Questions** - Return here and start asking questions!
            
            **Example questions you can ask:**
            - What are the main findings?
            - What methodology was used?
            - What are the limitations?
            - How does this relate to X?
            """)
    else:
        st.success(f"✅ Ready to answer questions about {len(st.session_state.loaded_files)} document(s)")
        
        # Question input
        question = st.text_area(
            "Ask a question about your research papers:",
            placeholder="e.g., What are the main findings of this paper?",
            height=100
        )
        
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            retrieve_docs = st.checkbox("Show source documents", value=True)
        with col2:
            num_sources = st.number_input("Number of sources", min_value=1, max_value=5, value=3)
        with col3:
            search_button = st.button("🔍 Search", use_container_width=True, type="primary")
        
        if search_button and question:
            with st.spinner("🔍 Searching and analyzing..."):
                try:
                    # Retrieve relevant documents
                    retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": num_sources})
                    relevant_docs = retriever.invoke(question)
                    
                    # Prepare context
                    context = "\n\n".join([doc.page_content for doc in relevant_docs])
                    
                    # Create prompt
                    prompt = ChatPromptTemplate.from_template("""Based on the following context from research papers, answer the question comprehensively.

Context:
{context}

Question: {question}

Provide a detailed answer based on the context provided.""")
                    
                    # Create chain
                    chain = prompt | st.session_state.llm | StrOutputParser()
                    
                    # Get answer
                    answer = chain.invoke({
                        "context": context,
                        "question": question
                    })
                    
                    # Display answer
                    st.markdown('<div class="answer-box">', unsafe_allow_html=True)
                    st.subheader("📝 Answer")
                    st.markdown(answer)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Display source documents
                    if retrieve_docs and relevant_docs:
                        st.markdown('<div class="citation-box">', unsafe_allow_html=True)
                        st.subheader("📚 Source Documents")
                        
                        for i, doc in enumerate(relevant_docs, 1):
                            with st.expander(f"Source {i} - Page {doc.metadata.get('page', 'N/A')}"):
                                st.markdown(f"**File:** {doc.metadata.get('source', 'Unknown')}")
                                st.markdown(f"**Page:** {doc.metadata.get('page', 'N/A')}")
                                st.markdown("---")
                                content = doc.page_content
                                display_content = content[:600] + "..." if len(content) > 600 else content
                                st.write(display_content)
                        
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"❌ Error processing question:")
                    st.error(str(e))
        
        # Example questions
        st.markdown("---")
        st.subheader("💡 Example Questions")
        examples = [
            "What are the main research questions addressed?",
            "What methodology was used in this study?",
            "What are the key findings and conclusions?",
            "How does this work relate to previous research?",
            "What are the limitations of this study?"
        ]
        
        for example in examples:
            st.caption(f"• {example}")