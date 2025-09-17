"""
Standalone Question Analyzer - AI Chat Assistant
A ChatGPT-like interface for student assessment analysis with image and text support.
"""

import streamlit as st
import requests
import base64
from PIL import Image
import io
import json
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Question Analyzer - AI Chat Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS for modern, professional interface
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Inter', sans-serif;
        min-height: 100vh;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        color: #000000;
        text-align: center;
        margin-bottom: 1.5rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
        letter-spacing: -0.02em;
    }
    
    .chat-container {
        max-width: 1000px;
        margin: 0 auto;
        padding: 2rem;
        background: rgba(255, 255, 255, 0.98);
        border-radius: 24px;
        box-shadow: 0 25px 50px rgba(0,0,0,0.15);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Sidebar improvements */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        border-radius: 0 20px 20px 0;
    }
    
    .css-1d391kg .css-1v0mbdj {
        background: transparent;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f8f9ff 0%, #e8f0ff 100%);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(102, 126, 234, 0.1);
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    }
    
    /* Status indicators */
    .api-status {
        padding: 1.2rem;
        border-radius: 16px;
        margin: 1rem 0;
        font-weight: 600;
        box-shadow: 0 6px 16px rgba(0,0,0,0.1);
        text-align: center;
        font-size: 0.95rem;
    }
    
    .api-status.success {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        border: none;
    }
    
    .api-status.warning {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        border: none;
    }
    
    .api-status.error {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        color: white;
        border: none;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 16px;
        padding: 0.8rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 6px 16px rgba(102, 126, 234, 0.3);
        font-size: 0.95rem;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
    }
    
    /* File uploader styling */
    .stFileUploader > div {
        border-radius: 16px;
        border: 2px dashed #667eea;
        background: rgba(102, 126, 234, 0.03);
        transition: all 0.3s ease;
    }
    
    .stFileUploader > div:hover {
        background: rgba(102, 126, 234, 0.08);
        border-color: #5a6fd8;
    }
    
    /* Chat input styling */
    .stChatInput > div > div > div > div {
        border-radius: 28px;
        border: 2px solid #e0e0e0;
        background: white;
        box-shadow: 0 6px 16px rgba(0,0,0,0.08);
        transition: all 0.3s ease;
    }
    
    .stChatInput > div > div > div > div:focus-within {
        border-color: #667eea;
        box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.1);
    }
    
    /* Spinner styling */
    .stSpinner > div {
        border-color: #667eea transparent #667eea transparent;
        border-width: 3px;
    }
    
    /* Footer styling */
    .footer {
        text-align: center;
        color: rgba(255, 255, 255, 0.9);
        font-size: 0.9rem;
        margin-top: 2rem;
        padding: 1.5rem;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Welcome message styling */
    .welcome-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 2.5rem;
        border-radius: 24px;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 15px 35px rgba(240, 147, 251, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .welcome-card h3 {
        font-size: 1.8rem;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    
    .welcome-card p {
        font-size: 1.1rem;
        line-height: 1.6;
        margin-bottom: 0.8rem;
        opacity: 0.95;
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .chat-container {
            padding: 1.5rem;
            margin: 1rem;
            border-radius: 20px;
        }
        
        .main-header {
            font-size: 2.2rem;
        }
        
        .welcome-card {
            padding: 2rem;
            margin: 1.5rem 0;
        }
        
        .welcome-card h3 {
            font-size: 1.5rem;
        }
        
        .welcome-card p {
            font-size: 1rem;
        }
    }
    
    /* Loading animation */
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
    
    .loading {
        animation: pulse 2s infinite;
    }
</style>
""", unsafe_allow_html=True)

def get_openrouter_response(prompt, image, api_key, model, temperature, max_tokens):
    """Get response from OpenRouter API."""
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8502",  # Different port for standalone
        "X-Title": "Question Analyzer - AI Chat Assistant"
    }
    
    # Prepare messages
    messages = []
    
    # System message for context
    system_message = {
        "role": "system",
        "content": """You are an AI assistant specialized in student assessment and educational analysis. 
        You help teachers and educators analyze student work, identify learning concepts, and provide insights about student performance.
        
        When analyzing images:
        - Look for mathematical problems, scientific concepts, diagrams, or written work
        - Identify key concepts and learning objectives
        - Assess the quality and correctness of student responses
        - Provide constructive feedback and suggestions for improvement
        
        When answering questions:
        - Be educational and supportive
        - Provide clear explanations
        - Suggest teaching strategies when appropriate
        - Focus on learning outcomes and student development
        
        Always be encouraging and help identify both strengths and areas for improvement."""
    }
    messages.append(system_message)
    
    # Add chat history (last 10 messages to avoid token limits)
    for msg in st.session_state.messages[-10:]:
        if msg["role"] != "system":
            messages.append({"role": msg["role"], "content": msg["content"]})
    
    # Prepare current message
    current_message = {"role": "user", "content": prompt}
    
    # Handle image if provided
    if image:
        # Convert image to base64
        image_bytes = image.read()
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Determine image format
        image_format = image.type.split('/')[-1] if image.type else 'jpeg'
        
        # Add image to message content
        current_message["content"] = [
            {
                "type": "text",
                "text": prompt
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/{image_format};base64,{image_base64}"
                }
            }
        ]
    
    messages.append(current_message)
    
    # Prepare request payload
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False
    }
    
    # Make API request
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    
    if response.status_code == 200:
        result = response.json()
        return result["choices"][0]["message"]["content"]
    else:
        error_detail = response.json().get("error", {}).get("message", "Unknown error")
        raise Exception(f"API Error {response.status_code}: {error_detail}")

def display_chat_message(role, content, image=None):
    """Display a chat message with enhanced styling and error handling."""
    try:
        if role == "user":
            avatar = "👤"
            gradient = "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"
            avatar_gradient = "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)"
            alignment = "margin-left: auto; border-bottom-right-radius: 8px;"
            message_width = "85%"
        else:
            avatar = "🤖"
            gradient = "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)"
            avatar_gradient = "linear-gradient(135deg, #fa709a 0%, #fee140 100%)"
            alignment = "margin-right: auto; border-bottom-left-radius: 8px;"
            message_width = "90%"
        
        with st.container():
            col1, col2 = st.columns([0.1, 0.9])
            
            with col1:
                st.markdown(f"""
                <div style="
                    width: 45px; 
                    height: 45px; 
                    border-radius: 50%; 
                    background: {avatar_gradient}; 
                    color: white; 
                    display: flex; 
                    align-items: center; 
                    justify-content: center; 
                    font-size: 1.3rem;
                    margin: 0 auto;
                    box-shadow: 0 6px 12px rgba(0,0,0,0.15);
                    border: 2px solid rgba(255,255,255,0.3);
                ">
                    {avatar}
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                if image and role == "user":
                    try:
                        st.image(image, caption="📷 Uploaded Image", width=280, use_container_width=False)
                    except Exception as e:
                        st.error(f"Error displaying image: {str(e)}")
                
                # Escape HTML in content to prevent XSS
                import html
                safe_content = html.escape(str(content))
                
                st.markdown(f"""
                <div style="
                    background: {gradient}; 
                    color: white;
                    padding: 1.2rem 1.5rem; 
                    border-radius: 20px; 
                    margin: 0.5rem 0;
                    {alignment}
                    max-width: {message_width};
                    box-shadow: 0 6px 16px rgba(0,0,0,0.12);
                    transition: transform 0.2s ease, box-shadow 0.2s ease;
                    line-height: 1.6;
                    font-size: 0.95rem;
                    border: 1px solid rgba(255,255,255,0.1);
                ">
                    {safe_content}
                </div>
                """, unsafe_allow_html=True)
                
    except Exception as e:
        st.error(f"Error displaying message: {str(e)}")
        # Fallback to simple display
        st.write(f"**{role.title()}:** {content}")

def main():
    """Main Question Analyzer application."""
    
    # Header
    st.markdown('<h1 class="main-header">📚 Student Assessment Assistant</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Pre-configured settings (hidden from user)
    API_KEY = ""
    MODEL = "openai/gpt-4o-mini"
    TEMPERATURE = 0.7
    MAX_TOKENS = 1000
    
    # Enhanced sidebar
    with st.sidebar:
        st.markdown("### 📊 Session Info")
        
        # Session metrics
        st.metric("Messages in Chat", len(st.session_state.messages))
        
        # API Status
        st.markdown('<div class="api-status success">✅ AI Ready</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Action buttons
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear", help="Clear chat history"):
                st.session_state.messages = []
                st.rerun()
        
        with col2:
            if st.session_state.messages:
                # Create serializable chat data (exclude images)
                serializable_messages = []
                for msg in st.session_state.messages:
                    serializable_msg = {
                        "role": msg["role"],
                        "content": msg["content"]
                    }
                    # Add image info if present (but not the actual image object)
                    if "image" in msg and msg["image"] is not None:
                        serializable_msg["has_image"] = True
                        serializable_msg["image_name"] = getattr(msg["image"], 'name', 'uploaded_image')
                    serializable_messages.append(serializable_msg)
                
                chat_data = {
                    "timestamp": datetime.now().isoformat(),
                    "messages": serializable_messages,
                    "model": MODEL,
                    "settings": {
                        "temperature": TEMPERATURE,
                        "max_tokens": MAX_TOKENS
                    }
                }
                
                st.download_button(
                    label="📥 Export",
                    data=json.dumps(chat_data, indent=2),
                    file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    help="Download chat history"
                )
        
        # Quick tips
        st.markdown("---")
        st.markdown("### 💡 Quick Tips")
        st.markdown("""
        - Upload images of student work
        - Ask about learning concepts
        - Get assessment insights
        - Analyze student progress
        """)
    
    # Main chat interface
    # Welcome message if no messages yet
    if not st.session_state.messages:
        st.markdown("""
        <div class="welcome-card">
            <h3>👋 Welcome!</h3>
            <p>I'm your intelligent assistant for student assessment analysis.</p>
            <p>You can ask me questions about student work, upload images for analysis, or get insights on learning concepts.</p>
            <p><strong>Try asking:</strong> "Analyze this student's math homework" or "What concepts does this student need help with?"</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Display chat messages
    for message in st.session_state.messages:
        display_chat_message(
            message["role"], 
            message["content"], 
            message.get("image")
        )
    
    # Chat input section - API key is pre-configured
    
    # Image upload
    uploaded_image = st.file_uploader(
        "📷 Upload an image (optional)", 
        type=["png", "jpg", "jpeg", "gif", "bmp", "webp"],
        help="Upload an image to analyze along with your question"
    )
    
    # Text input
    prompt = st.chat_input("Ask me anything about student assessment, concepts, or upload an image for analysis...")
    
    if prompt:
        # Add user message to chat history
        user_message = {"role": "user", "content": prompt}
        if uploaded_image:
            user_message["image"] = uploaded_image
        st.session_state.messages.append(user_message)
        
        # Display user message
        display_chat_message("user", prompt, uploaded_image)
        
        # Generate AI response
        with st.spinner("🤔 AI is thinking..."):
            try:
                response = get_openrouter_response(
                    prompt, 
                    uploaded_image, 
                    API_KEY, 
                    MODEL, 
                    TEMPERATURE, 
                    MAX_TOKENS
                )
                
                # Display assistant response
                display_chat_message("assistant", response)
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})
                
            except requests.exceptions.Timeout:
                error_msg = "⏰ **Timeout Error:** The request took too long. Please try again."
                display_chat_message("assistant", error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
            except requests.exceptions.ConnectionError:
                error_msg = "🌐 **Connection Error:** Please check your internet connection and try again."
                display_chat_message("assistant", error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
            except Exception as e:
                error_msg = f"❌ **Error:** {str(e)}"
                display_chat_message("assistant", error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
        
        # Clear the uploaded image after processing
        if uploaded_image:
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div class="footer">
        <p>📚 Student Assessment Assistant</p>
        <p>Specialized for educational analysis</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
