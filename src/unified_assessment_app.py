"""
Unified Student Assessment System
Combines the ChatGPT-like interface with comprehensive LLM-NCDM assessment capabilities.
"""

import streamlit as st
import requests
import base64
from PIL import Image
import io
import json
from datetime import datetime
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from run_pipeline import StudentAssessmentPipeline
    from data_processor import DataProcessor
    from llm_concept_extractor import LLMConceptExtractor
    PIPELINE_AVAILABLE = True
except ImportError:
    PIPELINE_AVAILABLE = False
    st.warning("Assessment pipeline not available. Chat mode only.")

# Page configuration
st.set_page_config(
    page_title="Unified Student Assessment System",
    page_icon="🎓",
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
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        color: white;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: rgba(255, 255, 255, 0.2);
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
    }
</style>
""", unsafe_allow_html=True)

def get_openrouter_response(prompt, image, api_key, model, temperature, max_tokens):
    """Get response from OpenRouter API."""
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "Unified Student Assessment System"
    }
    
    # Prepare messages
    messages = []
    
    # Enhanced system message for educational context
    system_message = {
        "role": "system",
        "content": """You are an advanced AI assistant specialized in comprehensive student assessment and educational analysis. 
        You combine traditional assessment methods with modern AI capabilities to provide deep insights into student learning.
        
        Your capabilities include:
        - Analyzing student work (text and images) for concept understanding
        - Identifying learning gaps and misconceptions
        - Providing detailed cognitive assessments
        - Suggesting personalized learning interventions
        - Evaluating concept mastery levels
        - Generating educational recommendations
        
        When analyzing student responses:
        - Extract key educational concepts being demonstrated
        - Assess the depth of understanding shown
        - Identify specific areas of strength and weakness
        - Provide constructive, actionable feedback
        - Suggest next steps for learning progression
        
        When working with images:
        - Analyze mathematical work, diagrams, written responses
        - Look for problem-solving strategies and reasoning
        - Identify conceptual understanding vs procedural knowledge
        - Note presentation and communication skills
        
        Always be:
        - Educational and supportive
        - Specific in your analysis
        - Constructive in feedback
        - Focused on learning outcomes
        - Encouraging while honest about areas for improvement
        """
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
    """Display a chat message with enhanced styling."""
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

@st.cache_data
def load_pipeline_results():
    """Load results from the assessment pipeline."""
    reports_dir = Path("reports")
    
    if not reports_dir.exists():
        return None
    
    results = {}
    
    # Load available files
    file_mappings = {
        'student_mastery': 'student_mastery.csv',
        'item_difficulty': 'item_difficulty.csv',
        'final_report': 'final_report.json',
        'performance_analysis': 'performance_analysis.json',
        'concept_universe': 'concept_universe.json',
        'q_matrix_raw': 'q_matrix_raw.csv',
        'q_matrix_optimized': 'q_matrix_optimized.csv'
    }
    
    for key, filename in file_mappings.items():
        filepath = reports_dir / filename
        if filepath.exists():
            try:
                if filename.endswith('.csv'):
                    results[key] = pd.read_csv(filepath, index_col=0)
                elif filename.endswith('.json'):
                    with open(filepath, 'r') as f:
                        results[key] = json.load(f)
            except Exception as e:
                st.error(f"Error loading {filename}: {e}")
    
    return results

def chat_interface():
    """Main chat interface for student assessment."""
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Pre-configured settings
    API_KEY = ""  # Add your OpenRouter API key here
    MODEL = "openai/gpt-4o-mini"
    TEMPERATURE = 0.7
    MAX_TOKENS = 1500
    
    # Welcome message if no messages yet
    if not st.session_state.messages:
        st.markdown("""
        <div class="welcome-card">
            <h3>🎓 Welcome to the Unified Assessment System!</h3>
            <p>I'm your intelligent assistant for comprehensive student assessment analysis.</p>
            <p>I can analyze student work, extract learning concepts, identify knowledge gaps, and provide detailed educational insights.</p>
            <p><strong>Try asking:</strong></p>
            <p>• "Analyze this student's problem-solving approach"</p>
            <p>• "What concepts does this student need help with?"</p>
            <p>• "Evaluate the depth of understanding in this response"</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Display chat messages
    for message in st.session_state.messages:
        display_chat_message(
            message["role"], 
            message["content"], 
            message.get("image")
        )
    
    # Chat input section
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Image upload
        uploaded_image = st.file_uploader(
            "📷 Upload student work (optional)", 
            type=["png", "jpg", "jpeg", "gif", "bmp", "webp"],
            help="Upload an image of student work for visual analysis"
        )
    
    with col2:
        # Quick analysis buttons
        if st.button("🔍 Quick Concept Analysis"):
            if st.session_state.messages:
                prompt = "Based on our conversation, provide a summary of the key educational concepts discussed and any learning gaps identified."
                st.session_state.messages.append({"role": "user", "content": prompt})
                st.rerun()
    
    # Text input
    prompt = st.chat_input("Ask me anything about student assessment, upload work for analysis, or request educational insights...")
    
    if prompt:
        # Add user message to chat history
        user_message = {"role": "user", "content": prompt}
        if uploaded_image:
            user_message["image"] = uploaded_image
        st.session_state.messages.append(user_message)
        
        # Display user message
        display_chat_message("user", prompt, uploaded_image)
        
        # Generate AI response
        with st.spinner("🧠 Analyzing and generating insights..."):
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
                error_msg = "⏰ **Timeout Error:** The analysis took too long. Please try again."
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

def analytics_dashboard():
    """Analytics dashboard for comprehensive assessment data."""
    
    # Load or run pipeline
    col1, col2 = st.columns([3, 1])
    
    with col2:
        if PIPELINE_AVAILABLE and st.button("🚀 Run Assessment Pipeline", type="primary"):
            with st.spinner("Running comprehensive assessment pipeline..."):
                try:
                    pipeline = StudentAssessmentPipeline()
                    results = pipeline.run_complete_pipeline()
                    st.success("Assessment pipeline completed successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Pipeline failed: {e}")
    
    # Load results
    results = load_pipeline_results()
    
    if not results:
        st.warning("No assessment data available.")
        if PIPELINE_AVAILABLE:
            st.info("Click 'Run Assessment Pipeline' to generate comprehensive analysis data.")
        else:
            st.info("Assessment pipeline not available. Please ensure all dependencies are installed.")
        return
    
    # Dashboard tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "👥 Students", "🧠 Concepts", "📋 Q-Matrix"])
    
    with tab1:
        display_overview_dashboard(results)
    
    with tab2:
        display_student_dashboard(results)
    
    with tab3:
        display_concept_dashboard(results)
    
    with tab4:
        display_qmatrix_dashboard(results)

def display_overview_dashboard(results):
    """Display overview dashboard."""
    st.subheader("📈 Assessment Overview")
    
    # Key metrics
    if 'final_report' in results:
        report = results['final_report']
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Students", report['data_summary']['n_students'])
        
        with col2:
            st.metric("Total Questions", report['data_summary']['n_questions'])
        
        with col3:
            st.metric("Concepts Identified", report['n_concepts'])
        
        with col4:
            if 'accuracy' in report['model_performance']:
                st.metric("Model Accuracy", f"{report['model_performance']['accuracy']:.3f}")
    
    # Overall mastery distribution
    if 'student_mastery' in results:
        st.subheader("Overall Mastery Distribution")
        student_mastery_df = results['student_mastery']
        
        fig = px.histogram(
            student_mastery_df,
            x='Overall_Mastery',
            nbins=20,
            title="Distribution of Overall Student Mastery",
            labels={'Overall_Mastery': 'Overall Mastery Level', 'count': 'Number of Students'}
        )
        
        fig.add_vline(
            x=student_mastery_df['Overall_Mastery'].mean(),
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {student_mastery_df['Overall_Mastery'].mean():.3f}"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Concept mastery heatmap
        st.subheader("Student-Concept Mastery Heatmap")
        concept_cols = [col for col in student_mastery_df.columns 
                       if col not in ['Overall_Mastery', 'Strongest_Concept', 'Weakest_Concept']]
        
        mastery_data = student_mastery_df[concept_cols]
        
        fig = px.imshow(
            mastery_data.T,
            labels=dict(x="Students", y="Concepts", color="Mastery Level"),
            x=mastery_data.index,
            y=concept_cols,
            color_continuous_scale="RdYlBu_r",
            aspect="auto"
        )
        
        fig.update_layout(
            title="Student Concept Mastery Heatmap",
            xaxis_title="Students",
            yaxis_title="Concepts",
            height=600
        )
        
        st.plotly_chart(fig, use_container_width=True)

def display_student_dashboard(results):
    """Display student analysis dashboard."""
    st.subheader("👥 Individual Student Analysis")
    
    if 'student_mastery' not in results:
        st.error("Student mastery data not available.")
        return
    
    student_mastery_df = results['student_mastery']
    students = list(student_mastery_df.index)
    
    # Student selector
    selected_student = st.selectbox("Select Student for Detailed Analysis", students)
    
    if selected_student:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Student radar chart
            student_data = student_mastery_df.loc[selected_student]
            concept_cols = [col for col in student_mastery_df.columns 
                           if col not in ['Overall_Mastery', 'Strongest_Concept', 'Weakest_Concept']]
            
            concepts = concept_cols
            values = [student_data[col] for col in concepts]
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=concepts,
                fill='toself',
                name=selected_student,
                line_color='blue'
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                title=f"Concept Mastery Profile: {selected_student}",
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Student metrics
            st.subheader("Student Performance Metrics")
            st.metric("Overall Mastery", f"{student_data['Overall_Mastery']:.3f}")
            st.metric("Strongest Concept", student_data['Strongest_Concept'])
            st.metric("Weakest Concept", student_data['Weakest_Concept'])
            
            # Recommendations
            if 'performance_analysis' in results:
                performance_analysis = results['performance_analysis']
                recommendations = performance_analysis['student_recommendations'].get(selected_student, {})
                
                if recommendations:
                    st.subheader("🎯 Personalized Recommendations")
                    
                    priority_interventions = recommendations.get('priority_interventions', [])
                    if priority_interventions:
                        st.write("**Priority Interventions:**")
                        for intervention in priority_interventions:
                            st.markdown(f"""
                            <div class="metric-card">
                                <strong>{intervention['concept']}</strong><br>
                                Mastery Level: {intervention['mastery_level']:.3f}<br>
                                Urgency: {intervention['urgency']}
                            </div>
                            """, unsafe_allow_html=True)

def display_concept_dashboard(results):
    """Display concept analysis dashboard."""
    st.subheader("🧠 Concept Analysis")
    
    if 'performance_analysis' not in results:
        st.error("Performance analysis data not available.")
        return
    
    performance_analysis = results['performance_analysis']
    concept_stats = performance_analysis['concept_stats']
    
    # Concept difficulty overview
    concepts = list(concept_stats.keys())
    avg_mastery = [concept_stats[c]['avg_mastery'] for c in concepts]
    students_struggling = [concept_stats[c]['students_struggling'] for c in concepts]
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Average Concept Mastery', 'Students Struggling by Concept'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Average mastery bar chart
    fig.add_trace(
        go.Bar(x=concepts, y=avg_mastery, name="Avg Mastery", marker_color='lightblue'),
        row=1, col=1
    )
    
    # Students struggling bar chart
    fig.add_trace(
        go.Bar(x=concepts, y=students_struggling, name="Students Struggling", marker_color='lightcoral'),
        row=1, col=2
    )
    
    fig.update_layout(
        title="Concept Analysis Overview",
        height=500,
        showlegend=False
    )
    
    fig.update_xaxes(tickangle=45)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed concept statistics
    st.subheader("Detailed Concept Statistics")
    concept_df = pd.DataFrame(concept_stats).T
    concept_df.columns = ['Avg Mastery', 'Std Mastery', 'Students Mastered', 'Students Struggling']
    concept_df = concept_df.round(3)
    
    st.dataframe(concept_df, use_container_width=True)

def display_qmatrix_dashboard(results):
    """Display Q-matrix analysis dashboard."""
    st.subheader("📋 Q-Matrix Analysis")
    
    # Q-matrix selector
    qmatrix_type = st.selectbox(
        "Select Q-Matrix Type",
        ["Raw", "Optimized"]
    )
    
    qmatrix_key = f'q_matrix_{qmatrix_type.lower()}'
    
    if qmatrix_key in results:
        qmatrix = results[qmatrix_key]
        
        # Q-matrix heatmap
        st.subheader(f"{qmatrix_type} Q-Matrix Visualization")
        
        fig = px.imshow(
            qmatrix.T,
            labels=dict(x="Questions", y="Concepts", color="Q-Value"),
            color_continuous_scale="Blues",
            aspect="auto"
        )
        
        fig.update_layout(
            title=f"{qmatrix_type} Q-Matrix",
            height=600
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Q-matrix statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Q-Matrix Statistics")
            st.metric("Shape", f"{qmatrix.shape[0]} × {qmatrix.shape[1]}")
            st.metric("Sparsity", f"{(qmatrix == 0).sum().sum() / qmatrix.size:.3f}")
            st.metric("Average Q-Value", f"{qmatrix.values.mean():.3f}")
        
        with col2:
            st.subheader("Coverage Statistics")
            concepts_per_question = (qmatrix > 0).sum(axis=1)
            questions_per_concept = (qmatrix > 0).sum(axis=0)
            
            st.metric("Avg Concepts per Question", f"{concepts_per_question.mean():.2f}")
            st.metric("Avg Questions per Concept", f"{questions_per_concept.mean():.2f}")
    else:
        st.error(f"{qmatrix_type} Q-matrix not available.")

def main():
    """Main application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎓 Unified Student Assessment System</h1>', unsafe_allow_html=True)
    st.markdown("**AI-Powered Chat Interface + Comprehensive LLM-NCDM Assessment Analytics**")
    
    # Enhanced sidebar
    with st.sidebar:
        st.markdown("### 🎯 System Modes")
        
        # Mode selector
        mode = st.radio(
            "Select Mode",
            ["💬 Interactive Chat", "📊 Analytics Dashboard"],
            help="Choose between chat interface or comprehensive analytics"
        )
        
        st.markdown("---")
        
        # Session info
        st.markdown("### 📊 Session Info")
        
        if "messages" in st.session_state:
            st.metric("Chat Messages", len(st.session_state.messages))
        
        # Pipeline status
        if PIPELINE_AVAILABLE:
            st.markdown('<div class="api-status success">✅ Full System Ready</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="api-status warning">⚠️ Chat Mode Only</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Action buttons
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear Chat", help="Clear chat history"):
                if "messages" in st.session_state:
                    st.session_state.messages = []
                    st.rerun()
        
        with col2:
            if "messages" in st.session_state and st.session_state.messages:
                # Export chat data
                serializable_messages = []
                for msg in st.session_state.messages:
                    serializable_msg = {
                        "role": msg["role"],
                        "content": msg["content"]
                    }
                    if "image" in msg and msg["image"] is not None:
                        serializable_msg["has_image"] = True
                        serializable_msg["image_name"] = getattr(msg["image"], 'name', 'uploaded_image')
                    serializable_messages.append(serializable_msg)
                
                chat_data = {
                    "timestamp": datetime.now().isoformat(),
                    "messages": serializable_messages,
                    "system": "Unified Student Assessment System"
                }
                
                st.download_button(
                    label="📥 Export",
                    data=json.dumps(chat_data, indent=2),
                    file_name=f"assessment_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    help="Download chat history"
                )
        
        # Quick tips
        st.markdown("---")
        st.markdown("### 💡 System Features")
        st.markdown("""
        **Chat Mode:**
        - AI-powered assessment analysis
        - Image analysis of student work
        - Concept extraction and evaluation
        - Personalized recommendations
        
        **Analytics Mode:**
        - Comprehensive assessment pipeline
        - Student mastery modeling
        - Concept difficulty analysis
        - Q-matrix visualization
        """)
    
    # Main content area
    if mode == "💬 Interactive Chat":
        chat_interface()
    else:
        analytics_dashboard()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: rgba(255, 255, 255, 0.9); font-size: 0.9rem; 
                margin-top: 2rem; padding: 1.5rem; background: rgba(255, 255, 255, 0.1); 
                border-radius: 20px; backdrop-filter: blur(15px); border: 1px solid rgba(255, 255, 255, 0.2);">
        <p>🎓 Unified Student Assessment System</p>
        <p>Combining AI Chat Interface with Comprehensive Educational Analytics</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()