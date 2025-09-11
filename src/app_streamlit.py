"""
Streamlit dashboard for interactive student assessment analysis.
Provides visualization and analysis tools for NCD model results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from run_pipeline import StudentAssessmentPipeline

# Page configuration
st.set_page_config(
    page_title="Student Assessment Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .concept-tag {
        background-color: #e1f5fe;
        color: #01579b;
        padding: 0.2rem 0.5rem;
        border-radius: 1rem;
        font-size: 0.8rem;
        margin: 0.1rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_pipeline_results():
    """Load results from the pipeline."""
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

def create_mastery_heatmap(student_mastery_df):
    """Create heatmap of student concept mastery."""
    # Select only concept columns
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
    
    return fig

def create_mastery_distribution(student_mastery_df):
    """Create distribution plot of overall mastery."""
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
    
    return fig

def create_concept_difficulty_chart(performance_analysis):
    """Create chart showing concept difficulty across students."""
    concept_stats = performance_analysis['concept_stats']
    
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
    
    return fig

def create_student_radar_chart(student_mastery_df, student_id):
    """Create radar chart for individual student."""
    if student_id not in student_mastery_df.index:
        return None
    
    student_data = student_mastery_df.loc[student_id]
    concept_cols = [col for col in student_mastery_df.columns 
                   if col not in ['Overall_Mastery', 'Strongest_Concept', 'Weakest_Concept']]
    
    concepts = concept_cols
    values = [student_data[col] for col in concepts]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=concepts,
        fill='toself',
        name=student_id,
        line_color='blue'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        title=f"Concept Mastery Profile: {student_id}",
        height=500
    )
    
    return fig

def display_student_recommendations(performance_analysis, student_id):
    """Display recommendations for a specific student."""
    recommendations = performance_analysis['student_recommendations'].get(student_id, {})
    
    if not recommendations:
        st.warning(f"No recommendations found for {student_id}")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔴 Priority Interventions")
        priority_interventions = recommendations.get('priority_interventions', [])
        
        if priority_interventions:
            for intervention in priority_interventions:
                st.markdown(f"""
                <div class="metric-card">
                    <strong>{intervention['concept']}</strong><br>
                    Mastery Level: {intervention['mastery_level']:.3f}<br>
                    Urgency: {intervention['urgency']}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("No priority interventions needed!")
    
    with col2:
        st.subheader("🟡 Reinforcement Opportunities")
        reinforcement_opportunities = recommendations.get('reinforcement_opportunities', [])
        
        if reinforcement_opportunities:
            for opportunity in reinforcement_opportunities:
                st.markdown(f"""
                <div class="metric-card">
                    <strong>{opportunity['concept']}</strong><br>
                    Mastery Level: {opportunity['mastery_level']:.3f}<br>
                    Potential: {opportunity['potential']}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No reinforcement opportunities identified.")

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📊 Student Assessment Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("**LLM + SBERT + NCD Model for Student Knowledge Assessment**")
    
    # Sidebar
    st.sidebar.title("Navigation")
    
    # Load or run pipeline
    if st.sidebar.button("🚀 Run Pipeline", type="primary"):
        with st.spinner("Running student assessment pipeline..."):
            try:
                pipeline = StudentAssessmentPipeline()
                results = pipeline.run_complete_pipeline()
                st.success("Pipeline completed successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"Pipeline failed: {e}")
    
    # Load results
    results = load_pipeline_results()
    
    if not results:
        st.warning("No pipeline results found. Please run the pipeline first.")
        st.info("Click 'Run Pipeline' in the sidebar to generate sample data and run the analysis.")
        return
    
    # Navigation
    page = st.sidebar.selectbox(
        "Select Page",
        ["Overview", "Student Analysis", "Concept Analysis", "Model Performance", "Q-Matrix Visualization"]
    )
    
    if page == "Overview":
        display_overview(results)
    elif page == "Student Analysis":
        display_student_analysis(results)
    elif page == "Concept Analysis":
        display_concept_analysis(results)
    elif page == "Model Performance":
        display_model_performance(results)
    elif page == "Q-Matrix Visualization":
        display_qmatrix_analysis(results)

def display_overview(results):
    """Display overview page."""
    st.header("📈 Overview")
    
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
        fig = create_mastery_distribution(results['student_mastery'])
        st.plotly_chart(fig, use_container_width=True)
    
    # Concept mastery heatmap
    if 'student_mastery' in results:
        st.subheader("Student-Concept Mastery Heatmap")
        fig = create_mastery_heatmap(results['student_mastery'])
        st.plotly_chart(fig, use_container_width=True)

def display_student_analysis(results):
    """Display student analysis page."""
    st.header("👥 Student Analysis")
    
    if 'student_mastery' not in results:
        st.error("Student mastery data not available.")
        return
    
    student_mastery_df = results['student_mastery']
    students = list(student_mastery_df.index)
    
    # Student selector
    selected_student = st.selectbox("Select Student", students)
    
    if selected_student:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Student radar chart
            fig = create_student_radar_chart(student_mastery_df, selected_student)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Student metrics
            student_data = student_mastery_df.loc[selected_student]
            
            st.subheader("Student Metrics")
            st.metric("Overall Mastery", f"{student_data['Overall_Mastery']:.3f}")
            st.metric("Strongest Concept", student_data['Strongest_Concept'])
            st.metric("Weakest Concept", student_data['Weakest_Concept'])
        
        # Recommendations
        if 'performance_analysis' in results:
            st.subheader("Personalized Recommendations")
            display_student_recommendations(results['performance_analysis'], selected_student)

def display_concept_analysis(results):
    """Display concept analysis page."""
    st.header("🧠 Concept Analysis")
    
    if 'performance_analysis' not in results:
        st.error("Performance analysis data not available.")
        return
    
    performance_analysis = results['performance_analysis']
    
    # Concept difficulty overview
    st.subheader("Concept Difficulty Overview")
    fig = create_concept_difficulty_chart(performance_analysis)
    st.plotly_chart(fig, use_container_width=True)
    
    # Concept details table
    st.subheader("Detailed Concept Statistics")
    concept_stats = performance_analysis['concept_stats']
    
    concept_df = pd.DataFrame(concept_stats).T
    concept_df.columns = ['Avg Mastery', 'Std Mastery', 'Students Mastered', 'Students Struggling']
    concept_df = concept_df.round(3)
    
    st.dataframe(concept_df, use_container_width=True)

def display_model_performance(results):
    """Display model performance page."""
    st.header("⚙️ Model Performance")
    
    if 'final_report' in results:
        report = results['final_report']
        model_performance = report['model_performance']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Classification Metrics")
            st.metric("Accuracy", f"{model_performance.get('accuracy', 0):.3f}")
            st.metric("Precision", f"{model_performance.get('precision', 0):.3f}")
            st.metric("Recall", f"{model_performance.get('recall', 0):.3f}")
            st.metric("F1 Score", f"{model_performance.get('f1_score', 0):.3f}")
        
        with col2:
            st.subheader("Model Statistics")
            st.metric("Log Likelihood", f"{model_performance.get('log_likelihood', 0):.2f}")
            st.metric("Parameters", model_performance.get('n_parameters', 0))
    
    # Display training history if available
    training_file = Path("reports/training_metrics.csv")
    if training_file.exists():
        st.subheader("Training Progress")
        training_df = pd.read_csv(training_file)
        
        fig = px.line(
            training_df, 
            x='iteration', 
            y='log_likelihood',
            title="Training Log-Likelihood Over Time"
        )
        st.plotly_chart(fig, use_container_width=True)

def display_qmatrix_analysis(results):
    """Display Q-matrix analysis page."""
    st.header("📋 Q-Matrix Analysis")
    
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

if __name__ == "__main__":
    main()
