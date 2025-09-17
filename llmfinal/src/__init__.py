"""
LLM-NCDM Student Assessment System

A comprehensive AI-powered student assessment system that combines 
Large Language Models (LLMs), Sentence-BERT (SBERT), and Normalized 
Concept Distance Modeling (NCD) to analyze student responses and 
provide detailed cognitive assessments.

Author: Your Name
Version: 1.0.0
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"
__license__ = "MIT"

# Package metadata
__title__ = "llm-ncdm-student-assessment"
__description__ = "AI-powered student assessment system using LLMs, SBERT, and NCD modeling"
__url__ = "https://github.com/yourusername/llm-ncdm-student-assessment"

# Main components
from .data_processor import DataProcessor
from .llm_concept_extractor import LLMConceptExtractor
from .sbert_qmatrix_generator import SBERTQMatrixGenerator
from .ncd_framework import NCDFramework
from .llm_cognitive_diagnosis import LLMCognitiveDiagnosis

__all__ = [
    "DataProcessor",
    "LLMConceptExtractor", 
    "SBERTQMatrixGenerator",
    "NCDFramework",
    "LLMCognitiveDiagnosis",
    "__version__",
    "__author__",
    "__email__",
    "__license__",
]
