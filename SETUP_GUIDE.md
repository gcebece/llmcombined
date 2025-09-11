# LLM-NCDM Student Assessment System - Setup Guide

## 📋 **What Your Friend Needs to Do After Getting the Code**

### **Prerequisites**
- **Python 3.9+** (recommended: Python 3.11)
- **Git** for cloning the repository
- **At least 4GB RAM** (8GB recommended for better LLM performance)
- **Windows/Linux/macOS** (tested on Windows)

---

## 🚀 **Step-by-Step Installation**

### **1. Clone/Download the Project**
```bash
# If using Git
git clone <repository-url>
cd LLM-NCDM-Student-Assessment

# Or extract the ZIP file to a folder
```

### **2. Create Python Virtual Environment**
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate
```

### **3. Install Python Dependencies**
```bash
# Install all required packages
pip install -r requirements.txt

# If requirements.txt is missing, install manually:
pip install streamlit pandas numpy scikit-learn sentence-transformers plotly requests pillow pytesseract opencv-python
```

### **4. Install Ollama (Local LLM)**
```bash
# Download and install Ollama from: https://ollama.ai/download

# After installation, pull the required model:
ollama pull llama3.2:3b

# Start Ollama server (usually starts automatically)
ollama serve
```

### **5. Install Tesseract OCR (for image processing)**
**Windows:**
- Download from: https://github.com/UB-Mannheim/tesseract/wiki
- Install and add to PATH
- Or use: `winget install UB-Mannheim.Tesseract`

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

### **6. Verify Installation**
```bash
# Test Python environment
python --version
pip list

# Test Ollama
ollama list
ollama run llama3.2:3b "Hello"

# Test Tesseract
tesseract --version
```

---

## ▶️ **Running the Project**

### **1. Run the Complete Pipeline**
```bash
# Navigate to project directory
cd LLM-NCDM-Student-Assessment

# Activate virtual environment
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Run the assessment pipeline
python src/run_pipeline.py
```

### **2. Launch the Dashboard**
```bash
# Start Streamlit dashboard
streamlit run src/app_streamlit.py

# Open browser to: http://localhost:8501
```

---

## 📁 **Project Structure**
```
LLM-NCDM-Student-Assessment/
├── src/                          # Source code
│   ├── run_pipeline.py          # Main pipeline script
│   ├── app_streamlit.py         # Dashboard application
│   ├── data_processor.py        # Data handling
│   ├── llm_concept_extractor.py # LLM integration
│   ├── ncd_framework.py         # NCD modeling
│   └── sbert_qmatrix_generator.py # Q-matrix generation
├── data/                        # Data files
│   ├── raw/                     # Input data
│   └── processed/               # Processed data
├── reports/                     # Generated reports
├── requirements.txt             # Python dependencies
└── README.md                   # Project documentation
```

---

## 🔧 **Configuration Options**

### **LLM Model Selection**
Edit `src/llm_concept_extractor.py`:
```python
# For better performance (requires more RAM):
model_name = "llama3.2-vision:11b"

# For lower resource usage:
model_name = "llama3.2:3b"  # Current default
```

### **Ollama Server URL**
If running Ollama on different port/server:
```python
ollama_url = "http://localhost:11434"  # Default
```

---

## 📊 **Using the System**

### **1. Dashboard Features**
- **Overview**: Student performance summary
- **Student Analysis**: Individual student profiles
- **Concept Analysis**: Learning difficulty insights
- **Model Performance**: Training metrics
- **Q-Matrix Visualization**: Concept relationships

### **2. Adding Custom Data**
Replace sample data in `data/raw/`:
- `sample_questions.csv` - Your questions
- `sample_responses.csv` - Student responses

**Required CSV format:**
```csv
# Questions CSV
question_id,question_text,subject,difficulty,concepts

# Responses CSV  
student_id,question_id,response_text,score
```

### **3. Image Support**
Add image column to responses CSV:
```csv
student_id,question_id,response_text,response_image_path,score
```

---

## 🐛 **Troubleshooting**

### **Common Issues & Solutions**

**1. Ollama Connection Error**
```bash
# Check if Ollama is running
ollama list

# Restart Ollama service
ollama serve
```

**2. Memory Issues with LLM**
- Use smaller model: `llama3.2:3b` instead of `llama3.2-vision:11b`
- Close other applications to free RAM

**3. Tesseract Not Found**
- Ensure Tesseract is installed and in PATH
- On Windows, add installation directory to system PATH

**4. Python Package Conflicts**
```bash
# Create fresh environment
rm -rf .venv
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**5. Streamlit Port Issues**
```bash
# Use different port
streamlit run src/app_streamlit.py --server.port 8502
```

---

## 📈 **Expected Results**

After successful setup, your friend should see:
- ✅ Pipeline completes without errors
- ✅ Concepts identified (10-20 unique concepts)
- ✅ Model accuracy: ~100% convergence
- ✅ Interactive dashboard at localhost:8501
- ✅ Student performance analytics
- ✅ Concept mastery visualizations

---

## 🆘 **Getting Help**

**If issues persist:**
1. Check all dependencies are installed correctly
2. Verify Ollama model is downloaded: `ollama list`
3. Ensure virtual environment is activated
4. Check Python version compatibility (3.9+)
5. Review error logs in terminal output

**System Requirements Met:**
- ✅ Python 3.9+ installed
- ✅ Virtual environment created
- ✅ All pip packages installed
- ✅ Ollama installed and running
- ✅ Tesseract OCR installed
- ✅ At least 4GB RAM available

---

## 🎯 **Quick Start Commands**
```bash
# Complete setup in one go:
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2:3b
python src/run_pipeline.py
streamlit run src/app_streamlit.py
```

**Success Indicator:** Dashboard opens at http://localhost:8501 with student assessment analytics!
