# 🚀 Unified Student Assessment System - Quick Setup Guide

This guide will help you get the unified system running in under 10 minutes!

## ⚡ Super Quick Start (Windows)

1. **Download/Clone the project**
2. **Double-click `run_unified_system.bat`**
3. **Wait for installation and startup**
4. **Open http://localhost:8501 in your browser**
5. **Start using the system!**

## 📋 Step-by-Step Setup

### Step 1: Prerequisites Check
```bash
# Check Python version (need 3.9+)
python --version

# If Python not installed, download from: https://python.org
```

### Step 2: Project Setup
```bash
# Option A: Clone from Git
git clone <your-repo-url>
cd unified-student-assessment

# Option B: Download and extract ZIP file
# Then navigate to the folder
```

### Step 3: Environment Setup
```bash
# Create virtual environment (recommended)
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 4: Optional - Full Analytics Setup
For complete functionality, install Ollama:

```bash
# 1. Download Ollama from: https://ollama.ai/download
# 2. Install and start Ollama
# 3. Pull the model:
ollama pull llama3.2:3b
ollama serve
```

### Step 5: Launch the System
```bash
# Windows - Easy way:
run_unified_system.bat

# Manual way:
streamlit run src/unified_assessment_app.py --server.port 8501
```

### Step 6: Open in Browser
Navigate to: **http://localhost:8501**

## 🎯 What You'll See

### Main Interface
- **Mode Selector**: Choose between Chat or Analytics
- **Sidebar**: System status, controls, and tips
- **Main Area**: Chat interface or analytics dashboard

### Chat Mode Features
- Text input for questions
- Image upload for student work analysis
- Real-time AI responses
- Export chat history

### Analytics Mode Features
- Run assessment pipeline
- Student performance analysis
- Concept difficulty visualization
- Q-matrix exploration

## 🔧 Configuration Options

### For Chat Interface Only
If you only want the chat interface:
1. Add your OpenRouter API key to `src/unified_assessment_app.py`
2. The system will work without Ollama

### For Full Analytics
If you want comprehensive analytics:
1. Install Ollama and pull `llama3.2:3b`
2. Ensure Ollama is running (`ollama serve`)
3. The system will show "Full System Ready" status

## 🎮 How to Use

### Chat Mode Usage
1. **Select "Interactive Chat" mode**
2. **Type questions** like:
   - "Analyze this student's math work"
   - "What concepts need improvement?"
   - "Evaluate this problem-solving approach"
3. **Upload images** of student work for visual analysis
4. **Get instant AI feedback** and recommendations

### Analytics Mode Usage
1. **Select "Analytics Dashboard" mode**
2. **Click "Run Assessment Pipeline"** to process sample data
3. **Explore different tabs**:
   - Overview: General statistics and heatmaps
   - Students: Individual student analysis
   - Concepts: Concept difficulty and coverage
   - Q-Matrix: Question-concept relationships

## 🐛 Quick Troubleshooting

### System Won't Start
- Check Python version (need 3.9+)
- Try: `pip install --upgrade streamlit`
- Restart command prompt/terminal

### "Pipeline Not Available" Warning
- This is normal if Ollama isn't installed
- Chat mode will still work perfectly
- Install Ollama for full analytics

### Port Already in Use
- Try: `streamlit run src/unified_assessment_app.py --server.port 8502`
- Or close other applications using port 8501

### Memory Issues
- Use `llama3.2:3b` model (smaller)
- Close other applications
- Restart the system

## ✅ Success Checklist

After setup, you should have:
- [ ] System opens at http://localhost:8501
- [ ] Can switch between Chat and Analytics modes
- [ ] Chat interface responds to questions
- [ ] Can upload and analyze images
- [ ] Sidebar shows system status
- [ ] Can export chat history

## 🎯 Next Steps

### For Teachers
1. **Try the chat interface** with sample student questions
2. **Upload images** of student work for analysis
3. **Explore analytics mode** with the sample data
4. **Integrate into your workflow** for real assessments

### For Developers
1. **Explore the code** in `src/unified_assessment_app.py`
2. **Customize the interface** with your branding
3. **Add new features** or modify existing ones
4. **Integrate with your existing systems**

### For Researchers
1. **Run the full analytics pipeline** with your data
2. **Explore the visualization options** in analytics mode
3. **Export data** for further analysis
4. **Customize the assessment models**

## 📞 Need Help?

If you encounter issues:
1. **Check this guide** for common solutions
2. **Review the main README.md** for detailed information
3. **Check system requirements** and dependencies
4. **Create an issue** on GitHub if problems persist

## 🎉 You're Ready!

Once you see the unified interface with both chat and analytics modes available, you're all set to start using the system for student assessment!

**Happy assessing!** 🎓📊