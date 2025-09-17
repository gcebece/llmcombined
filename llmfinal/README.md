# Question Analyzer - AI Chat Assistant

A modern, ChatGPT-like interface for student assessment analysis with image and text support. This application helps teachers and educators analyze student work, identify learning concepts, and provide insights about student performance.

## ✨ Features

- 🤖 **AI-Powered Analysis**: Uses OpenRouter API to access various LLM models (GPT-4o, Claude, Gemini, Llama)
- 🖼️ **Image Support**: Upload images of student work for visual analysis
- 💬 **Chat Interface**: Modern, responsive chat UI similar to ChatGPT
- 📱 **Responsive Design**: Works on desktop, tablet, and mobile devices
- 💾 **Export Chat**: Download chat history as JSON
- 🔒 **Privacy Options**: Support for both cloud and local LLM (Ollama)
- 🎨 **Modern UI**: Beautiful gradient design with smooth animations

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Installation

1. **Clone or download this repository**
   ```bash
   git clone <your-repository-url>
   cd question-analyzer
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run src/question_analyzer.py --server.port 8502
   ```

4. **Open your browser**
   - Navigate to: `http://localhost:8502`
   - Start chatting with the AI!

## 🔧 Configuration

### API Configuration

The application comes pre-configured with an OpenRouter API key. If you want to use your own:

1. Get an API key from [OpenRouter](https://openrouter.ai/)
2. Edit `src/question_analyzer.py`
3. Replace the `API_KEY` variable with your key

### Model Selection

The app is configured to use `openai/gpt-4o-mini` by default. You can change this in the code:

```python
MODEL = "openai/gpt-4o-mini"  # Change to your preferred model
```

Available models include:
- `openai/gpt-4o-mini`
- `openai/gpt-4o`
- `anthropic/claude-3.5-sonnet`
- `google/gemini-pro-1.5`
- `meta-llama/llama-3.1-8b-instruct`

## 🖼️ Usage

### Basic Chat
1. Type your question in the text input
2. Press Enter or click "Send"
3. Get AI-powered responses about student assessment

### Image Analysis
1. Click "Upload Image" button
2. Select an image of student work
3. Type your question about the image
4. Get detailed analysis of the student's work

### Export Chat
1. Click "Export" button in the sidebar
2. Download your chat history as JSON
3. Share or analyze the conversation later

## 🏗️ Project Structure

```
question-analyzer/
├── src/
│   └── question_analyzer.py    # Main application
├── requirements.txt            # Python dependencies
├── setup.py                   # Package setup
├── README.md                  # This file
├── run.bat                    # Windows launcher
├── run.sh                     # Linux/Mac launcher
└── install.bat               # Windows installer
```

## 🔧 Advanced Setup

### Local LLM (Ollama)

For privacy and offline use, you can run a local LLM:

1. **Install Ollama**
   - Download from [ollama.ai](https://ollama.ai/download)
   - Install and start the Ollama service

2. **Pull a model**
   ```bash
   ollama pull llama3.2:3b
   ```

3. **Configure the app**
   - Edit `src/question_analyzer.py`
   - Set `USE_LOCAL_LLM = True`
   - Restart the application

### Custom Styling

The app uses custom CSS for styling. You can modify the appearance by editing the CSS in `src/question_analyzer.py`.

## 📱 Screenshots

The application features:
- Modern gradient design
- Responsive chat bubbles
- Image upload functionality
- Export capabilities
- Mobile-friendly interface

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

If you encounter any issues:

1. Check the console for error messages
2. Ensure all dependencies are installed
3. Verify your API key is correct
4. Check your internet connection

## 🔄 Updates

To update the application:

1. Pull the latest changes
2. Reinstall dependencies: `pip install -r requirements.txt`
3. Restart the application

## 📞 Contact

For questions or support, please open an issue on GitHub or contact the maintainer.

---

**Made with ❤️ for educators and students**