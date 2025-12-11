# Truth Seeker - AI Fake News Detector

A real-time fake news detection system powered by Apache Spark MLlib ensemble models. This project uses three machine learning models (Logistic Regression, Gradient Boosting, and Linear SVC) to analyze news articles and determine their authenticity.

**Authors:** Janhavi Milind Patil and Ranjeet Ganeshprasad Rajeshirke  
**Course:** EAS 587 - Data Intensive Computing  
**Institution:** University at Buffalo
**Professor:** Justin Del Vecchio

![Truth Seeker Web Interface](pictures/picture1.png)
![Truth Seeker Web Interface](pictures/picture2.png)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Troubleshooting](#troubleshooting)
- [Future Enhancements](#future-enhancements)
- [Acknowledgments](#acknowledgments)

## 🎯 Overview

Truth Seeker is an advanced fake news detection system that combines the power of Apache Spark's distributed computing with sophisticated machine learning algorithms. The system analyzes news articles in real-time and provides a verdict on their authenticity with confidence scores from multiple models.

### Key Highlights

- **Ensemble Approach**: Combines three different ML models for robust predictions
- **Real-time Analysis**: Instant article verification through web interface or API
- **High Accuracy**: 89.02% AUC on test data with Gradient Boosting model
- **Category-Aware**: Automatically detects and considers news categories in predictions
- **Production-Ready**: Deployed using FastAPI with MCP (Model Context Protocol) support

## ✨ Features

### Core Functionality

- **Multi-Model Ensemble**: 
  - Logistic Regression (AUC: 0.8659)
  - Gradient Boosting Classifier (AUC: 0.8902)
  - Calibrated Linear SVC (AUC: 0.8567)

- **Automatic Category Detection**: 
  - Trained on 8 news categories
  - 98.49% category prediction accuracy

- **Risk Assessment**:
  - Identifies high-risk categories (News: 89.49% fake rate, Government: 86.78%)
  - Provides category-specific verification recommendations

- **Interactive Web Interface**:
  - Modern, responsive design
  - Real-time predictions with visual feedback
  - Model probability breakdowns
  - Verification recommendations

### Additional Features

- **RESTful API**: Complete API for programmatic access
- **MCP Integration**: Claude Desktop integration for conversational analysis
- **Statistical Insights**: Project summary and model performance metrics
- **Verification Guidance**: Context-specific fact-checking recommendations

## 🏗️ Architecture

```
┌─────────────────┐
│   Web Browser   │
│ (localhost:8000)│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   FastAPI       │
│   Web Server    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Spark MLlib    │
│  Pipeline Models│
├─────────────────┤
│ • Category      │
│ • LR Model      │
│ • GBT Model     │
│ • SVC Model     │
└─────────────────┘
```

### Data Flow

1. **Input**: User submits article (title + text + optional category)
2. **Category Detection**: If category unknown, predict using Category Classifier
3. **Feature Engineering**: 
   - Tokenization
   - Stop word removal
   - TF-IDF vectorization
   - Category one-hot encoding
4. **Ensemble Prediction**: All three models generate probabilities
5. **Voting**: Majority vote determines final verdict
6. **Output**: Verdict + confidence + individual model scores

## 📊 Dataset

- **Source**: Kaggle Fake News Dataset
- **Size**: 153,702 news articles
- **Split**: 80% training, 20% testing
- **Labels**: Binary (0 = Real, 1 = Fake)
- **Categories**: Politics, World News, Government, News, Other

### Data Preprocessing

- Text cleaning and normalization
- Tokenization with stop word removal
- TF-IDF feature extraction (10,000 features)
- Category encoding with StringIndexer
- Feature vector assembly

## 📈 Model Performance

| Model | AUC Score | Precision | Recall | F1-Score |
|-------|-----------|-----------|--------|----------|
| **Gradient Boosting** | **0.8902** | 0.87 | 0.88 | 0.87 |
| Logistic Regression | 0.8659 | 0.84 | 0.85 | 0.84 |
| Linear SVC (Calibrated) | 0.8567 | 0.83 | 0.84 | 0.83 |
| **Ensemble (Majority Vote)** | **0.8876** | 0.86 | 0.87 | 0.86 |

### High-Risk Categories

| Category | Fake Rate | Risk Level |
|----------|-----------|------------|
| News | 89.49% | ⚠️ Very High |
| Government | 86.78% | ⚠️ High |
| Other | 82.00% | ⚠️ High |
| Politics | 47.41% | ⚠️ Moderate-High |

## 🚀 Installation

### Prerequisites

- **Python 3.12+**
- **Java 17** (required for Spark)
- **4GB RAM minimum** (8GB recommended)
- **Operating System**: Linux, macOS, or Windows with WSL

### Option 1: Linux/macOS Installation

```bash
# 1. Clone the repository
git clone <repository-url>
cd fake-news-detector

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install pyspark fastapi uvicorn fastmcp mcp pandas numpy nltk

# 4. Verify Spark models are present
ls models_spark/
# Should show: category_classifier, final_lr_category_tfidf, final_gbt_category, final_linearsvc_category

# 5. Run the server
python mcp_server.py --http
```

### Option 2: Windows with WSL (Recommended)

```bash
# 1. Install WSL (PowerShell as Administrator)
wsl --install

# 2. Restart computer, then open Ubuntu

# 3. Install Java and Python
sudo apt update
sudo apt install openjdk-17-jdk python3.12 python3.12-venv python3-pip -y

# 4. Set up project
cd ~
mkdir fake-news-detector
cd fake-news-detector

# 5. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 6. Install dependencies
pip install pyspark fastapi uvicorn fastmcp mcp pandas numpy nltk

# 7. Copy models from Windows
cp -r /mnt/c/Users/YOUR_USERNAME/Downloads/models_spark .
cp /mnt/c/Users/YOUR_USERNAME/Downloads/mcp_server.py .
cp /mnt/c/Users/YOUR_USERNAME/Downloads/index.html .

# 8. Run server
python mcp_server.py --http
```

## 💻 Usage

### Web Interface

1. **Start the server:**
   ```bash
   python mcp_server.py --http
   ```

2. **Open browser:**
   Navigate to `http://localhost:8000`

3. **Analyze an article:**
   - Enter article title
   - Paste article text
   - Select category (optional - auto-detects if left as "Unknown")
   - Click "Analyze Article"

4. **View results:**
   - Verdict (FAKE or REAL)
   - Confidence score
   - Individual model probabilities
   - Click "Get Recommendation" for verification steps

### API Usage

#### Predict Fake News

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Breaking News: Major Discovery",
    "text": "Scientists have made a groundbreaking discovery...",
    "news_category": "Unknown"
  }'
```

**Response:**
```json
{
  "success": true,
  "result": "\nDETECTION RESULT\n---------------------------\nCategory: Technology\nVerdict: **REAL**\nConfidence: 78.23% \n\nModel Probabilities:\n- Logistic Regression: 25.3% fake\n- Gradient Boosting: 18.7% fake\n- Calibrated Linear SVC: 22.1% fake\n"
}
```

#### Get Category Only

```bash
curl -X POST http://localhost:8000/category \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Election Results Announced",
    "text": "The election concluded with surprising results..."
  }'
```

#### Get Verification Recommendation

```bash
curl -X POST http://localhost:8000/verification \
  -H "Content-Type: application/json" \
  -d '{
    "verdict": "FAKE",
    "category": "Politics"
  }'
```

### Claude Desktop Integration

1. **Edit config file:**
   ```
   C:\Users\YOUR_USERNAME\AppData\Roaming\Claude\claude_desktop_config.json
   ```

2. **Add configuration:**
   ```json
   {
     "mcpServers": {
       "fake-news-detector": {
         "command": "wsl",
         "args": [
           "-e", "bash", "-c",
           "cd /home/YOUR_WSL_USERNAME/fake-news-detector && source venv/bin/activate && python mcp_server.py"
         ]
       }
     }
   }
   ```

3. **Restart Claude Desktop**

4. **Use conversationally:**
   > "Analyze this article for fake news: [paste article]"

## 📚 API Documentation

Once the server is running, visit:
- **Interactive API Docs**: http://localhost:8000/docs

### Available Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/health` | GET | Health check |
| `/predict` | POST | Analyze article for fake news |
| `/category` | POST | Predict article category |
| `/verification` | POST | Get verification recommendations |
| `/stats` | GET | High-risk category statistics |
| `/summary` | GET | Project summary |
| `/performance/{model}` | GET | Model performance metrics |

## 📁 Project Structure

```
fake-news-detector/
├── mcp_server.py           # Main FastAPI server
├── index.html                # Web interface
├── src/                      # Training notebooks
│   ├── phase3_partA.ipynb
│   ├── phase3_partB.ipynb
│   └── phase3_partC.ipynb
├── data/                      # Data
│   ├── cleaned_dataset.csv
│   ├── fake_news.csv
│   ├── fake_news_dataset.csv
│   └── integrated_category_final.csv
├── models_spark/             # Trained Spark models
│   ├── category_classifier/
│   ├── final_lr_category_tfidf/
│   ├── final_gbt_category/
│   └── final_linearsvc_category/
├── README.md                 # This file
└── requirements.txt          # Python dependencies
```

## 🛠️ Technologies Used

### Core Technologies

- **Apache Spark 3.5+**: Distributed computing and MLlib
- **FastAPI**: Modern Python web framework
- **Uvicorn**: ASGI server
- **FastMCP**: Model Context Protocol integration
- **PySpark**: Python API for Spark

### Machine Learning

- **Spark MLlib**: Pipeline, feature transformers, classifiers
- **TF-IDF**: Text feature extraction
- **Ensemble Methods**: Majority voting

### Frontend

- **HTML5/CSS3**: Modern web interface
- **JavaScript (ES6+)**: Interactive functionality
- **Custom CSS**: University blue theme

### Development Tools

- **Python 3.12**: Programming language
- **Java 17**: Spark runtime
- **WSL**: Windows Subsystem for Linux
- **Git**: Version control

## 🐛 Troubleshooting

### Common Issues

#### 1. "winutils.exe not found" (Windows)

**Solution:** Use WSL instead of native Windows
```bash
wsl --install
```

#### 2. "Java gateway process exited"

**Solution:** Check Java version
```bash
java -version  # Should be 17
```

If wrong version:
```bash
sudo apt install openjdk-17-jdk
```

#### 3. Models not loading

**Solution:** Verify model paths
```bash
ls -la models_spark/
# Each subdirectory should have metadata/ and data/ folders
```

#### 4. Memory errors

**Solution:** Increase Spark memory
Edit `mcp_server.py`:
```python
.config("spark.driver.memory", "8g")  # Increase from 4g
```

### Getting Help

1. Check logs in the terminal where server is running
2. Visit `/health` endpoint to verify server status
3. Check Spark logs in `/tmp/spark-*`
4. Review API documentation at `/docs`

## 🔮 Future Enhancements

### Planned Features

- [ ] **Multi-language support**: Detect fake news in Spanish, French, German
- [ ] **Source credibility scoring**: Analyze article source reputation
- [ ] **Social media integration**: Analyze tweets and Facebook posts
- [ ] **Browser extension**: Real-time fact-checking while browsing
- [ ] **Explainable AI**: Highlight specific text triggering fake classification
- [ ] **Continuous learning**: Retrain models with user feedback
- [ ] **Image analysis**: Detect manipulated images in articles
- [ ] **Claim extraction**: Identify and verify specific claims

## 🙏 Acknowledgments

- **Professor**: EAS 587 - Data Intensive Computing course instructor Prof. Justin Del Vecchio
- **Dataset**: Kaggle Fake News Dataset contributors
- **Apache Spark**: Open-source community
- **FastAPI**: Sebastián Ramírez and contributors

---

## 🚦 Quick Start

```bash
# Clone and navigate
git clone <repo-url> && cd fake-news-detector

# Setup (Linux/WSL)
python3 -m venv venv && source venv/bin/activate
pip install pyspark fastapi uvicorn fastmcp mcp pandas numpy nltk

# Run
python mcp_server.py --http

# Visit
# http://localhost:8000
```

## 📦 Dataset

Due to GitHub file size limits, dataset files are hosted separately.

**Download datasets from Google Drive:**
[📥 Download Truth Seeker Datasets]https://drive.google.com/drive/folders/15fYMid51hUIHGQVg3_UJ8kDzuN4zicLA?usp=sharing

**Required files** (place in `data/` folder):
- `cleaned_dataset.csv` (460MB) - Main preprocessed dataset (concatenation of 7 different Kaggle datasets)
- `fake_news.csv` (96MB) - Fake news articles with category column 
- `fake_news_dataset.csv` (33MB) - Fake news articles with category column

**Note:** `integrated_category_final.csv` is auto-generated by `src/data_integration.ipynb` but still added here for reference.

After downloading, extract to the `data/` folder.
