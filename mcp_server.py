#!/usr/bin/env python3
"""
Fake News Detector MCP Server (Spark Version)
EAS 587 Phase 3 Project
"""
from fastapi import FastAPI
from fastapi.responses import FileResponse
from mcp.server.fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pathlib import Path
import sys
import os
import pandas as pd
import numpy as np
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

# Force unbuffered output
sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', buffering=1)
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

def log(msg):
    print(msg, file=sys.stderr, flush=True)

script_dir = Path(__file__).parent.absolute()
os.chdir(script_dir)
log(f"Working directory: {os.getcwd()}")

app = FastAPI(title="Fake News Detector MCP Server (Spark)")
mcp = FastMCP("Fake News Detector Spark")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    title: str
    text: str
    news_category: str = "Unknown"

class CategoryRequest(BaseModel):
    title: str
    text: str

# Initialize Spark Session
log("Initializing Spark Session...")

spark = SparkSession.builder \
    .appName("FakeNewsDetectorMCP") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.shuffle.partitions", "10") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
log("Spark Session initialized")

# Load Spark models
MODEL_DIR = Path("models_spark")

log("Loading Spark models...")
log(f"Model directory: {MODEL_DIR.absolute()}")

# Verify model directories exist
model_paths = {
    "category": MODEL_DIR / "category_classifier",
    "lr": MODEL_DIR / "final_lr_category_tfidf",
    "gbt": MODEL_DIR / "final_gbt_category",
    "svc": MODEL_DIR / "final_linearsvc_category"
}

for name, path in model_paths.items():
    if not path.exists():
        log(f"ERROR: Model path does not exist: {path}")
        sys.exit(1)
    log(f"Found {name} model at: {path}")

try:
    category_model = PipelineModel.load(str(model_paths["category"].absolute()))
    log("✓ Category model loaded")
    
    lr_model = PipelineModel.load(str(model_paths["lr"].absolute()))
    log("✓ Logistic Regression model loaded")
    
    gbt_model = PipelineModel.load(str(model_paths["gbt"].absolute()))
    log("✓ Gradient Boosting model loaded")
    
    svc_model = PipelineModel.load(str(model_paths["svc"].absolute()))
    log("✓ Linear SVC model loaded")
    
except Exception as e:
    log(f"ERROR loading models: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

log("ALL SPARK MODELS LOADED SUCCESSFULLY")


def _prepare_category_input(title: str, text: str):
    """Prepare Spark DataFrame for category prediction."""
    text_all = title + " . " + text
    return spark.createDataFrame([(text_all,)], ["text_all"])


def _prepare_prediction_input(title: str, text: str, category: str):
    """Prepare Spark DataFrame for fake news prediction."""
    text_all = title + " . " + text
    category = category.strip() if category else "Unknown"
    return spark.createDataFrame(
        [(text_all, category)], 
        ["text_all", "news_category_clean"]
    )


@mcp.tool()
def impute_news_category(title: str, text: str) -> str:
    if not title or not text:
        return "Unknown"
    
    df = _prepare_category_input(title, text)
    predictions = category_model.transform(df)
    
    result = predictions.select("prediction").first()
    predicted_idx = int(result["prediction"])
    
    label_col = predictions.select("predictedLabel").first() if "predictedLabel" in predictions.columns else None
    
    if label_col:
        return str(label_col["predictedLabel"])
    else:
        category_map = {
            0: "Politics",
            1: "World News",
            2: "Government",
            3: "News",
            4: "Entertainment",
            5: "Sports",
            6: "Technology",
            7: "Other"
        }
        return category_map.get(predicted_idx, "Unknown")


@mcp.tool()
def predict_fake_news_ensemble(title: str, text: str, news_category: str) -> str:
    if not title or not text:
        raise ToolError("Title and text are required.")

    if len(title + text) < 30:
        raise ToolError("Text too short (<30 chars).")

    # Get category if unknown
    final_category = (
        impute_news_category(title, text)
        if news_category.lower().strip() == "unknown"
        else news_category
    )

    df = _prepare_prediction_input(title, text, final_category)

    # Get predictions from all models
    lr_pred = lr_model.transform(df)
    gbt_pred = gbt_model.transform(df)
    svc_pred = svc_model.transform(df)

    # Extract probabilities
    import math
    
    # LR model
    lr_raw_row = lr_pred.select("rawPrediction").first()
    lr_raw = lr_raw_row["rawPrediction"]
    exp0_lr = math.exp(lr_raw[0])
    exp1_lr = math.exp(lr_raw[1])
    prob_lr = exp1_lr / (exp0_lr + exp1_lr)
    
    # GBT model
    try:
        gbt_raw_row = gbt_pred.select("rawPrediction").first()
        gbt_raw = gbt_raw_row["rawPrediction"]
        log(f"GBT raw values: {gbt_raw[0]}, {gbt_raw[1]}")
        exp0_gbt = math.exp(gbt_raw[0])
        exp1_gbt = math.exp(gbt_raw[1])
        prob_gbt = exp1_gbt / (exp0_gbt + exp1_gbt)
        log(f"GBT probability: {prob_gbt}")
    except Exception as e:
        log(f"ERROR calculating GBT probability: {e}")
        prob_gbt = 0.5
    
    # SVC model
    svc_raw_row = svc_pred.select("rawPrediction").first()
    svc_raw = svc_raw_row["rawPrediction"]
    exp0_svc = math.exp(svc_raw[0])
    exp1_svc = math.exp(svc_raw[1])
    prob_svc = exp1_svc / (exp0_svc + exp1_svc)

    probs = [prob_lr, prob_gbt, prob_svc]
    votes_fake = sum(p > 0.5 for p in probs)
    verdict = "FAKE" if votes_fake >= 2 else "REAL"

    avg_prob = np.mean(probs)
    confidence = max(avg_prob, 1 - avg_prob)

    return f"""
DETECTION RESULT
---------------------------
Category: {final_category}
Verdict: **{verdict}**
Confidence: {confidence*100:.2f}% 

Model Probabilities:
- Logistic Regression (LR AUC: 0.8659): {prob_lr*100:.1f}% fake
- Gradient Boosting (GBT AUC: 0.8902): {prob_gbt*100:.1f}% fake
- Calibrated Linear SVC (SVC AUC: 0.8567): {prob_svc*100:.1f}% fake
"""


@mcp.tool()
def get_phase3_summary() -> str:
    return """
EAS 587 Data Intensive Computing PROJECT SUMMARY
------------------------------------------------
Objective: Real-time fake news detection pipeline using PySpark
Models: Ensemble of Logistic Regression, Gradient Boosting, and Linear SVC
Category Imputation: Logistic Regression Pipeline (Accuracy: 0.9849)
Dataset: 153,702 news articles
Best Model AUC: 0.8902 (Gradient Boosting)
Ensemble Strategy: Majority voting with probability averaging
Framework: Apache Spark MLlib
"""


@mcp.tool()
def get_high_risk_category_stats() -> str:
    return """
HIGH-RISK FAKE NEWS CATEGORIES
--------------------------------------------
Based on training data analysis:

1. News: 89.49% Fake
   - Extremely high risk category
   - Often contains sensationalized content

2. Government: 86.78% Fake
   - High rate of misinformation
   - Verify against official sources

3. Other: 82.00% Fake
   - Miscellaneous uncategorized content
   - Requires extra scrutiny

4. Politics: 47.41% Fake
   - Moderate-high risk
   - Common target for disinformation

Lower-risk categories include Entertainment, Sports, and Technology.
"""


@mcp.tool()
def recommend_verification_step(verdict: str, category: str) -> str:
    recommendations = {
        "Politics": "Verify all direct quotes and claims via PolitiFact, Snopes, or FactCheck.org.",
        "Government": "Check official government press releases and websites.",
        "World News": "Cross-check with international sources (AP, Reuters, BBC).",
        "News": "VERY HIGH-RISK category. Verify both source credibility and all factual claims.",
        "Other": "Check publisher credibility and look for corroborating sources.",
        "Default": "Cross-reference with at least 3 reputable news outlets."
    }

    recommendation = recommendations.get(category, recommendations["Default"])
    urgency = "HIGH URGENCY" if verdict.upper() == "FAKE" else "LOW URGENCY"

    return f"""
VERIFICATION RECOMMENDATION
----------------------------
AI Detection: {urgency}
Category: {category}
Recommended Action: {recommendation}

Additional Steps:
- Check the article date and context
- Verify author credentials
- Look for original sources
- Check if other outlets report the same story
"""


@mcp.tool()
def get_model_performance(model_name: str) -> str:
    metrics = {
        "LR": ("Logistic Regression", "0.8659"),
        "GBT": ("Gradient Boosting", "0.8902"),
        "SVC": ("Linear SVC", "0.8567")
    }
    
    model_upper = model_name.upper()
    if model_upper not in metrics:
        raise ToolError(f"Unknown model '{model_name}'. Available models: LR, GBT, SVC")
    
    full_name, auc = metrics[model_upper]
    return f"""
MODEL PERFORMANCE
-----------------------------------
Model: {full_name} ({model_upper})
AUC Score: {auc}

{"BEST PERFORMER" if model_upper == "GBT" else ""}
"""


# FastAPI HTTP endpoints
@app.get("/")
def serve_ui():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "Fake News Detector Server (Spark) is running",
        "framework": "Apache Spark MLlib",
        "endpoints": {
            "ui": "/",
            "docs": "/docs",
            "predict": "/predict (POST)",
            "category": "/category (POST)",
            "stats": "/stats (GET)"
        }
    }


@app.post("/predict")
async def predict_api(request: PredictRequest):
    try:
        result = predict_fake_news_ensemble(request.title, request.text, request.news_category)
        return {"success": True, "result": result}
    except ToolError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/category")
async def category_api(request: CategoryRequest):
    try:
        category = impute_news_category(request.title, request.text)
        return {"success": True, "category": category}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/stats")
def stats_api():
    return {
        "success": True,
        "stats": get_high_risk_category_stats()
    }


@app.get("/summary")
def summary_api():
    return {
        "success": True,
        "summary": get_phase3_summary()
    }


@app.get("/performance/{model_name}")
def performance_api(model_name: str):
    try:
        perf = get_model_performance(model_name)
        return {"success": True, "performance": perf}
    except ToolError as e:
        return {"success": False, "error": str(e)}

@app.post("/verification")
async def verification_api(request: dict):
    try:
        verdict = request.get("verdict", "FAKE")
        category = request.get("category", "Unknown")
        result = recommend_verification_step(verdict, category)
        return {"success": True, "result": result}
    except ToolError as e:
        return {"success": False, "error": str(e)}
    except Exception as e:
        return {"success": False, "error": str(e)}

# Cleanup function
def cleanup():
    log("Stopping Spark Session...")
    spark.stop()
    log("Spark Session stopped")

if __name__ == "__main__":
    import atexit
    atexit.register(cleanup)
    
    if "--http" in sys.argv:
        print("🌐 Running as HTTP server on http://127.0.0.1:8000", flush=True)
        print("📚 API Docs available at http://127.0.0.1:8000/docs", flush=True)
        print("⚡ Using Apache Spark MLlib models", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        log("TOOLS REGISTERED")
        log("STARTING MCP SERVER (SPARK)...")
        mcp.run()