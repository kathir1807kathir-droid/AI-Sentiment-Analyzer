# AI-Based Sentiment Analyzer

A Streamlit web application that uses a pretrained Hugging Face DistilBERT sentiment model to classify text as positive or negative, with a simple low-confidence neutral category.

## Features
- Text input and transformer-based sentiment prediction
- Confidence display
- SQLite analysis history
- Sentiment distribution chart
- CSV export

## Setup
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the pretrained model and requires internet access. PyTorch installation can be large; use the official PyTorch installation selector if the default `pip install` fails.

## Model limitation
The selected model is trained for binary positive/negative sentiment, not true three-class sentiment. The app labels predictions below 60% confidence as neutral as a simple heuristic. For a proper three-class project, replace it with a model trained for positive/negative/neutral classification and document its model card and evaluation results.
