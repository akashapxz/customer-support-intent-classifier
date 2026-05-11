# 💬 Customer Support Intent Classifier

A Streamlit-based machine learning application that classifies customer support messages into business intents using Hugging Face Zero-Shot Classification.

## Supported Intents
- Refund Request
- Technical Issue
- Billing Problem
- Account Access
- Complaint
- Product Inquiry
- Shipping Delay
- Cancellation Request

## Model Used
facebook/bart-large-mnli

## Tech Stack
- Streamlit
- Hugging Face Transformers
- PyTorch

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py