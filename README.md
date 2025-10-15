🏥 Medical AI Classifier (Responsible AI)

HIPAA-compliant medical text classification system built with AWS Comprehend, featuring PII redaction, fairness metrics, and ethical AI safeguards.

🚀 Overview
Medical Text → PII Redaction → Comprehend Moderation → Custom Classifier → Fairness Analysis → Lambda Processing

Key Features

🔒 HIPAA Compliance – Automatic PII detection & redaction (SSN, email, phone, credit card)

🩺 Medical Classification – AWS Comprehend custom classifier trained on clinical text

⚖️ Fairness Metrics – Bias detection via Equal Opportunity Difference

🧠 Explainable Results – Confidence scores & fairness visualization

🛡️ Secure Frontend – Streamlit with HIPAA-aware sessions

⚙️ Setup
git clone https://github.com/nikhilsana1004/medical-ai-classifier.git
cd medical-ai-classifier
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env


Edit .env:

AWS_REGION=us-west-2
COMPREHEND_ENDPOINT_ARN=arn:aws:comprehend:region:account:document-classifier-endpoint/name
LAMBDA_FUNCTION_NAME=your-lambda-function
PII_REDACTION_ENABLED=true
PROMPT_SAFETY_THRESHOLD=0.8


Run the app:

streamlit run app.py

🧰 Tech Stack

Python 3.8+

AWS Comprehend & Lambda

Streamlit (UI)

LangChain (Moderation)

NumPy (Fairness metrics)

🔐 Security

Do not commit .env

Use IAM roles & CloudTrail logging

Follow HIPAA data retention rules

📄 License

MIT License © Nikhil Sana

⭐ Ethical AI for Healthcare | Built on AWS Comprehend