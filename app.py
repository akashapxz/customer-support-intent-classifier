import streamlit as st
from transformers import pipeline

# PAGE CONFIG
st.set_page_config(
    page_title="Customer Support Intent Classifier",
    page_icon="💬",
    layout="wide"
)

# LOAD MODEL
@st.cache_resource
def load_model():
    classifier = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli"
    )
    return classifier

with st.spinner("Loading Hugging Face model... Please wait."):
    classifier = load_model()

# PREDEFINED INTENT LABELS
INTENT_LABELS = [
    "Refund Request",
    "Technical Issue",
    "Billing Problem",
    "Account Access",
    "Complaint",
    "Product Inquiry",
    "Shipping Delay",
    "Cancellation Request"
]

# SIDEBAR
st.sidebar.title("💬 Intent Categories")
st.sidebar.markdown(
    "\n".join([f"- {label}" for label in INTENT_LABELS])
)

# HEADER
st.title("💬 Customer Support Intent Classifier")
st.markdown(
    """
Classify customer support messages into business intents using
Hugging Face Zero-Shot Classification (`facebook/bart-large-mnli`).
"""
)

st.divider()

# INPUT
text = st.text_area(
    "Enter Customer Support Message",
    height=200,
    placeholder="Example: I was charged twice for my subscription this month."
)

# BUTTON
if st.button("Classify Intent"):

    if not text.strip():
        st.warning("Please enter a customer support message.")
    else:
        with st.spinner("Analyzing intent..."):
            result = classifier(
                text,
                INTENT_LABELS,
                multi_label=False
            )

        st.divider()

        # TOP PREDICTION
        top_label = result["labels"][0]
        top_score = result["scores"][0]

        st.subheader("🎯 Predicted Intent")
        st.success(
            f"{top_label} ({top_score * 100:.2f}% confidence)"
        )

        # ALL SCORES
        st.subheader("📊 Top Intent Scores")

        for label, score in zip(result["labels"][:5], result["scores"][:5]):
            st.write(f"**{label}**")
            st.progress(float(score))
            st.caption(f"{score * 100:.2f}%")

# FOOTER
st.divider()
st.caption("Built with Streamlit + Hugging Face Transformers")