import streamlit as st
import torch
import torch.nn as nn
import joblib
import spacy
import emoji


TF_IDF = joblib.load("tfidf_vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")
nlp = spacy.load("en_core_web_lg")


device = "cuda" if torch.cuda.is_available() else "cpu"


class SimpleNetwork(nn.Module):
    def __init__(self, Number_of_features):
        super(SimpleNetwork, self).__init__()
        self.layer1 = nn.Linear(Number_of_features, 1024)
        self.batch_norm1 = nn.BatchNorm1d(1024)
        self.layer2 = nn.Linear(1024, 256)
        self.batch_norm2 = nn.BatchNorm1d(256)
        self.layer3 = nn.Linear(256, 128)
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.layer4 = nn.Linear(128, 64)
        self.batch_norm4 = nn.BatchNorm1d(64)
        self.layer5 = nn.Linear(64, 2)
        self.activation = nn.LeakyReLU(0.01)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.activation(self.batch_norm1(self.layer1(x)))
        x = self.dropout(x)
        x = self.activation(self.batch_norm2(self.layer2(x)))
        x = self.dropout(x)
        x = self.activation(self.batch_norm3(self.layer3(x)))
        x = self.dropout(x)
        x = self.activation(self.batch_norm4(self.layer4(x)))
        x = self.dropout(x)
        x = self.layer5(x)
        return x


Number_of_features = len(TF_IDF.get_feature_names_out())
model = SimpleNetwork(Number_of_features).to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()


def preprocessing(text):
    doc = nlp(text)
    generated_text = []
    for token in doc:
        if token.is_stop or token.is_punct or emoji.is_emoji(token.text):
            continue
        else:
            generated_text.append(token.lemma_)
    return " ".join(generated_text)


def predict_email(email_content):
    email_processed = preprocessing(email_content)
    email_vector = TF_IDF.transform([email_processed])
    email_tensor = torch.tensor(email_vector.toarray(), dtype=torch.float).to(device)

    with torch.no_grad():
        value = model(email_tensor)
        pred = torch.argmax(value).item()

    if pred == 0 :
        return "ham"
    else : 
        return "spam"
    



st.set_page_config(page_title="Email Spam Classifier", page_icon="📧", layout="wide")

st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #e0f7fa, #fce4ec);
        padding: 30px;
        border-radius: 15px;
    }
    .title {
        text-align: center;
        font-size: 50px;
        color: #1A5276;
        font-weight: 900;
        margin-bottom: 10px;
    }
    .subtext {
        text-align: center;
        font-size: 22px;
        color: #424949;
        margin-bottom: 40px;
    }
    .stTextArea textarea {
        font-size: 20px !important;
        height: 300px !important;
        line-height: 1.6;
    }
    .result-ham {
        font-size: 40px;
        color: #145A32;
        text-align: center;
        font-weight: 900;
        background-color: #D5F5E3;
        border-radius: 10px;
        padding: 25px;
        margin-top: 25px;
    }
    .result-spam {
        font-size: 40px;
        color: #922B21;
        text-align: center;
        font-weight: 900;
        background-color: #F5B7B1;
        border-radius: 10px;
        padding: 25px;
        margin-top: 25px;
    }
    /* ✅ Make buttons medium size and centered */
    div.stButton > button {
        display: block;
        margin: 0 auto;
        font-size: 18px !important;
        padding: 10px 25px !important;
        border-radius: 8px !important;
        background-color: #2E86C1 !important;
        color: white !important;
        font-weight: 600 !important;
        transition: 0.3s;
    }
    div.stButton > button:hover {
        background-color: #1B4F72 !important;
        transform: scale(1.05);
    }
    </style>
""", unsafe_allow_html=True)


st.markdown("<div class='main'>", unsafe_allow_html=True)
st.markdown("<div class='title'>📧 Email Spam Classifier</div>", unsafe_allow_html=True)
st.markdown("<div class='subtext'>This app uses a deep learning model to predict whether an email is <b>Ham</b> or <b>Spam</b>.</div>", unsafe_allow_html=True)

email_input = st.text_area("✉️ Enter your email text here:", height=250, placeholder="Type or paste your email content here...")

if st.button("🔍 Analyze Email"):
    if email_input.strip() == "":
        st.warning("⚠️ Please enter an email first.")
    else:
        with st.spinner("⏳ Analyzing..."):
            result = predict_email(email_input)

        if result.lower() == "ham":
            st.markdown("<div class='result-ham'>✅ This email is <b>HAM</b> (not spam)</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='result-spam'>🚨 This email is <b>SPAM</b>!</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
