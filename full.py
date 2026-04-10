import streamlit as st
import ollama
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
import tempfile
import base64
import re
from PyPDF2 import PdfReader

from go import analyze_resume

#SESSION STATE INIT 

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_name" not in st.session_state:
    st.session_state.user_name = ""

# SESSION STATE INIT

if "qs" not in st.session_state:
    st.session_state.qs = []
if "ans" not in st.session_state:
    st.session_state.ans = []
if "i" not in st.session_state:
    st.session_state.i = 0
if "qa" not in st.session_state:
    st.session_state.qa = ""
if "started" not in st.session_state:
    st.session_state.started = False

# BACKGROUND

def set_bg_default():
    st.markdown("""
    <style>
    .stApp {
        background-image: url("https://images.unsplash.com/photo-1677442136019-21780ecad995");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }
    </style>
    """, unsafe_allow_html=True)

def set_bg_from_upload(uploaded_file):
    if uploaded_file is not None:
        bytes_data = uploaded_file.getvalue()
        encoded = base64.b64encode(bytes_data).decode()

        st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
        }}
        </style>
        """, unsafe_allow_html=True)

# DATASET

documents = [
    {"text": "What is machine learning?", "role": "ml engineer"},
    {"text": "Explain overfitting.", "role": "ml engineer"},
    {"text": "What is MLOps?", "role": "ml engineer"},
    {"text": "What is EDA?", "role": "data scientist"},
    {"text": "Explain p-value.", "role": "data scientist"},
    {"text": "Tell me about yourself.", "role": "hr"},
    {"text": "Why should we hire you?", "role": "hr"}
]

# EMBEDDING + RETRIEVAL

def get_embedding(text):
    return ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )["embedding"]

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(query, texts, k=5):
    query_vec = np.array(get_embedding(query))
    scores = []

    for text in texts:
        emb = np.array(get_embedding(text))
        score = cosine_similarity(query_vec, emb)
        scores.append((text, score))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    return [s[0] for s in scores[:k]]

# FILTER ROLE

def filter_by_role(role):
    role = role.lower()
    filtered = [doc["text"] for doc in documents if role in doc["role"]]

    if len(filtered) < 2:
        filtered = [doc["text"] for doc in documents]

    return filtered

#LLM FUNCTIONS

def generate_qa(role, context):
    prompt = f"""
Generate 5 interview questions and answers for role: {role}

Format STRICTLY:
Q1: question
A1: answer
Q2: question
A2: answer
"""
    return ollama.generate(model="gemma3:1b", prompt=prompt)["response"]

def evaluate_answer(question, ideal_answer, user_answer):
    prompt = f"""
Evaluate answer.

Question: {question}
Expected: {ideal_answer}
User: {user_answer}

Give score (0-10) and improvements.
"""
    return ollama.generate(model="gemma3:1b", prompt=prompt)["response"]

# AUDIO (TEMP FIX)

def record_audio(duration=5, fs=44100):
    st.info("🎤 Recording...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    write(temp_file.name, fs, audio)
    return temp_file.name

def transcribe_audio(file_path):
    return "Sample answer (voice transcription disabled)"

#LOGIN PAGE

if not st.session_state.logged_in:

    st.title("🔐 Login to AI Interview Copilot")

    name = st.text_input("👤 Enter Your Name")
    email = st.text_input("📧 Enter Your Email")

    if st.button("✅ Submit"):

        if name.strip() == "" or email.strip() == "":
            st.error("⚠️ Please enter both Name and Email")
        else:
            st.session_state.logged_in = True
            st.session_state.user_name = name
            st.success(f"Welcome {name} 👋")
            st.rerun()

    # ⛔ STOP APP HERE until login
    st.stop()

# UI

st.title(f"🤖 AI Interview Copilot")
st.caption(f"Welcome, {st.session_state.user_name} 👋")
st.caption("💡 Practice • 🎯 Improve • 🧠 Crack Interviews")


# LOGOUT BUTTON (INSIDE SIDEBAR)
st.sidebar.title("🎨 UI Customization")

if st.sidebar.button("🚪 Logout"):
    st.session_state.logged_in = False
    st.rerun()

set_bg_default()

bg_file = st.sidebar.file_uploader("Upload Background Image", type=["png", "jpg", "jpeg"])
set_bg_from_upload(bg_file)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-color: rgba(0, 0, 0, 0.6);
}
</style>
""", unsafe_allow_html=True)

role = st.text_input("💼 Enter Job Role")
mode = st.radio("🧭 Choose Mode", ["📚 Preparation", "🎤 Mock Interview", "📄 Resume Review"])

# PREPARATION

if mode == "📚 Preparation":

    if st.button("Generate Q&A"):
        texts = filter_by_role(role)
        context = "\n".join(retrieve(role, texts))
        st.session_state.qa = generate_qa(role, context)

    if st.session_state.qa:
        st.subheader("📚 Interview Preparation")
        st.write(st.session_state.qa)

    st.info("📚 Tip: Focus on understanding concepts.")

# MOCK INTERVIEW (FIXED)

elif mode == "🎤 Mock Interview":

    # INIT extra states
    if "recording" not in st.session_state:
        st.session_state.recording = False
    if "audio_path" not in st.session_state:
        st.session_state.audio_path = None
    if "answered" not in st.session_state:
        st.session_state.answered = False

    if st.button("🚀 Start Interview"):
        st.session_state.started = True
        st.session_state.qs = []
        st.session_state.ans = []
        st.session_state.i = 0
        st.session_state.answered = False

        texts = filter_by_role(role)
        context = "\n".join(retrieve(role, texts))
        qa = generate_qa(role, context)

        import re
        qs, ans = [], []

        for line in qa.split("\n"):
            line = line.strip()
            if re.match(r"^q\d*[:\.]", line.lower()):
                qs.append(line)
            elif re.match(r"^a\d*[:\.]", line.lower()):
                ans.append(line)

        if len(qs) == 0:
            qs = [
                "Tell me about yourself",
                "Explain overfitting",
                "What is machine learning?",
                "What is p-value?",
                "Describe a project you worked on"
            ]
            ans = [""] * len(qs)

        st.session_state.qs = qs
        st.session_state.ans = ans


    if st.session_state.get("started") and len(st.session_state.qs) > 0:

        i = st.session_state.i

        if i < len(st.session_state.qs):

            st.subheader(f"❓ Question {i+1}")
            st.write(st.session_state.qs[i])
            st.progress((i+1)/len(st.session_state.qs))

    
            if not st.session_state.recording and not st.session_state.answered:
                if st.button("▶️ Start Recording"):
                    st.session_state.recording = True

            #STOP RECORD

            if st.session_state.recording:
                st.info("🎤 Recording... Click stop when done")

                if st.button("⏹ Stop Recording"):
                    audio_path = record_audio()
                    st.session_state.audio_path = audio_path
                    st.session_state.recording = False

# SUBMIT ANSWER
            if st.session_state.audio_path and not st.session_state.answered:

                if st.button("📤 Submit Answer"):

                    user_text = transcribe_audio(st.session_state.audio_path)
                    st.write("🗣️ You said:", user_text)

                    feedback = evaluate_answer(
                        st.session_state.qs[i],
                        st.session_state.ans[i] if i < len(st.session_state.ans) else "",
                        user_text
                    )

                    st.write("📊 Feedback:")
                    st.write(feedback)

                    st.session_state.answered = True
#NEXT QUESTION
  
            if st.session_state.answered:
                if st.button("⏭ Next Question"):

                    st.session_state.i += 1
                    st.session_state.audio_path = None
                    st.session_state.answered = False
                    st.rerun()

        else:
            st.success("🎉 Interview Completed!")

    st.info("🎤 Tip: Use STAR method.")

# RESUME REVIEW

elif mode == "📄 Resume Review":

    file = st.file_uploader("Upload Resume", type=["txt", "pdf"])

    if file:

        text = ""

        if file.type == "text/plain":
            text = file.read().decode("utf-8", errors="ignore")

        elif file.type == "application/pdf":
            reader = PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() or ""

        if st.button("Analyze Resume"):

            if text.strip() == "":
                st.error("⚠️ Could not extract text")
            else:
                result = analyze_resume(role, text)
                st.subheader("📄 Resume Feedback")
                st.write(result)

    st.info("📄 Tip: Add measurable impact.")