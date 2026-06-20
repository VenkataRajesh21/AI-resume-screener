import streamlit as st
import PyPDF2
import re
import io
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Page Configuration ---
st.set_page_config(
    page_title="SmartCV - AI Resume Screener",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Global Skills Dictionary for Extraction ---
# This dict defines keywords and their regular expression equivalents to match skills in text.
SKILLS_DICTIONARY = {
    # Languages
    "Python": [r"\bpython\b"],
    "SQL": [r"\bsql\b", r"\bmysql\b", r"\bpostgresql\b", r"\bsqlite\b"],
    "R Language": [r"\br\b"],
    "C++": [r"\bc\+\+(?![a-zA-Z0-9])"],
    "Java": [r"\bjava\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "HTML/CSS": [r"\bhtml\b", r"\bcss\b"],
    
    # Libraries & Frameworks
    "Scikit-learn": [r"\bscikit-learn\b", r"\bsklearn\b", r"\bscikit learn\b"],
    "TensorFlow": [r"\btensorflow\b", r"\btf\b"],
    "PyTorch": [r"\bpytorch\b"],
    "Keras": [r"\bkeras\b"],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],
    "SciPy": [r"\bscipy\b"],
    "NLTK": [r"\bnltk\b"],
    "SpaCy": [r"\bspacy\b"],
    "Hugging Face": [r"\bhuggingface\b", r"\bhugging face\b", r"\btransformers\b"],
    "OpenCV": [r"\bopencv\b", r"\bopen cv\b"],
    "FastAPI": [r"\bfastapi\b"],
    "Flask": [r"\bflask\b"],
    "Django": [r"\bdjango\b"],
    "Matplotlib": [r"\bmatplotlib\b"],
    "Seaborn": [r"\bseaborn\b"],
    
    # Concepts & Methodologies
    "Machine Learning": [r"\bmachine learning\b", r"\bml\b"],
    "Deep Learning": [r"\bdeep learning\b", r"\bdl\b"],
    "Natural Language Processing": [r"\bnatural language processing\b", r"\bnlp\b"],
    "Computer Vision": [r"\bcomputer vision\b", r"\bcv\b"],
    "Feature Engineering": [r"\bfeature engineering\b"],
    "Hyperparameter Tuning": [r"\bhyperparameter\b", r"\btuning\b"],
    "Regression": [r"\bregression\b", r"\bregressor\b"],
    "Classification": [r"\bclassification\b", r"\bclassifier\b"],
    "Clustering": [r"\bclustering\b", r"\bcluster\b"],
    "Neural Networks": [r"\bneural network\b", r"\bneural networks\b", r"\bann\b", r"\bcnn\b", r"\brnn\b", r"\blstm\b"],
    "Dimensionality Reduction": [r"\bdimensionality reduction\b", r"\bpca\b", r"\btsne\b"],
    "Cosine Similarity": [r"\bcosine similarity\b"],
    "TF-IDF": [r"\btf-idf\b", r"\btfidf\b"],
    "Large Language Models": [r"\bllm\b", r"\bllms\b", r"\blarge language model\b", r"\blarge language models\b"],
    
    # Tools & Platforms
    "Git": [r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"],
    "Docker": [r"\bdocker\b"],
    "Kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "AWS": [r"\baws\b", r"\bamazon web services\b"],
    "Azure": [r"\bazure\b"],
    "GCP": [r"\bgcp\b", r"\bgoogle cloud\b"],
    "Jupyter Notebooks": [r"\bjupyter\b", r"\bjupyter notebook\b"],
    "Streamlit": [r"\bstreamlit\b"],
    "Tableau": [r"\btableau\b"],
    "Power BI": [r"\bpower bi\b", r"\bpowerbi\b"],
    "Linux": [r"\blinux\b", r"\bubuntu\b"]
}

# --- Sample Resume for Demo ---
SAMPLE_RESUME_TEXT = """
Jane Doe
AI/ML Engineer Graduate
Email: jane.doe@example.com | Phone: +1-555-0199
GitHub: github.com/janedoe | LinkedIn: linkedin.com/in/janedoe

Education:
- Bachelor of Science in Computer Science, Major in Data Science - State University (2022 - 2026)
- Relevant Coursework: Machine Learning, Neural Networks, Linear Algebra, Probability & Statistics, Data Structures and Algorithms

Skills:
- Languages: Python, SQL, C++
- Libraries: Scikit-learn, TensorFlow, Pandas, NumPy, Matplotlib, Seaborn
- Concepts: Machine Learning, Natural Language Processing (NLP), Classification, Regression, Cosine Similarity
- Tools: Git, Jupyter Notebooks, VS Code

Projects:
1. NLP Resume Screener:
   - Designed and built a Streamlit application analyzing resume alignment with job descriptions.
   - Utilized Scikit-learn for TF-IDF Vectorization and Cosine Similarity calculation.
   - Automated skill mapping and missing keyword flagging.

2. Predict Customer Churn (Machine Learning):
   - Structured ML models utilizing Scikit-learn (Random Forest, Logistic Regression) to analyze customer behavior patterns.
   - Handled data pre-processing with Pandas and NumPy, achieving 89% classification accuracy.
   - Performed hyperparameter tuning using GridSearchCV.
"""

# --- NLP & Parsing Utility Functions ---

def extract_text_from_pdf(pdf_file):
    """
    Extracts plain text from an uploaded PDF file using PyPDF2.
    Supports older and newer versions of the library gracefully.
    """
    text = ""
    try:
        # Try modern PyPDF2 Reader (PyPDF2 v3.0.0+)
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(pdf_file)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except (ImportError, AttributeError):
            # Fallback for legacy PyPDF2 (PyPDF2 v1.x or v2.x)
            from PyPDF2 import PdfFileReader
            reader = PdfFileReader(pdf_file)
            for page_num in range(reader.numPages):
                page = reader.getPage(page_num)
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        raise ValueError(f"Failed to parse PDF file. Check if the PDF is corrupted. Error details: {str(e)}")
    
    return text.strip()


def preprocess_text(text):
    """
    Cleans raw text to lower case and removes extra whitespace.
    Keeps alphanumeric characters for TF-IDF and keyword matching.
    """
    if not text:
        return ""
    text_clean = text.lower()
    # Replace common formatting characters/multiple spaces/newlines
    text_clean = re.sub(r'\s+', ' ', text_clean)
    return text_clean.strip()


def calculate_similarity(resume_text, jd_text):
    """
    Computes standard TF-IDF Cosine Similarity between a clean resume and job description.
    Uses Scikit-learn's built-in English stop words.
    """
    clean_resume = preprocess_text(resume_text)
    clean_jd = preprocess_text(jd_text)
    
    if not clean_resume or not clean_jd:
        return 0.0
        
    vectorizer = TfidfVectorizer(stop_words='english')
    # Build vocabulary and generate vectors
    tfidf_matrix = vectorizer.fit_transform([clean_jd, clean_resume])
    # Cosine Similarity between vector 0 (JD) and vector 1 (Resume)
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    
    return round(float(similarity) * 100, 2)


def extract_skills(text):
    """
    Scans the text for technical skills defined in the global dictionary using regex.
    """
    text_lower = text.lower()
    found_skills = []
    
    for skill_name, patterns in SKILLS_DICTIONARY.items():
        for pattern in patterns:
            # Match the skill using word boundary regex to avoid substring false-positives
            if re.search(pattern, text_lower):
                found_skills.append(skill_name)
                break  # Stop checking patterns for this skill if we have a match
                
    return found_skills


def extract_contact_info(text):
    """
    Extracts contact info (Email, Phone, LinkedIn/GitHub) using regex heuristics.
    """
    info = {"Email": "Not Found", "Phone": "Not Found", "Socials": []}
    
    # Email Search
    email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    if email_match:
        info["Email"] = email_match.group(0)
        
    # Phone Search (Generic phone number patterns)
    phone_match = re.search(r'\+?\d[\d\-\(\)\s]{8,15}\d', text)
    if phone_match:
        info["Phone"] = phone_match.group(0).strip()
        
    # GitHub and LinkedIn Search
    social_patterns = [
        r'(?:https?://)?(?:www\.)?github\.com/[^\s<>"]+',
        r'(?:https?://)?(?:www\.)?linkedin\.com/[^\s<>"]+'
    ]
    for pattern in social_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            # Strip trailing punctuation like periods, commas, pipes, or brackets
            match_clean = re.sub(r'[\.\,\)\|\s]+$', '', match)
            if match_clean not in info["Socials"]:
                info["Socials"].append(match_clean)
            
    return info


def extract_education(text):
    """
    Extracts sentences or lines that look like education credentials.
    """
    edu_keywords = ["bachelor", "master", "ph.d", "b.tech", "m.tech", "b.s.", "m.s.", "b.e.", "m.e.", "university", "college", "institute", "degree", "education", "school"]
    lines = text.split('\n')
    education_lines = []
    
    for line in lines:
        line_clean = line.strip()
        if not line_clean:
            continue
        # Check if any keyword matches
        if any(keyword in line_clean.lower() for keyword in edu_keywords):
            if len(line_clean) < 150: # Ignore massive lines to keep summary clean
                education_lines.append(line_clean)
                
    return education_lines[:5]  # Limit to top 5 lines for dashboard layout


def load_default_jd():
    """
    Loads default Job Description from text file, with fallback content.
    """
    jd_path = os.path.join("data", "job_description.txt")
    if os.path.exists(jd_path):
        try:
            with open(jd_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            pass
            
    return "Job description text file could not be loaded. Please paste it in the editor."


# --- UI Custom Styling ---
st.markdown("""
<style>
    /* Card Styles */
    .metric-card {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.2);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        text-align: center;
    }
    
    /* Skill Badge Styles */
    .skill-badge-present {
        display: inline-block;
        background-color: rgba(25, 135, 84, 0.15);
        color: #198754;
        border: 1px solid rgba(25, 135, 84, 0.3);
        padding: 5px 12px;
        border-radius: 20px;
        margin: 5px 3px;
        font-weight: 500;
        font-size: 13px;
    }
    .skill-badge-missing {
        display: inline-block;
        background-color: rgba(220, 53, 69, 0.1);
        color: #dc3545;
        border: 1px solid rgba(220, 53, 69, 0.2);
        padding: 5px 12px;
        border-radius: 20px;
        margin: 5px 3px;
        font-weight: 500;
        font-size: 13px;
    }
    .skill-badge-additional {
        display: inline-block;
        background-color: rgba(13, 110, 253, 0.1);
        color: #0d6efd;
        border: 1px solid rgba(13, 110, 253, 0.2);
        padding: 5px 12px;
        border-radius: 20px;
        margin: 5px 3px;
        font-weight: 500;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# --- Application Header ---
st.title("📄 SmartCV: AI Resume Screening System")
st.markdown("Automate applicant evaluation through natural language processing (NLP), skill mapping, and TF-IDF Cosine Similarity.")
st.markdown("---")


# --- Sidebar Setup ---
st.sidebar.header("⚙️ Screener Controls")

# 1. Job Description Loader
st.sidebar.subheader("Job Description")
default_jd = load_default_jd()
job_desc_input = st.sidebar.text_area(
    "Edit or paste the target Job Description:",
    value=default_jd,
    height=250,
    help="Changes made here will update the matching parameters in real-time."
)

# Button to reset Job Description
if st.sidebar.button("🔄 Reset to Default JD"):
    st.session_state["jd_content"] = default_jd
    st.rerun()

# 2. Portfolio Project Card (for user portfolio visibility)
st.sidebar.markdown("---")
st.sidebar.subheader("🌟 Portfolio Profile")
with st.sidebar.expander("Show Portfolio Description", expanded=True):
    st.info("**AI Resume Screening System**\n\n"
            "- Developed an NLP-based Resume Screening System using Python, Scikit-learn, and Streamlit.\n"
            "- Implemented TF-IDF and Cosine Similarity to compare resumes with job descriptions.\n"
            "- Automated candidate evaluation through skill extraction and match-score generation.\n"
            "- Built an interactive web application for recruiters and job seekers.")


# --- Main Dashboard Core ---

# Define session state variables to hold resume text and filenames
if "resume_text" not in st.session_state:
    st.session_state["resume_text"] = None
if "resume_filename" not in st.session_state:
    st.session_state["resume_filename"] = None

# Grid Columns for Resume Upload & Demo Load
upload_col, demo_col = st.columns([3, 1])

with upload_col:
    uploaded_file = st.file_uploader("Upload Resume PDF", type=["pdf"])

with demo_col:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("🚀 Load Demo AI/ML Resume", use_container_width=True):
        st.session_state["resume_text"] = SAMPLE_RESUME_TEXT
        st.session_state["resume_filename"] = "Jane_Doe_Resume_Demo.pdf"
        st.success("Sample AI/ML Resume Loaded successfully!")

# Set resume state if a file is uploaded
if uploaded_file is not None:
    # Avoid recalculating if file is already loaded
    if st.session_state["resume_filename"] != uploaded_file.name:
        with st.spinner("Extracting text from PDF resume..."):
            try:
                extracted_text = extract_text_from_pdf(uploaded_file)
                if not extracted_text:
                    st.error("No readable text found in PDF. Make sure it is not scanned/image-only.")
                else:
                    st.session_state["resume_text"] = extracted_text
                    st.session_state["resume_filename"] = uploaded_file.name
                    st.success(f"Successfully processed {uploaded_file.name}!")
            except Exception as e:
                st.error(f"Error reading PDF: {e}")

# If we have a resume loaded (either uploaded or demo)
if st.session_state["resume_text"]:
    resume_text = st.session_state["resume_text"]
    
    # 1. Calculate Scores
    # Compute Raw Cosine Similarity via TF-IDF
    tfidf_score = calculate_similarity(resume_text, job_desc_input)
    
    # Extract skills
    jd_skills = set(extract_skills(job_desc_input))
    resume_skills = set(extract_skills(resume_text))
    
    detected_skills = jd_skills.intersection(resume_skills)
    missing_skills = jd_skills.difference(resume_skills)
    additional_skills = resume_skills.difference(jd_skills)
    
    # Calculate Keyword Match Score (ratio of matched JD skills to total JD skills)
    if len(jd_skills) > 0:
        skills_match_ratio = (len(detected_skills) / len(jd_skills)) * 100
    else:
        skills_match_ratio = 0.0
        
    # Hybrid Score: 60% TF-IDF Cosine Similarity + 40% Skills Keyword Match
    # This prevents the score from being artificially depressed by length discrepancies in plain cosine similarity.
    # It balances general semantic/vocabulary matching with strict technical skill requirements.
    hybrid_score = round((0.6 * tfidf_score) + (0.4 * skills_match_ratio), 1)
    
    # 2. Build Dashboard Metrics Top Row
    st.markdown("### 📊 Evaluation Summary")
    
    # HTML formatted dynamic progress bar card
    def get_progress_bar_html(score):
        if score >= 75:
            color = "#198754"  # Strong Green
            status = "Strong Match (Excellent Fit)"
        elif score >= 50:
            color = "#fd7e14"  # Bright Orange
            status = "Moderate Match (Good Potential)"
        else:
            color = "#dc3545"  # Crimson Red
            status = "Low Match (Needs Review)"
            
        return f"""
        <div style="margin-top: 10px; margin-bottom: 25px; padding: 20px; border-radius: 10px; border-left: 5px solid {color}; background-color: rgba(128, 128, 128, 0.08);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-weight: 600; font-size: 17px;">Match Classification: <strong style="color: {color};">{status}</strong></span>
                <span style="font-weight: 800; font-size: 24px; color: {color};">{score}%</span>
            </div>
            <div style="background-color: rgba(128, 128, 128, 0.2); border-radius: 10px; height: 16px; width: 100%; overflow: hidden;">
                <div style="background-color: {color}; width: {score}%; height: 100%; border-radius: 10px; transition: width 0.8s ease;"></div>
            </div>
        </div>
        """
    
    st.markdown(get_progress_bar_html(hybrid_score), unsafe_allow_html=True)
    
    # Metric cards row
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.markdown(f"""
        <div class="metric-card">
            <h5 style="margin: 0; color: #888;">Hybrid Match Score</h5>
            <h2 style="margin: 10px 0 0 0; color: #0d6efd; font-size: 32px;">{hybrid_score}%</h2>
        </div>
        """, unsafe_allow_html=True)
        
    with m_col2:
        st.markdown(f"""
        <div class="metric-card">
            <h5 style="margin: 0; color: #888;">TF-IDF Cosine Similarity</h5>
            <h2 style="margin: 10px 0 0 0; font-size: 32px;">{tfidf_score}%</h2>
        </div>
        """, unsafe_allow_html=True)
        
    with m_col3:
        st.markdown(f"""
        <div class="metric-card">
            <h5 style="margin: 0; color: #888;">Skills Identified</h5>
            <h2 style="margin: 10px 0 0 0; color: #198754; font-size: 32px;">{len(detected_skills)} / {len(jd_skills)}</h2>
        </div>
        """, unsafe_allow_html=True)
        
    with m_col4:
        st.markdown(f"""
        <div class="metric-card">
            <h5 style="margin: 0; color: #888;">Extra Skills Matched</h5>
            <h2 style="margin: 10px 0 0 0; color: #6f42c1; font-size: 32px;">{len(additional_skills)}</h2>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 3. Tabs for Deep-Dive Analysis
    tab_skills, tab_profile, tab_feedback, tab_raw = st.tabs([
        "🔍 Skills Analysis", 
        "👤 Profile Summary", 
        "💡 Suggestions & Feedback",
        "📄 Raw Extracted Text"
    ])
    
    with tab_skills:
        st.subheader("Skills Profiler")
        st.markdown("Below is a breakdown of technical skills mapped from the job description and the resume.")
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### ✅ Detected Target Skills")
            st.markdown("These skills were requested by the JD and found in the candidate's resume:")
            if detected_skills:
                badges_html = "".join([f'<span class="skill-badge-present">{skill}</span>' for skill in sorted(detected_skills)])
                st.markdown(badges_html, unsafe_allow_html=True)
            else:
                st.warning("No matching Job Description skills detected in the resume.")
                
            st.markdown("<br>#### ➕ Additional Skills Found", unsafe_allow_html=True)
            st.markdown("Extra technical skills detected in the resume (not explicitly listed in the Job Description):")
            if additional_skills:
                add_badges_html = "".join([f'<span class="skill-badge-additional">{skill}</span>' for skill in sorted(additional_skills)])
                st.markdown(add_badges_html, unsafe_allow_html=True)
            else:
                st.info("No additional skills from the defined list were found in the resume.")
                
        with c2:
            st.markdown("#### ❌ Missing Target Skills")
            st.markdown("These skills are requested by the JD but were **not** found in the resume:")
            if missing_skills:
                missing_badges_html = "".join([f'<span class="skill-badge-missing">{skill}</span>' for skill in sorted(missing_skills)])
                st.markdown(missing_badges_html, unsafe_allow_html=True)
            else:
                st.success("Excellent! The candidate has all the skills requested in the Job Description.")
                
    with tab_profile:
        st.subheader("Extracted Candidate Profile")
        st.markdown("Heuristics-based profile scanner results:")
        
        prof_c1, prof_c2 = st.columns(2)
        with prof_c1:
            st.markdown("#### 📞 Contact & Coordinates")
            contact_info = extract_contact_info(resume_text)
            st.markdown(f"**Email:** {contact_info['Email']}")
            st.markdown(f"**Phone:** {contact_info['Phone']}")
            
            st.markdown("**Professional Profile & Social Links:**")
            if contact_info['Socials']:
                for link in contact_info['Socials']:
                    st.markdown(f"- [{link}]({link})")
            else:
                st.write("No LinkedIn or GitHub links detected.")
                
        with prof_c2:
            st.markdown("#### 🎓 Education History")
            education_lines = extract_education(resume_text)
            if education_lines:
                for line in education_lines:
                    st.markdown(f"- {line}")
            else:
                st.write("Could not reliably extract education entries. Please check the raw text tab.")
                
    with tab_feedback:
        st.subheader("Matching Feedback & Recommendations")
        
        # Rule-based feedback generation
        st.markdown("#### Analysis Verdict")
        if hybrid_score >= 75:
            st.success("🟢 **Highly Recommended:** This candidate is a strong fit. They possess a high density of the core keywords and required skills, showing alignment both semantically and technically.")
        elif hybrid_score >= 50:
            st.warning("🟡 **Potential Match:** The candidate shows potential but lacks several key technical components listed in the JD. Consider checking if they have adjacent project experience.")
        else:
            st.error("🔴 **Low Match:** The candidate has limited overlap with the job description. Substantial retraining or additional skill acquisition would be required.")
            
        st.markdown("#### Actionable Steps to Improve Alignment")
        st.markdown("If the candidate is seeking to improve their profile for this specific role, they should focus on:")
        
        if missing_skills:
            st.markdown("**1. Adding Missing Skill Keywords:**")
            st.markdown("Incorporate active, project-focused descriptions representing these missing tools and libraries:")
            suggested_additions = list(missing_skills)[:5]
            st.markdown(", ".join([f"`{s}`" for s in suggested_additions]))
            
            st.markdown("**2. Showcasing Project Portfolio:**")
            st.markdown(f"Build a miniature prototype or portfolio project implementing one of: **{', '.join(suggested_additions[:3])}** and link it on GitHub.")
        else:
            st.markdown("The candidate has fully aligned keywords! They should focus on refining the project impact metrics (e.g. throughput, accuracy percentages) on their resume.")

    with tab_raw:
        st.subheader("Extracted Plain Text")
        st.markdown("This is the exact plain text parsed from the uploaded file, utilized by the TF-IDF Vectorizer:")
        st.code(resume_text, language="text")

else:
    # Landing page state when no resume is uploaded
    st.info("💡 **Getting Started:** Upload a candidate's resume in PDF format using the upload box, or click the **'Load Demo AI/ML Resume'** button on the right to test immediately with sample data!")
    
    # Beautiful landing illustrations
    st.markdown("### How the AI Resume Screening System Works:")
    l_col1, l_col2, l_col3 = st.columns(3)
    with l_col1:
        st.markdown("""
        #### 1. PDF Parsing
        Uses **PyPDF2** to convert binary PDF resumes into structured raw text blocks, handling encodings and page layout reads.
        """)
    with l_col2:
        st.markdown("""
        #### 2. NLP & Vectorization
        Preprocesses text (lowercase, spaces) and applies Scikit-learn's **TF-IDF Vectorizer** to represent the vocabulary of both documents.
        """)
    with l_col3:
        st.markdown("""
        #### 3. Mathematical Matching
        Computes the **Cosine Similarity** between the vectors and runs regex-based keyword mappings for precise skill profiling.
        """)
