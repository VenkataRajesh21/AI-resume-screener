# AI Resume Screening System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-resume-screener-bfj7flneavgrmczqf7y6ax.streamlit.app/)

An NLP-based Resume Screening System built with Python, Scikit-learn, and Streamlit. This application parses resume PDFs, extracts text, identifies skills, and computes compatibility percentages against target Job Descriptions using TF-IDF Vectorization and Cosine Similarity. 

This project is structured as a production-quality, beginner-friendly machine learning portfolio project for AI/ML engineers.

👉 **[Interact with the Live Demo here](https://ai-resume-screener-bfj7flneavgrmczqf7y6ax.streamlit.app/)**


---

## 🚀 Key Features

*   **PDF Extraction**: Automated parsing of PDF files using a robust PyPDF2 loader.
*   **Custom NLP Skill Mapping**: Scans resumes and job descriptions for matching and missing skills based on a custom-designed regex glossary of 50+ key software and data science capabilities.
*   **TF-IDF & Cosine Similarity Match**: Generates vocabulary vectors for both documents and calculates mathematical overlap.
*   **Hybrid Evaluation Score**: Combines 60% semantic similarity (TF-IDF) and 40% keyword match density to construct an accurate fit metric.
*   **Dashboard Visualizer**: Dynamic, modern Streamlit UI with light/dark theme responsiveness, interactive Job Description editing, colored progress bars, tabbed deep-dives, and a **"Load Demo Resume"** button for instant testing.
*   **Error Protection**: Graceful handling of corrupted/non-standard PDFs.

---

## 📁 Project Directory Structure

```text
ai-resume-screener/
├── app.py                      # Main Streamlit UI & NLP Backend Code
├── requirements.txt            # Project Dependencies
├── README.md                   # Project Setup & Portfolio Guidelines
├── data/
│   └── job_description.txt     # Target Job Description Text File
├── resumes/                    # Folder for saving candidate resumes
└── assets/                     # Folder for logos, images, or screenshots
```

---

## 🛠️ Installation & Setup

Follow these steps to run the application locally on your computer:

### 1. Prerequisites
Ensure you have **Python 3.8+** installed on your system. You can check your version by running:
```bash
python --version
```

### 2. Clone or Copy the Project
Ensure all project files are placed in the structure shown above.

### 3. Install Dependencies
Open your terminal/command prompt, navigate to the `ai-resume-screener/` directory, and install the required Python libraries using `pip`:
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
Start the local development server by running:
```bash
streamlit run app.py
```
This will automatically launch the web interface in your default browser at `http://localhost:8501`.

---

## 📖 How to Use the App

1.  **Configure Job Description**:
    *   The app loads the default profile from `data/job_description.txt` on startup.
    *   You can edit the Job Description in real-time using the text area in the **left sidebar**.
2.  **Evaluate a Resume**:
    *   Drag and drop any Resume PDF into the upload box.
    *   Alternatively, click **"Load Demo AI/ML Resume"** to populate the system with a sample candidate profile.
3.  **Inspect Results**:
    *   **Dashboard Overview**: View the match classification, hybrid compatibility score, and metrics.
    *   **Skills Analysis**: Compare matching, missing, and additional candidate competencies side-by-side.
    *   **Profile Summary**: View extracted contact details, links, and education history.
    *   **Raw Extracted Text**: Verify the text extracted directly from the PDF.

---

## 💡 Portfolio / Resume Bullet Points

If you are showcasing this project on your CV, here is a polished resume description:

### **AI Resume Screening System**
*   Developed an NLP-based Resume Screening System using Python, Scikit-learn, and Streamlit.
*   Implemented TF-IDF and Cosine Similarity to compare resumes with job descriptions.
*   Automated candidate evaluation through skill extraction and match-score generation.
*   Built an interactive web application for recruiters and job seekers.

---

## ⚙️ Mathematical Background

### 1. TF-IDF Vectorization
**TF-IDF (Term Frequency-Inverse Document Frequency)** measures how important a word is to a document relative to a collection of documents (corpus). It reduces the weight of common English stopwords (e.g. *the, an, is*) and increases the weight of rare technical terms (e.g. *pytorch, docker*).

### 2. Cosine Similarity
Cosine similarity calculates the cosine of the angle between two multi-dimensional vectors in a vector space. It determines how similar the documents are in terms of subject matter/vocabulary, independent of the document length:

$$\text{Similarity}(A, B) = \cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|}$$
