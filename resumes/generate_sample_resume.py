import os
import sys

def build_pdf():
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        
        pdf_path = os.path.join(os.path.dirname(__file__), "sample_resume.pdf")
        doc = SimpleDocTemplate(pdf_path, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
        story = []
        
        styles = getSampleStyleSheet()
        
        # Define styles
        name_style = ParagraphStyle(
            'NameStyle',
            parent=styles['Heading1'],
            fontSize=24,
            leading=28,
            textColor=colors.HexColor("#0d6efd"),
            spaceAfter=6
        )
        
        title_style = ParagraphStyle(
            'TitleStyle',
            parent=styles['Normal'],
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#6c757d"),
            spaceAfter=15
        )
        
        h2_style = ParagraphStyle(
            'H2Style',
            parent=styles['Heading2'],
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#198754"),
            spaceBefore=10,
            spaceAfter=6,
            keepWithNext=True
        )
        
        body_style = ParagraphStyle(
            'BodyStyle',
            parent=styles['BodyText'],
            fontSize=10,
            leading=14,
            spaceAfter=4
        )
        
        # Name & Title
        story.append(Paragraph("Jane Doe", name_style))
        story.append(Paragraph("AI/ML Engineer Graduate | email: jane.doe@example.com | phone: +1-555-0199 | github.com/janedoe | linkedin.com/in/janedoe", title_style))
        story.append(Spacer(1, 10))
        
        # Education
        story.append(Paragraph("Education", h2_style))
        story.append(Paragraph("<b>Bachelor of Science in Computer Science, Major in Data Science</b> - State University (2022 - 2026)", body_style))
        story.append(Paragraph("Relevant Coursework: Machine Learning, Neural Networks, Linear Algebra, Probability & Statistics, Data Structures and Algorithms", body_style))
        story.append(Spacer(1, 10))
        
        # Skills
        story.append(Paragraph("Technical Skills", h2_style))
        story.append(Paragraph("<b>Languages:</b> Python, SQL, C++", body_style))
        story.append(Paragraph("<b>Libraries:</b> Scikit-learn, TensorFlow, Pandas, NumPy, Matplotlib, Seaborn", body_style))
        story.append(Paragraph("<b>Concepts:</b> Machine Learning, Natural Language Processing (NLP), Classification, Regression, Cosine Similarity", body_style))
        story.append(Paragraph("<b>Tools:</b> Git, Jupyter Notebooks, VS Code", body_style))
        story.append(Spacer(1, 10))
        
        # Projects
        story.append(Paragraph("Key Projects", h2_style))
        story.append(Paragraph("<b>1. NLP Resume Screener:</b>", body_style))
        story.append(Paragraph("Designed and built a Streamlit application analyzing resume alignment with job descriptions. Utilized Scikit-learn for TF-IDF Vectorization and Cosine Similarity calculation. Automated skill mapping and missing keyword flagging.", body_style))
        story.append(Spacer(1, 6))
        story.append(Paragraph("<b>2. Predict Customer Churn (Machine Learning):</b>", body_style))
        story.append(Paragraph("Structured ML models utilizing Scikit-learn (Random Forest, Logistic Regression) to analyze customer behavior patterns. Handled data pre-processing with Pandas and NumPy, achieving 89% classification accuracy. Performed hyperparameter tuning using GridSearchCV.", body_style))
        
        doc.build(story)
        print(f"SUCCESS: Generated sample_resume.pdf at: {pdf_path}")
    except Exception as e:
        print(f"FAILED: Could not generate PDF. Error: {e}")

if __name__ == "__main__":
    build_pdf()
