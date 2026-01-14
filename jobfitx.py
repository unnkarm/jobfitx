import streamlit as st
import pandas as pd
import numpy as np
import re, torch, torch.nn as nn, pickle
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
import PyPDF2
from io import BytesIO
import requests
import os
from dotenv import load_dotenv

# Load credentials from .env file
load_dotenv()
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY")

st.set_page_config(page_title="JobFit", page_icon="🎯", layout="wide")

ACTION_VERBS = {
    "Leadership": ["Spearheaded", "Orchestrated", "Catalyzed", "Governed", "Steered", "Championed"],
    "Technical": ["Architected", "Deployed", "Integrated", "Automated", "Engineered", "Optimized"],
    "Results": ["Amplified", "Maximized", "Generated", "Surpassed", "Yielded", "Delivered"],
    "Creative": ["Designed", "Conceptualized", "Innovated", "Pioneered", "Crafted"],
    "Analytical": ["Analyzed", "Evaluated", "Investigated", "Assessed", "Measured"]
}

# Enhanced CSS
st.markdown("""<style>
.main{background:linear-gradient(135deg,#0a0a0a 0%,#1a1a1a 100%);color:#e0e0e0}
.main-header{font-size:3.5rem;font-weight:800;color:#fff;text-align:center;padding:2rem 0;
letter-spacing:3px;text-transform:uppercase;background:linear-gradient(90deg,#fff 0%,#888 50%,#fff 100%);
-webkit-background-clip:text;-webkit-text-fill-color:transparent;border-bottom:3px solid #333}
.sub-header{font-size:1.3rem;text-align:center;color:#aaa;margin-bottom:3rem;font-style:italic}
.metric-card{background:linear-gradient(135deg,#1a1a1a 0%,#2a2a2a 100%);padding:2rem;
border-radius:10px;border:2px solid #333;text-align:center;box-shadow:0 4px 15px rgba(255,255,255,0.1);
transition:all 0.3s ease}
.metric-card:hover{transform:translateY(-5px);border-color:#666;box-shadow:0 8px 25px rgba(255,255,255,0.2)}
.metric-card h3{font-size:2.5rem;margin:0.5rem 0;color:#fff;font-weight:700}
.skill-tag{display:inline-block;background:linear-gradient(135deg,#2a2a2a 0%,#3a3a3a 100%);
border:1px solid #555;padding:0.6rem 1.2rem;margin:0.3rem;border-radius:20px;color:#e0e0e0;
transition:all 0.2s ease}
.skill-tag:hover{background:linear-gradient(135deg,#3a3a3a 0%,#4a4a4a 100%);transform:scale(1.05)}
.missing-skill-tag{display:inline-block;background:#1a1a1a;padding:0.6rem 1.2rem;margin:0.3rem;
border-radius:20px;border:2px dashed #666;color:#999}
.advice-box{background:linear-gradient(135deg,#1a1a1a 0%,#252525 100%);padding:2rem;
border-radius:10px;border-left:5px solid #666;margin:1.5rem 0;box-shadow:0 2px 10px rgba(0,0,0,0.5)}
.job-card{background:linear-gradient(135deg,#1a1a1a 0%,#252525 100%);padding:2rem;
border-radius:10px;border:2px solid #333;margin:1.5rem 0;transition:all 0.3s ease}
.job-card:hover{border-color:#777;box-shadow:0 5px 20px rgba(255,255,255,0.1);transform:translateX(5px)}
.improvement-box{background:linear-gradient(135deg,#1a1a1a 0%,#252525 100%);
border:2px solid #333;padding:1.5rem;border-radius:10px;margin:1rem 0}
.stTabs [data-baseweb="tab-list"]{background-color:#0a0a0a;border-bottom:2px solid #333;gap:20px}
.stTabs [data-baseweb="tab"]{color:#888;font-size:1.1rem;font-weight:600;padding:1rem 2rem}
.stTabs [aria-selected="true"]{color:#fff;border-bottom:3px solid #fff}
.stButton > button{background:linear-gradient(135deg,#2a2a2a 0%,#3a3a3a 100%);color:white;
border:2px solid #555;padding:0.8rem 2rem;font-size:1.1rem;font-weight:600;border-radius:8px;
transition:all 0.3s ease}
.stButton > button:hover{background:linear-gradient(135deg,#3a3a3a 0%,#4a4a4a 100%);
border-color:#777;transform:translateY(-2px);box-shadow:0 5px 15px rgba(255,255,255,0.2)}
</style>""", unsafe_allow_html=True)

def fetch_live_jobs(query, location="us"):
    url = f"https://api.adzuna.com/v1/api/jobs/{location}/search/1"
    params = {"app_id": ADZUNA_APP_ID, "app_key": ADZUNA_APP_KEY, "what": query, 
              "results_per_page": 10, "content-type": "application/json"}
    try:
        response = requests.get(url, params=params, timeout=10)
        return response.json().get('results', []) if response.status_code == 200 else None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

def suggest_improvements(text):
    suggestions = []
    weak_phrases = [
        (r"was responsible for", "Replace with 'Led', 'Managed', or 'Oversaw'"),
        (r"worked on", "Use 'Developed', 'Built', or 'Created'"),
        (r"helped with", "Use 'Contributed to', 'Facilitated', or 'Supported'"),
        (r"handled", "Use 'Managed', 'Processed', or 'Coordinated'"),
        (r"duties included", "Remove and start with action verbs"),
        (r"participated in", "Replace with 'Collaborated on'")
    ]
    
    lines = text.split('\n')
    for line_num, line in enumerate(lines, 1):
        if line.strip():
            for phrase_pattern, suggestion in weak_phrases:
                if re.search(phrase_pattern, line, re.IGNORECASE):
                    verb_category = list(ACTION_VERBS.keys())[line_num % len(ACTION_VERBS)]
                    example_verb = ACTION_VERBS[verb_category][0]
                    suggestions.append({
                        "line_number": line_num,
                        "original": line.strip(),
                        "issue": f"Basic phrasing: '{re.search(phrase_pattern, line, re.IGNORECASE).group()}'",
                        "suggestion": suggestion,
                        "example": f"Try: '{example_verb} [achievement with metrics]'"
                    })
    
    if not re.search(r'\d+%|\d+\+|increased|decreased|improved', text, re.IGNORECASE):
        suggestions.append({
            "line_number": 0,
            "original": "Overall Content",
            "issue": "Missing impact metrics",
            "suggestion": "Add results or data points",
            "example": "Try: 'Increased efficiency by 20%'"
        })
    return suggestions

@st.cache_resource
def load_model_artifacts():
    try:
        with open("model_config.pkl", "rb") as f: config = pickle.load(f)
        with open("vectorizer.pkl", "rb") as f: vectorizer = pickle.load(f)
        with open("scaler.pkl", "rb") as f: scaler = pickle.load(f)
        with open("label_encoder.pkl", "rb") as f: le = pickle.load(f)
        
        class AdvancedResumeClassifier(nn.Module):
            def __init__(self, input_dim, hidden_dims, output_dim, dropout=0.3):
                super().__init__()
                layers = []
                prev_dim = input_dim
                for hidden_dim in hidden_dims:
                    layers.extend([nn.Linear(prev_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), 
                                 nn.ReLU(), nn.Dropout(dropout)])
                    prev_dim = hidden_dim
                layers.append(nn.Linear(prev_dim, output_dim))
                self.network = nn.Sequential(*layers)
            def forward(self, x): return self.network(x)
        
        model = AdvancedResumeClassifier(config['input_dim'], config['hidden_dims'], 
                                        config['output_dim'], config['dropout'])
        model.load_state_dict(torch.load("resume_model.pth", map_location=torch.device('cpu')))
        model.eval()
        
        with open("training_history.pkl", "rb") as f: history = pickle.load(f)
        return model, vectorizer, scaler, le, history, config
    except FileNotFoundError:
        st.error("⚠️ System files not found. Ensure training is complete.")
        st.stop()

@st.cache_data
def load_data():
    try:
        return pd.read_csv("jobs.csv"), pd.read_csv("resumes.csv")
    except FileNotFoundError:
        st.error("⚠️ Data files not found!")
        st.stop()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def extract_statistical_features(text):
    features = {'word_count': len(text.split()), 'char_count': len(text)}
    features['avg_word_length'] = features['char_count'] / max(features['word_count'], 1)
    skill_keywords = ['python', 'java', 'javascript', 'machine learning', 'deep learning',
                     'sql', 'data', 'analysis', 'project', 'management', 'leadership',
                     'communication', 'teamwork', 'agile', 'scrum', 'aws', 'cloud',
                     'docker', 'kubernetes', 'react', 'angular', 'node', 'api']
    features['skill_count'] = sum(1 for skill in skill_keywords if skill in text.lower())
    return features

def extract_text_from_pdf(pdf_file):
    pdf_reader = PyPDF2.PdfReader(BytesIO(pdf_file.read()))
    return "".join(page.extract_text() for page in pdf_reader.pages)

def analyze_resume(resume_text, model, vectorizer, scaler, le, jobs_df):
    cleaned_text = clean_text(resume_text)
    tfidf_features = vectorizer.transform([cleaned_text]).toarray()
    stat_feat = extract_statistical_features(cleaned_text)
    stat_features = np.array([[stat_feat['word_count'], stat_feat['char_count'],
                              stat_feat['avg_word_length'], stat_feat['skill_count']]])
    stat_features_scaled = scaler.transform(stat_features)
    X = np.hstack([tfidf_features, stat_features_scaled])
    X_tensor = torch.tensor(X, dtype=torch.float32)
    
    with torch.no_grad():
        output = model(X_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        predicted_category = le.inverse_transform(predicted.numpy())[0]
        confidence_score = confidence.item() * 100
        top3_prob, top3_indices = torch.topk(probabilities, 3)
        top3_categories = le.inverse_transform(top3_indices[0].numpy())
        top3_confidences = top3_prob[0].numpy() * 100
    
    return {'predicted_category': predicted_category, 'confidence': confidence_score,
            'top3_categories': list(zip(top3_categories, top3_confidences)),
            'cleaned_text': cleaned_text, 'features': stat_feat}

def extract_skills_from_text(text):
    common_skills = {
        'programming': ['python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'typescript'],
        'web': ['html', 'css', 'react', 'angular', 'vue', 'node', 'django', 'flask'],
        'data': ['sql', 'mongodb', 'postgresql', 'mysql', 'redis', 'elasticsearch'],
        'ml_ai': ['machine learning', 'deep learning', 'tensorflow', 'pytorch', 'nlp'],
        'cloud': ['aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'terraform'],
        'soft': ['leadership', 'communication', 'teamwork', 'project management', 'agile']
    }
    found_skills = {}
    text_lower = text.lower()
    for category, skills in common_skills.items():
        found_skills[category] = [skill for skill in skills if skill in text_lower]
    return found_skills

def calculate_resume_strength(resume_text, category):
    cleaned = clean_text(resume_text)
    features = extract_statistical_features(cleaned)
    length_score = min(features['word_count'] / 500 * 30, 30)
    skill_score = min(features['skill_count'] * 5, 30)
    sections = ['experience', 'education', 'skills', 'projects']
    section_score = sum(10 for section in sections if section in cleaned)
    return min(length_score + skill_score + section_score, 100)

def find_skill_gaps(resume_skills, job_category, jobs_df):
    category_jobs = jobs_df[jobs_df['Job Title'].str.contains(job_category, case=False, na=False)]
    if len(category_jobs) == 0: return {}
    job_text = ' '.join(category_jobs['Job Description'].astype(str))
    job_skills = extract_skills_from_text(job_text)
    missing = {}
    for category, skills in job_skills.items():
        missing[category] = [skill for skill in skills if skill not in str(resume_skills).lower()]
    return missing

def generate_career_roadmap(predicted_category, resume_skills, missing_skills):
    roadmap = {'immediate': [], 'short_term': [], 'long_term': []}
    if missing_skills:
        top_missing = []
        for category, skills in missing_skills.items():
            top_missing.extend(skills[:2])
        roadmap['immediate'] = [f"Learn {skill}" for skill in top_missing[:3]]
        roadmap['immediate'].extend(["Add data-driven results", "Refine LinkedIn profile"])
    roadmap['short_term'] = [f"Get {predicted_category} certification",
        "Complete 2-3 portfolio projects", "Network with industry experts", "Apply to targeted roles"]
    roadmap['long_term'] = ["Apply for internships", "Open-source contributions",
        "Attend industry events", "Advanced professional training"]
    return roadmap

def create_confidence_chart(top3_predictions):
    categories = [pred[0] for pred in top3_predictions]
    confidences = [pred[1] for pred in top3_predictions]
    fig = go.Figure(data=[go.Bar(x=confidences, y=categories, orientation='h',
        marker=dict(color='#ffffff', line=dict(color='#333', width=2)),
        text=[f'{conf:.1f}%' for conf in confidences], textposition='auto',
        textfont=dict(size=14, color='#000'))])
    fig.update_layout(title="Top 3 Match Predictions", xaxis_title="Match Percentage (%)",
        yaxis_title="Role Category", height=300, showlegend=False,
        paper_bgcolor='#0a0a0a', plot_bgcolor='#1a1a1a',
        font=dict(color='#e0e0e0', size=12),
        xaxis=dict(gridcolor='#333', range=[0, 100]), yaxis=dict(gridcolor='#333'))
    return fig

def create_skill_distribution_chart(skills):
    categories, counts = [], []
    for category, skill_list in skills.items():
        if skill_list:
            categories.append(category.replace('_', ' ').title())
            counts.append(len(skill_list))
    if not categories: return None
    colors = ['#ffffff', '#cccccc', '#999999', '#666666', '#444444', '#333333']
    fig = go.Figure(data=[go.Pie(labels=categories, values=counts, hole=.4,
        marker=dict(colors=colors[:len(categories)], line=dict(color='#0a0a0a', width=2)),
        textfont=dict(size=14))])
    fig.update_layout(title="Skills Portfolio Breakdown", height=400,
        paper_bgcolor='#0a0a0a', font=dict(color='#e0e0e0', size=12))
    return fig

def create_resume_strength_gauge(score):
    fig = go.Figure(go.Indicator(mode="gauge+number+delta", value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Content Strength Score", 'font': {'color': '#e0e0e0', 'size': 16}},
        delta={'reference': 70, 'font': {'color': '#e0e0e0'}},
        number={'font': {'color': '#ffffff', 'size': 40}},
        gauge={'axis': {'range': [None, 100], 'tickcolor': '#e0e0e0'},
            'bar': {'color': "#ffffff", 'thickness': 0.8},
            'steps': [{'range': [0, 40], 'color': "#1a1a1a"},
                     {'range': [40, 70], 'color': "#333333"},
                     {'range': [70, 100], 'color': "#555555"}],
            'threshold': {'line': {'color': "#ffffff", 'width': 4},
                        'thickness': 0.75, 'value': 85}}))
    fig.update_layout(height=300, paper_bgcolor='#0a0a0a', font=dict(color='#e0e0e0'))
    return fig

def main():
    model, vectorizer, scaler, le, history, config = load_model_artifacts()
    jobs_df, resumes_df = load_data()
    
    st.markdown('<h1 class="main-header">🎯 JobFit </h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Data-Driven Career Navigation and Role Matching</p>', 
                unsafe_allow_html=True)
    
    with st.sidebar:
        st.header("🚀 System Overview")
        st.markdown("""
        **Platform Features:**
        - 🧠 Automated Role Classification
        - 📊 Statistical Content Analysis
        - 🎯 Dynamic Market Matching
        - 💡 Professional Optimization
        
        **Tech Stack:**
        - High-Performance Neural Nets
        - Live Market Connectivity
        - Interactive Data Viz
        """)
        
        st.divider()
        st.subheader("📈 System Metrics")
        col1, col2 = st.columns(2)
        col1.metric("Classifiers", len(le.classes_))
        col2.metric("Parameters", config['input_dim'])
        
        st.divider()
        st.markdown("""
        <div style='background:linear-gradient(135deg,#1a1a1a 0%,#2a2a2a 100%);
                    padding:1rem;border-radius:10px;border:2px solid #333'>
            <p style='text-align:center;color:#aaa;font-size:0.9rem;margin:0'>
                🏆 Competition Edition<br>💻 Development Showcase
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Document Analysis", "✨ Content Refiner", 
                                       "🔍 Market Search", "📚 Knowledge Hub"])
    
    with tab1:
        st.header("📤 Document Upload")
        col1, col2 = st.columns([2, 1])
        
        with col1:
            input_method = st.radio("Selection Method:", ["Upload File", "Direct Entry"], horizontal=True)
            resume_text = None
            
            if input_method == "Upload File":
                uploaded_file = st.file_uploader("Choose file", type=["txt", "pdf"])
                if uploaded_file:
                    with st.spinner("Processing document..."):
                        resume_text = extract_text_from_pdf(uploaded_file) if uploaded_file.type == "application/pdf" \
                                     else uploaded_file.read().decode("utf-8")
                    st.success("✅ Document uploaded!")
            else:
                resume_text = st.text_area("Input text:", height=300,
                    placeholder="Paste text here for processing...")
        
        with col2:
            st.info("💡 **Guidelines:**\n\n✓ Functional Experience\n✓ Skills Matrix\n✓ Education History\n✓ Quantifiable Impact")
        
        if resume_text and len(resume_text) > 100:
            if st.button("🚀 Run Analysis", type="primary", use_container_width=True):
                with st.spinner("Generating insights..."):
                    analysis = analyze_resume(resume_text, model, vectorizer, scaler, le, jobs_df)
                    st.success("✅ Processing Complete!")
                    st.divider()
                    
                    st.header("🎯 Target Role Alignment")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown(f"""<div class="metric-card">
                            <h3>{analysis['predicted_category']}</h3>
                            <p style="font-size:2rem;margin:0">🎯</p>
                            <p>Primary Alignment</p></div>""", unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""<div class="metric-card">
                            <h3>{analysis['confidence']:.1f}%</h3>
                            <p style="font-size:2rem;margin:0">📊</p>
                            <p>Match Confidence</p></div>""", unsafe_allow_html=True)
                    
                    with col3:
                        resume_strength = calculate_resume_strength(resume_text, analysis['predicted_category'])
                        st.markdown(f"""<div class="metric-card">
                            <h3>{resume_strength:.0f}/100</h3>
                            <p style="font-size:2rem;margin:0">⭐</p>
                            <p>Content Score</p></div>""", unsafe_allow_html=True)
                    
                    st.divider()
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("📈 Market Fit Visualization")
                        st.plotly_chart(create_confidence_chart(analysis['top3_categories']), 
                                      use_container_width=True)
                    
                    with col2:
                        st.subheader("💪 Professional Strength")
                        st.plotly_chart(create_resume_strength_gauge(resume_strength), 
                                      use_container_width=True)
                    
                    st.divider()
                    st.header("🛠️ Skills Inventory")
                    detected_skills = extract_skills_from_text(resume_text)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("✅ Profile Skills")
                        all_skills = []
                        for category, skills in detected_skills.items():
                            if skills:
                                st.write(f"**{category.replace('_', ' ').title()}:**")
                                st.markdown(''.join([f'<span class="skill-tag">{s}</span>' for s in skills]), 
                                          unsafe_allow_html=True)
                                all_skills.extend(skills)
                        if not all_skills:
                            st.warning("No keywords identified. Broaden your descriptions.")
                    
                    with col2:
                        st.subheader("❌ Growth Opportunities")
                        missing_skills = find_skill_gaps(detected_skills, analysis['predicted_category'], jobs_df)
                        if any(missing_skills.values()):
                            for category, skills in missing_skills.items():
                                if skills:
                                    st.write(f"**{category.replace('_', ' ').title()}:**")
                                    st.markdown(''.join([f'<span class="missing-skill-tag">{s}</span>' 
                                              for s in skills[:5]]), unsafe_allow_html=True)
                        else:
                            st.info("Excellent! Profile matches core market requirements.")
                    
                    if any(detected_skills.values()):
                        fig_skills = create_skill_distribution_chart(detected_skills)
                        if fig_skills:
                            st.plotly_chart(fig_skills, use_container_width=True)
                    
                    st.divider()
                    st.header("🗺️ Career Roadmap")
                    roadmap = generate_career_roadmap(analysis['predicted_category'], 
                                                     detected_skills, missing_skills)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.subheader("🎯 Priority Actions")
                        for i, action in enumerate(roadmap['immediate'], 1):
                            st.markdown(f"{i}. {action}")
                    with col2:
                        st.subheader("📅 Quarter 1")
                        for i, action in enumerate(roadmap['short_term'], 1):
                            st.markdown(f"{i}. {action}")
                    with col3:
                        st.subheader("🚀 Long-term Strategy")
                        for i, action in enumerate(roadmap['long_term'], 1):
                            st.markdown(f"{i}. {action}")
                    
                    st.divider()
                    st.header("💡 Professional Recommendations")
                    
                    if resume_strength < 50:
                        st.markdown("""<div class="advice-box">
                            <h4>⚠️ Content Review Required</h4>
                            <p><strong>Next Steps:</strong></p>
                            <ul>
                                <li>Integrate domain-specific keywords</li>
                                <li>Formalize impact with metrics</li>
                                <li>Detail core responsibilities</li>
                                <li>Add project portfolio links</li>
                            </ul></div>""", unsafe_allow_html=True)
                    elif resume_strength < 70:
                        st.markdown("""<div class="advice-box">
                            <h4>✅ Competitive Profile</h4>
                            <p><strong>Next Steps:</strong></p>
                            <ul>
                                <li>Emphasize leadership experience</li>
                                <li>List relevant certifications</li>
                                <li>Standardize formatting for systems</li>
                                <li>Include professional summary</li>
                            </ul></div>""", unsafe_allow_html=True)
                    else:
                        st.markdown("""<div class="advice-box">
                            <h4>🌟 Exceptional Alignment</h4>
                            <p><strong>Next Steps:</strong></p>
                            <ul>
                                <li>Tailor specific cover letters</li>
                                <li>Direct outreach to target firms</li>
                                <li>Technical interview preparation</li>
                                <li>Update online social presence</li>
                            </ul></div>""", unsafe_allow_html=True)
                    
                    st.divider()
                    report = f"""JOBFIT REPORT
========================
ROLE ALIGNMENT: {analysis['predicted_category']}
CONFIDENCE: {analysis['confidence']:.1f}%
SCORE: {resume_strength:.0f}/100

IDENTIFIED SKILLS: {', '.join([s for skills in detected_skills.values() for s in skills])}

MARKET RECOMMENDATIONS: {', '.join([s for skills in missing_skills.values() for s in skills[:10]])}

STRATEGIC STEPS:
{chr(10).join([f'- {action}' for action in roadmap['immediate']])}"""
                    
                    st.download_button("📥 Export Analysis", data=report,
                        file_name="jobfit_report.txt", mime="text/plain", use_container_width=True)
        
        elif resume_text:
            st.warning("Input requires a minimum of 100 characters for analysis.")
    
    with tab2:
        st.header("✨ Professional Refiner")
        st.write("Enhance wording with impactful alternatives")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            user_text = st.text_area("Paste content section:", height=300,
                placeholder="Example: I was responsible for a team and worked on Python projects.")
        
        with col2:
            st.markdown("### ⚡ Impact Verbs")
            for cat, verbs in ACTION_VERBS.items():
                with st.expander(cat):
                    st.write(", ".join(verbs))

        if st.button("✨ Refine My Content", use_container_width=True):
            if user_text:
                improvements = suggest_improvements(user_text)
                if improvements:
                    st.subheader("🛠️ Suggested Enhancements")
                    for imp in improvements:
                        with st.container():
                            st.markdown(f"""<div class="improvement-box">
                                <p><strong>Entry {imp['line_number'] if imp['line_number'] > 0 else 'Global'}:</strong> <i>"{imp['original']}"</i></p>
                                <p style="color:#ff4b4b">❌ {imp['issue']}</p>
                                <p style="color:#00ff00">✅ {imp['suggestion']}</p>
                                <p style="color:#aaa">{imp['example']}</p>
                            </div>""", unsafe_allow_html=True)
                else:
                    st.success("🌟 Content is strong and action-oriented!")
            else:
                st.warning("Please provide text to refine.")

    with tab3:
        st.header("🔍 Market Search")
        col1, col2 = st.columns([3, 1])
        with col1:
            job_query = st.text_input("Keywords:", 
                                     placeholder="e.g. Data Scientist, Manager")
        with col2:
            location = st.selectbox("Market:", ["us", "gb", "ca", "in", "au"], index=0)
        
        if st.button("🔍 Search Opportunities", use_container_width=True):
            if job_query:
                with st.spinner(f"Locating matches for {job_query}..."):
                    results = fetch_live_jobs(job_query, location)
                    if results:
                        st.write(f"Identified {len(results)} matches:")
                        for job in results:
                            with st.container():
                                st.markdown(f"""<div class="job-card">
                                    <h4>{job.get('title')}</h4>
                                    <p>🏢 <strong>{job.get('company', {}).get('display_name')}</strong> | 📍 {job.get('location', {}).get('display_name')}</p>
                                    <p>{job.get('description')[:200]}...</p>
                                    <a href="{job.get('redirect_url')}" target="_blank">
                                        <button style="background:#444;color:white;border:none;padding:5px 15px;border-radius:5px;cursor:pointer">
                                            View Posting
                                        </button>
                                    </a>
                                </div>""", unsafe_allow_html=True)
                    else:
                        st.error("No matches identified or service limit reached.")
            else:
                st.warning("Enter a role title to begin search.")

    with tab4:
        st.header("📚 Career Resources")
        
        st.subheader("🎓 Learning Platforms")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Online Courses:**
            - [Coursera](https://www.coursera.org)
            - [edX](https://www.edx.org)
            - [Udacity](https://www.udacity.com)
            - [LinkedIn Learning](https://www.linkedin.com/learning/)
            """)
        
        with col2:
            st.markdown("""
            **Coding Practice:**
            - [LeetCode](https://leetcode.com)
            - [HackerRank](https://www.hackerrank.com)
            - [CodeSignal](https://codesignal.com)
            - [Kaggle](https://www.kaggle.com) (for Data Science)
            """)
        
        st.subheader("💼 Job Boards")
        st.markdown("""
        - [LinkedIn Jobs](https://www.linkedin.com/jobs/)
        - [Indeed](https://www.indeed.com)
        - [Glassdoor](https://www.glassdoor.com)
        - [AngelList](https://angel.co) (for startups)
        - [Remote.co](https://remote.co) (remote positions)
        """)
        
        st.subheader("📖 Resume Tips")
        st.markdown("""
        1. **Use action verbs**: Led, Developed, Implemented, Achieved
        2. **Quantify achievements**: Use numbers, percentages, and metrics
        3. **Tailor for each job**: Customize keywords for specific positions
        4. **Keep it concise**: 1-2 pages maximum
        5. **Include relevant projects**: Showcase practical experience
        6. **Proofread carefully**: No typos or grammatical errors
        """)

if __name__ == "__main__":
    main()