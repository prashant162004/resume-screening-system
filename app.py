import streamlit as st
import pandas as pd
import numpy as np
import string
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download standard NLTK data for stopwords
@st.cache_resource
def download_nltk_data():
    try:
        nltk.download('stopwords')
    except Exception as e:
        st.warning(f"Error downloading NLTK stopwords: {e}")

download_nltk_data()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Replace newlines and extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Common skills to extract
TECH_SKILLS = [
    'python', 'java', 'sql', 'machine learning', 'data analysis', 'aws', 
    'azure', 'gcp', 'nlp', 'deep learning', 'react', 'javascript', 'html', 
    'css', 'docker', 'kubernetes', 'git', 'agile', 'linux', 'c++', 'c#', 
    'tableau', 'power bi', 'excel', 'pandas', 'numpy', 'scikit-learn'
]

def extract_skills(text):
    text_lower = text.lower()
    extracted = [skill for skill in TECH_SKILLS if skill in text_lower]
    return list(set(extracted))

@st.cache_data
def load_and_preprocess_resumes():
    df = pd.read_csv("data/resumes.csv")
    df = df.dropna(subset=['Resume_str'])
    
    # Process text
    df['Cleaned_Resume'] = df['Resume_str'].apply(preprocess_text)
    # Extract skills
    df['Extracted_Skills'] = df['Resume_str'].apply(extract_skills)
    
    return df

st.set_page_config(page_title="Resume Screening & Candidate Ranking", layout="wide")
st.title("NLP-based Resume Screening and Candidate Ranking")

st.sidebar.header("Resume Dataset")
with st.spinner("Loading resumes..."):
    try:
        resumes_df = load_and_preprocess_resumes()
        st.sidebar.success(f"Loaded {len(resumes_df)} resumes successfully!")
    except Exception as e:
        st.sidebar.error(f"Error loading resumes: {e}")
        st.stop()

st.subheader("Enter Job Description")
default_jd = """We are looking for a Data Scientist with strong experience in Python, Machine Learning, and NLP. 
The ideal candidate should have experience with Pandas, Numpy, and Scikit-Learn.
Familiarity with Cloud platforms like AWS or Azure is a plus."""

job_description = st.text_area("Job Description", value=default_jd, height=150)

if st.button("Rank Candidates"):
    if not job_description.strip():
        st.warning("Please enter a job description.")
    else:
        with st.spinner("Calculating similarity and ranking candidates..."):
            # Clean and extract JD skills
            clean_jd = preprocess_text(job_description)
            jd_skills = extract_skills(job_description)
            
            # Use TF-IDF and Cosine Similarity
            vectorizer = TfidfVectorizer()
            all_text = resumes_df['Cleaned_Resume'].tolist() + [clean_jd]
            tfidf_matrix = vectorizer.fit_transform(all_text)
            
            # The last element is the JD
            resume_vectors = tfidf_matrix[:-1]
            jd_vector = tfidf_matrix[-1]
            
            similarities = cosine_similarity(jd_vector, resume_vectors).flatten()
            
            # Add scores and ranks
            results_df = resumes_df.copy()
            results_df['Match_Score'] = np.round(similarities * 100, 2)
            results_df = results_df.sort_values(by='Match_Score', ascending=False).reset_index(drop=True)
            results_df['Rank'] = results_df.index + 1
            
            # Find missing skills
            def get_missing_skills(resume_skills):
                # jd_skills not in resume_skills
                missing = [s for s in jd_skills if s not in resume_skills]
                return missing if missing else ['None']
            
            results_df['Missing_Skills'] = results_df['Extracted_Skills'].apply(get_missing_skills)
            
            # Output dataframe
            st.subheader("Top Candidates")
            display_cols = ['Rank', 'ID', 'Category', 'Match_Score', 'Extracted_Skills', 'Missing_Skills']
            final_view = results_df[display_cols]
            
            st.dataframe(final_view.head(20), use_container_width=True)
            
            st.subheader("Top 3 Candidate Profiles")
            for i in range(3):
                if i >= len(results_df):
                    break
                row = results_df.iloc[i]
                with st.expander(f"Rank {row['Rank']}: ID {row['ID']} ({row['Category']}) - Score: {row['Match_Score']}%"):
                    # Present skills neatly
                    st.write("**Extracted Skills:**", ", ".join(row['Extracted_Skills']) if row['Extracted_Skills'] else "None")
                    st.markdown(f"**Missing Skills:** :red[{', '.join(row['Missing_Skills'])}]")
                    st.write("**Resume Snippet:**")
                    st.info(row['Resume_str'][:600].replace('\n', ' ') + "...")
