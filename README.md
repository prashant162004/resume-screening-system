# NLP Resume Screening and Candidate Ranking System

This is a simple, easy-to-understand Natural Language Processing (NLP) project built in Python. Its goal is to screen resumes, compare them against a specific Job Description (JD), calculate a match score, rank candidates accordingly, and pinpoint the skills they are missing.

## Features
- Reads and parses resumes from a CSV dataset.
- Preprocesses text, removing stopwords and punctuation.
- Extracts predefined technical keywords (Skills) from resumes.
- Computes matching semantic scores between Resumes and Job Descriptions using TF-IDF and Cosine Similarity.
- Shows top candidates sorted by accuracy and highlights missing skills.

## Project Structure
```
resume_screening_project/
├── data/
│   └── resumes.csv               # The cleaned dataset of resumes
├── notebook/
│   └── resume_screening.ipynb    # Jupyter Notebook explaining steps in detail
├── app.py                        # Streamlit web interface
├── requirements.txt              # Standard Python dependencies
└── README.md
```

## Setup & Running the Project

### 1. Install Requirements
Open your terminal/command prompt and run:
```bash
pip install -r requirements.txt
```

*(Note: The code requires downloading the `nltk` stopwords, which it performs automatically during runtime.)*

### 2. Run the Streamlit User Interface
Launch the interactive web application by running:
```bash
streamlit run app.py
```
This will open up a local server on your browser where you can paste Job Descriptions and rank the candidates.

### 3. Open the Jupyter Notebook
If you want to view the step-by-step logic, launch Jupyter Notebook:
```bash
jupyter notebook
```
Navigate to `notebook/resume_screening.ipynb` and run the cells.
