from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
import re
import pandas as pd

df = pd.read_csv(r"C:\Users\HP\Downloads\archive\gpt_dataset.csv")

# print(df.head())
# print(df.shape)
# print(df.columns)

# print(df["Resume"][0])

skills = [
    "Python",
    "SQL",
    "Power BI",
    "Machine Learning",
    "Pandas",
    "NumPy",
    "Scikit-Learn",
    "TensorFlow",
    "PyTorch",
    "Django",
    "Flask",
    "FastAPI",
    "C++",
    "HTML",
    "CSS",
    "JavaScript"
]


def extract_skills(text):

    found_skills = []

    for skill in skills:

        if skill.lower() in text.lower():

            found_skills.append(skill)

    return found_skills


resume = df["Resume"][0]

# print(extract_skills(resume))

# for i in range(5):

#     print("Resume", i)

#     print(extract_skills(df["Resume"][i]))

#     print("-" * 50)

resume = df["Resume"][0]

# print(extract_skills(resume))

job_skills = [
    "Python",
    "SQL",
    "FastAPI",
    "Machine Learning"
]

resume_skills = extract_skills(df["Resume"][3])

matched = 0

for skill in job_skills:
    if skill in resume_skills:
        matched += 1

score = (matched / len(job_skills)) * 100

# print(score)


# -------------------------TEXT CLEANING------------------


def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    return text


resume = df["Resume"][0]

# print(clean_text(resume))


nltk.download('punkt')
nltk.download('punkt_tab')


text = clean_text(df["Resume"][0])

tokens = word_tokenize(text)

# print(tokens[:20])


nltk.download('stopwords')


stop_words = set(stopwords.words('english'))

filtered = []

for word in tokens:

    if word not in stop_words:

        filtered.append(word)

# print(filtered[:30])

# print(tokens[:20])

# print(filtered[:20])

# Resume
#  ↓
# Cleaning
#  ↓
# Tokenization
#  ↓
# Stop-word Removal        ------------------COMPLETED----------------


# -----------------------------------------------

# First TF-IDF Program


vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(df["Resume"])

# print(tfidf_matrix.shape)

# print(vectorizer.get_feature_names_out()[:50])

# ----------------------------BUILDING RESUME SCREEN ENGINE-------------------

job_description = """
Python Developer

Skills:
Python
SQL
FastAPI
Machine Learning
"""


all_documents = df["Resume"].tolist()

all_documents.append(job_description)

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(all_documents)


similarities = cosine_similarity(
    tfidf_matrix[-1],
    tfidf_matrix[:-1]
)

best_match_index = similarities.argmax()

print(best_match_index)

print(df["Category"][best_match_index])

print(similarities[0][best_match_index])
