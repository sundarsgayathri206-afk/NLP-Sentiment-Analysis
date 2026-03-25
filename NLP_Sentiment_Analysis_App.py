import streamlit as st
import pickle
import re
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

# Load model
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)



# UI
st.set_page_config(page_title="Sentiment Analyzer",layout="wide")

st.title("💬 AI Echo - Sentiment Analyzer")
# -------------------------
# Prediction Section
# -------------------------
user_input = st.text_area("Enter your review")

if st.button("Predict Sentiment"):
    cleaned = clean_text(user_input)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]

    if prediction == "Positive":
       st.success(f"Predicted Sentiment: {prediction}")

    elif prediction == "Neutral":
       st.warning(f"Predicted Sentiment: {prediction}")

    else:  # Negative
       st.error(f"Predicted Sentiment: {prediction}")
    

import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# -------------------------
# Load Data
# -------------------------
df = pd.read_csv("chatgpt.csv")

df.columns = df.columns.str.strip()
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# -------------------------
# Create Sentiment Column
# -------------------------
def get_sentiment(rating):
    if rating <= 2:
        return "Negative"
    elif rating == 3:
        return "Neutral"
    else:
        return "Positive"

df['sentiment'] = df['rating'].apply(get_sentiment)

# Review length
df['review_length'] = df['review'].astype(str).apply(len)

# -------------------------
# Title
# -------------------------
st.title("📊 AI Echo - Sentiment Analysis Dashboard")

# -------------------------
# 1. Overall Sentiment
# -------------------------
st.header("1. Overall Sentiment Distribution")

sentiment_counts = df['sentiment'].value_counts()
st.bar_chart(sentiment_counts)

# -------------------------
# 2. Sentiment vs Rating
# -------------------------
st.header("2. Sentiment vs Rating")

ct = pd.crosstab(df['rating'], df['sentiment'])
st.dataframe(ct)
st.bar_chart(ct)

# -------------------------
# 3. WordCloud per Sentiment
# -------------------------
st.header("3. Keywords per Sentiment")

sentiment_choice = st.selectbox("Choose Sentiment", ["Positive", "Negative"])

text = " ".join(df[df['sentiment'] == sentiment_choice]['review'].astype(str))

wc = WordCloud(width=800, height=400).generate(text)

plt.imshow(wc)
plt.axis("off")
st.pyplot(plt)

# -------------------------
# 4. Sentiment Over Time
# -------------------------
st.header("4. Sentiment Trend Over Time")

df['month'] = df['date'].dt.to_period('M')
trend = df.groupby(['month', 'sentiment']).size().unstack().fillna(0)

st.line_chart(trend)

# -------------------------
# 5. Verified Users Sentiment
# -------------------------
st.header("5. Verified vs Non-Verified Sentiment")

verified_sent = pd.crosstab(df['verified_purchase'], df['sentiment'])
st.bar_chart(verified_sent)

# -------------------------
# 6. Review Length vs Sentiment
# -------------------------
st.header("6. Review Length vs Sentiment")

fig, ax = plt.subplots(figsize=(8,5))

sns.boxplot(x='sentiment', y='review_length', data=df, ax=ax)

st.pyplot(fig, clear_figure=True)

# -------------------------
# 7. Location vs Sentiment
# -------------------------
st.header("7. Sentiment by Location")

top_locations = df['location'].value_counts().head(10).index
loc_sent = df[df['location'].isin(top_locations)]

loc_group = pd.crosstab(loc_sent['location'], loc_sent['sentiment'])
st.bar_chart(loc_group)

# -------------------------
# 8. Platform vs Sentiment
# -------------------------
st.header("8. Platform Comparison")

platform_sent = pd.crosstab(df['platform'], df['sentiment'])
st.bar_chart(platform_sent)

# -------------------------
# 9. Version vs Sentiment
# -------------------------
st.header("9. Version Analysis")

version_sent = pd.crosstab(df['version'], df['sentiment'])
st.bar_chart(version_sent)

# -------------------------
# 10. Negative Feedback Themes
# -------------------------
st.header("10. Negative Feedback Themes")

neg_text = " ".join(df[df['sentiment'] == "Negative"]['review'].astype(str))

wc_neg = WordCloud(width=800, height=400).generate(neg_text)

plt.imshow(wc_neg)
plt.axis("off")
st.pyplot(plt)