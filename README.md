## 📊 AI Echo: Sentiment Analysis of ChatGPT Reviews

🚀 Project Overview

**AI Echo** is an end-to-end Natural Language Processing (NLP) project that analyzes user reviews of a ChatGPT application and classifies them into **Positive, Neutral, or Negative sentiments**.

This project helps businesses understand customer feedback, improve product features, and make data-driven decisions using Machine Learning and interactive visualizations.

🎯 Objectives

* Perform sentiment analysis on user reviews
* Extract meaningful insights from customer feedback
* Build and evaluate machine learning models
* Develop an interactive dashboard for visualization and prediction


🧠 Key Features

* ✅ Text preprocessing (cleaning, tokenization, lemmatization)
* ✅ Sentiment classification using Machine Learning models
* ✅ Exploratory Data Analysis (EDA)
* ✅ WordCloud visualization for keyword extraction
* ✅ Interactive Streamlit dashboard
* ✅ Real-time sentiment prediction


📂 Dataset Description

The dataset contains user reviews with the following key features:

* 'review' → User feedback text
* 'rating' → Rating (1 to 5)
* 'date' → Review date
* 'location' → User location
* 'platform' → Web / Mobile
* `verified_purchase' → Yes / No
* 'version` → ChatGPT version
* 'helpful_votes' → Helpfulness score

⚙️ Tech Stack

🔹 Programming Language

 Python

🔹 Libraries

* Pandas
* NumPy
* NLTK
* Scikit-learn
* Matplotlib
* Seaborn
* WordCloud
* Streamlit


🔄 Project Workflow

 1. Data Preprocessing

* Removed special characters, stopwords, punctuation
* Tokenization and lemmatization
* Handled missing values
* Converted text to lowercase

 2. Sentiment Labeling

Ratings were mapped to sentiment:

* 1–2 → Negative
* 3 → Neutral
* 4–5 → Positive

 3. Feature Engineering

* TF-IDF Vectorization used to convert text into numerical features

 4. Model Building

* Logistic Regression
* Naive Bayes

 5. Model Evaluation

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix


 📊 Key Insights (EDA)

The dashboard answers important business questions:

1. Distribution of user ratings
2. Sentiment variation across ratings
3. Keywords in positive vs negative reviews
4. Sentiment trends over time
5. Verified vs non-verified user behavior
6. Review length vs sentiment
7. Regional sentiment differences
8. Platform-based sentiment analysis
9. Version-wise performance
10. Common negative feedback themes


 🖥️ Streamlit Dashboard

The project includes an interactive dashboard where users can:

* 📈 Explore sentiment trends and visualizations
* 🔍 Analyze user behavior
* 💬 Predict sentiment of custom input text


📈 Results

* Achieved high accuracy using Logistic Regression
* Identified key factors influencing user satisfaction
* Extracted actionable insights for product improvement


## 🧑‍💻 Author

**Kavipriya Sundaresan**
🔗 LinkedIn: https://www.linkedin.com/in/kavipriya-sundaresan-659a08190/

⭐ Acknowledgements

This project was developed as part of a Data Science learning initiative focusing on NLP and Machine Learning applications in customer analytics.

📌 Conclusion

This project demonstrates how NLP and Machine Learning can be leveraged to transform unstructured text data into meaningful business insights, enabling better decision-making and enhanced customer experience.


