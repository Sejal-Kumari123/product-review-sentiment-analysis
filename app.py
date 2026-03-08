import streamlit as st
import pickle

model = pickle.load(open('sentiment_model.pkl','rb'))
vectorizer = pickle.load(open('vectorizer.pkl','rb'))

st.title("Product Review Sentiment Analysis")

review = st.text_input("Enter product review")

if st.button("Predict"):

    review_vector = vectorizer.transform([review])

    prediction = model.predict(review_vector)

    if prediction[0] == 1:
        st.write("Sentiment: Positive")
    else:
        st.write("Sentiment: Negative")