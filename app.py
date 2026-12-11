
import streamlit as st
import joblib

# Load the trained ML model
model = joblib.load("sentiment_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis Tool",
    page_icon="😊",
    layout="centered"
)

# Application title
st.title("😊 Sentiment Analysis Tool")

st.write(
    "Analyze product reviews, restaurant reviews, "
    "and social media posts using Machine Learning."
)

# User input
review = st.text_area(
    "Enter your review:",
    placeholder="Example: The food was amazing!"
)

# Analyze button
if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:

        # Predict sentiment
        prediction = model.predict([review])[0]

        # Display result
        if prediction == "positive":
            st.success("Positive Sentiment 😊")

        elif prediction == "negative":
            st.error("Negative Sentiment 😞")

        else:
            st.info("Neutral Sentiment 😐")

        st.write("Your Review:", review)
