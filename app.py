import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

ps = PorterStemmer()
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')


def transform_text(text):
    # lower case
    text = text.lower()
    # Tokenization means convert the sentences in to list of words
    text = nltk.word_tokenize(text)
    # remove special character
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    # clone in "text" again
    text = y[:]
    y.clear()
    # Removing stopwords and pucnctuation
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
    # Stemming
    text = y[:]
    y.clear()
    for i in text:
        # to remove the verb form.
        y.append(ps.stem(i))

    return " ".join(y)

tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

st.title('Email/SMS Spam Classifier')
input_sms = st.text_area('Enter the Message')
if st.button('Predict'):

    #1. Preprocess
    transformed_sms= transform_text(input_sms)
    #2. Vectorize
    vector_input = tfidf.transform([transformed_sms])
    #3. Predict
    result = model.predict(vector_input)[0]
    #4. Display
    if result == 1:
        st.header('Spam')
    else:
        st.header('Not Spam')


