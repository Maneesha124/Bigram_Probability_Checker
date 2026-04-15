# app.py
import streamlit as st
import math
from collections import Counter
import pandas as pd
import re

# Load dataset and preprocess
df = pd.read_csv('IMDB Dataset.csv')
all_reviews = df['review'].tolist()[:2000]

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = text.split()
    return ['<start>'] + tokens + ['<end>']

# Build counts
unigrams = Counter()
bigrams = Counter()
for review in all_reviews:
    tokens = preprocess(review)
    unigrams.update(tokens)
    bigrams.update([(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)])
V = len(unigrams)

# Bigram probability
def bigram_prob(w1, w2):
    return (bigrams[(w1, w2)] + 1) / (unigrams[w1] + V)

# Sentence probability
def sentence_prob(sentence):
    tokens = preprocess(sentence)
    log_prob = 0
    breakdown = []
    for i in range(len(tokens)-1):
        p = bigram_prob(tokens[i], tokens[i+1])
        log_prob += math.log(p)
        breakdown.append(f"P({tokens[i+1]}|{tokens[i]}) = {p:.6f}")
    return math.exp(log_prob), breakdown

# Streamlit UI
st.title("🎬 Bigram Sentence Probability Checker")
st.write("Enter a sentence and see how likely it is based on movie reviews corpus.")

sentence_input = st.text_input("Enter your sentence:")

if st.button("Check Probability"):
    prob, breakdown = sentence_prob(sentence_input)
    st.subheader("Probability of Sentence:")
    st.success(prob)
    st.subheader("Bigram Breakdown:")
    for b in breakdown:
        st.write(b)