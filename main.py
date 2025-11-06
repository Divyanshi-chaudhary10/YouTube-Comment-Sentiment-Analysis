import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
from flask import Flask, request, jsonify, render_template
import joblib
import base64
from io import BytesIO
import pickle
import requests
import webbrowser
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from typing import List, Dict
import threading
from flask_cors import CORS




app = Flask(__name__, static_folder='static')
CORS(app)


def get_video_id_from_url(url):
    # Regex to extract video ID from URL (handles different YouTube URL formats)
    match = re.search(r"(?:youtube\.com\/(?:[^\/\n\s]*\/\S*\/|\S*?[?&]v=)|youtu\.be\/)([a-zA-Z0-9_-]{11})", url)
    return match.group(1) if match else None



def get_comments(video_id: str, max_comments: int = 100) -> List[Dict[str, str]]:
    # Replace 'YOUR_API_KEY' with your actual YouTube Data API v3 key
    api_key = "AIzaSyDYcvXHmNaH8uUDN5sfIlQCMJ-oPz3Z2zA"
    youtube = build("youtube", "v3", developerKey=api_key)



    comments_data = []
    try:
        # Request for the first page of comments
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            textFormat="plainText"
        )

        # Retrieve comments until max_comments is reached or no more pages are left
        while request and len(comments_data) < max_comments:
            response = request.execute()

            for item in response["items"]:
                comment = item["snippet"]["topLevelComment"]["snippet"]
                comments_data.append({
                    "author": comment["authorDisplayName"],
                    "text": comment["textDisplay"],
                    "published_at": comment["publishedAt"],
                    "like_count": comment["likeCount"]
                })

                # Stop if max_comments limit is reached
                if len(comments_data) >= max_comments:
                    break

            # Check if there is a next page token, otherwise exit the loop
            if "nextPageToken" in response and len(comments_data) < max_comments:
                request = youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=100,
                    textFormat="plainText",
                    pageToken=response["nextPageToken"]
                )
            else:
                break
    except HttpError as e:
        print(f"An HTTP error occurred: {e}")

    return comments_data

# Download NLTK data
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

# Initialize stopwords and lemmatizer
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Function to clean text (HTML, special characters, etc.)
def clean_text(text):
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'<.*?>', '', text)  # Remove HTML tags like <br />
    text = re.sub(r'[^A-Za-z0-9\s]', '', text)  # Remove special characters
    text = text.lower()  # Convert to lowercase
    return text

# Function to tokenize and remove stopwords
def tokenize_and_remove_stopwords(text):
    tokens = nltk.word_tokenize(text)  # Tokenize text
    filtered_tokens = [word for word in tokens if word not in stop_words]  # Remove stopwords
    return ' '.join(filtered_tokens)

# Function to lemmatize text
def lemmatize_text(text):
    tokens = nltk.word_tokenize(text)
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return ' '.join(lemmatized_tokens)

def remove_short_words(text):
    # Split the text into words and filter out words with length < 4
    return ' '.join([word for word in text.split() if len(word) >= 4])

def get_cleaned_comments(file_path):
  data = pd.read_csv(file_path)
  if 'text' in data.columns:
      data['text'] = data['text'].astype(str).fillna('')

      # Apply preprocessing
      data['cleaned_text'] = data['text'].apply(clean_text)  # Clean text
      data['cleaned_text'] = data['cleaned_text'].apply(remove_short_words)
      data['tokenized_text'] = data['cleaned_text'].apply(tokenize_and_remove_stopwords)  # Remove stopwords
      data['lemmatized_text'] = data['tokenized_text'].apply(lemmatize_text)  # Lemmatize text

      all_words = ' '.join(word for word in data['lemmatized_text'])

      word_cloud(all_words)
      columns_to_drop = ['cleaned_text', 'tokenized_text', 'text']
      data.drop(columns=columns_to_drop, inplace=True)

      cleaned_comments = data['lemmatized_text']
      output_path = 'preprocessed.csv'
      data.to_csv(output_path, index=False)
      return output_path
  else:
    print("Error: The dataset does not contain a 'review' column. Please check your dataset.")



import matplotlib.pyplot as plt
from wordcloud import WordCloud

def word_cloud(all_words):
    # Create a word cloud object
    wordcloud = WordCloud(
        width=1000,
        height=600,
        background_color='white'
    ).generate(all_words)

    # Plot the word cloud
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.show()





import joblib

def analyze_comments_sentiment(output_path):

    with open(output_path, 'r') as file:
        comments = file.readlines()  # Read all lines
    # Remove trailing newlines or whitespaces
    comments = [comment.strip() for comment in comments]

    # Load the saved model and vectorizer
    tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')
    tfidf_svc = joblib.load('tfidf_svc_model.pkl')

    # Transform comments using the vectorizer
    transformed_comments = tfidf_vectorizer.transform(comments)

    # Get predictions from the model
    predictions = tfidf_svc.predict(transformed_comments)

    # Calculate sentiment counts
    sentiment_counts = {
        'positive': (predictions == 'positive').sum(),
        'negative': (predictions == 'negative').sum(),
        'neutral': (predictions == 'neutral').sum(),
    }

    # Extract sentiment counts for percentages
    positive = sentiment_counts['positive']
    negative = sentiment_counts['negative']
    neutral = sentiment_counts['neutral']

    # Sentiment analysis code: Calculate percentages
    total_comments = len(comments)
    positive_percent = (positive / total_comments) * 100
    negative_percent = (negative / total_comments) * 100
    neutral_percent = (neutral / total_comments) * 100

    # Return the sentiment percentages
    sentiment_percentages = {
        'Positive': positive_percent,
        'Negative': negative_percent,
        'Neutral': neutral_percent
    }

    # Return sentiment counts and percentages
    return  sentiment_percentages

import io
from io import BytesIO
import base64
def generate_sentiment_bar_chart(sentiment_percentages):
    # Creating bar chart data
    labels = ['Positive', 'Negative', 'Neutral']
    values = [sentiment_percentages['Positive'], sentiment_percentages['Negative'], sentiment_percentages['Neutral']]
    colors = ['#00FF00', '#FF0000', '#0000FF']

    # Generate bar chart
    fig, ax = plt.subplots()
    ax.bar(labels, values, color=colors, width=0.4)

    # Add text annotations above the bars
    for i, v in enumerate(values):
        ax.text(i, v + 2, f"{v:.2f}%", ha='center', fontsize=14)

    # Display custom message at the bottom based on sentiment percentages
    if sentiment_percentages['Positive'] > sentiment_percentages['Negative']:
        ax.text(0.5, -14, "Sentiment:Positive", ha='center', fontsize=16, color='green')
    elif sentiment_percentages['Positive'] < sentiment_percentages['Negative'] :
        ax.text(0.5, -14, "Sentiment:Negative", ha='center', fontsize=16, color='red')
    else:
        ax.text(0.5, -14, "Sentiment:Neutral", ha='center', fontsize=16, color='blue')

    # Set title and adjust axis properties
    ax.set_title('Sentiment Analysis', fontsize=18)
    ax.set_ylim(0, max(values) + 10)
    ax.tick_params(axis='both', labelsize=14)
    plt.tight_layout()

    # Save the chart to a BytesIO buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    img_data = base64.b64encode(buf.read()).decode('utf-8')  # Base64 encode the image
    buf.close()
    return img_data




@app.route('/')
def index():
    return render_template('tubesift.html')

@app.route('/analyze', methods=['POST'])
def analyze():

    try:
        data = request.get_json()
        print(f"Received data: {data}")

        youtube_url = data.get("youtube_url")
        if not youtube_url:
            return jsonify({"error": "YouTube URL is required"}), 400

        # Extract video ID from URL (backend handles this now)
        video_id = get_video_id_from_url(youtube_url)
        if not video_id:
            return jsonify({"error": "Invalid YouTube URL"}), 400
        # Get the review text from the POST request
        # Fetch comments
        comments_data = get_comments(video_id, max_comments=100)
        df=pd.DataFrame(comments_data)
        df.to_csv("youtube_comments.csv", index=False)
        file_path='youtube_comments.csv'

        output_path = get_cleaned_comments(file_path)

        # Perform sentiment analysis on comments
        sentiment_percentages = analyze_comments_sentiment(output_path)

        # Generate pie chart
        img_data = generate_sentiment_bar_chart( sentiment_percentages)



        # Construct response
        response = {
            'sentiment_image': img_data,
            'accuracy': 87
        }
        return jsonify(response)



    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({'error': str(e)}), 500

def open_browser():
    webbrowser.open('http://127.0.0.1:5000/')


if __name__ == '__main__':
    if not app.debug or not app.use_reloader:
        threading.Timer(1, open_browser).start()

    app.run(debug=True, use_reloader=False)














"""
import seaborn as sns
X=data['lemmatized_review']
y=data['sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=53)

#creating a SVM model
from sklearn import svm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score


tfidf_vectorizer = TfidfVectorizer(max_features=5000)
tfidf_train = tfidf_vectorizer.fit_transform(X_train)
tfidf_test = tfidf_vectorizer.transform(X_test)

#Training the SVM model using TF_IDF

tfidf_svc = svm.SVC(kernel='linear',C=1)
tfidf_svc.fit(tfidf_train , y_train)

#Making predections and evaluating accuracy
#
tfidf_svc_pred = tfidf_svc.predict(tfidf_test)
tfidf_svc_score = accuracy_score( y_test ,tfidf_svc_pred )
print("LinearSVC Score (for tfidf): %0.3f" % tfidf_svc_score)

import joblib

# Save the trained TF-IDF vectorizer and SVC model
joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.pkl')  # Save the TF-IDF vectorizer
joblib.dump(tfidf_svc, 'tfidf_svc_model.pkl')  # Save the SVC model

print("Model and vectorizer saved successfully.")

print(y_train.value_counts())

import numpy as np

# Assuming tfidf_svc_pred is already predicted from the model
tfidf_pred = tfidf_vectorizer.transform(data['lemmatized_review'])
tfidf_svc_pred = tfidf_svc.predict(tfidf_pred)

print(tfidf_svc_pred[:10])

# Strip any leading/trailing spaces from the predictions
tfidf_svc_pred = np.array([sentiment.strip() for sentiment in tfidf_svc_pred])

# Sentiment Count Calculation
result_dict = {
    'neutral': (tfidf_svc_pred == 'neutral').sum(),
    'positive': (tfidf_svc_pred == 'positive').sum(),
    'negative': (tfidf_svc_pred == 'negative').sum()
}

result_list = [[k, v] for k, v in result_dict.items()]
print("Sentiment Counts:", result_list)

# Extract the sentiment counts from result_dict
positive = result_dict['positive']
negative = result_dict['negative']
neutral = result_dict['neutral']

# Sentiment analysis code
total_comments = len(data)
positive_percent = (positive / total_comments) * 100
negative_percent = (negative / total_comments) * 100
neutral_percent = (neutral / total_comments) * 100

# Print sentiment percentages with their names
sentiment_percentages = {
    'Positive': positive_percent,
    'Negative': negative_percent,
    'Neutral': neutral_percent
}

# Print each sentiment with its percentage
for sentiment, percentage in sentiment_percentages.items():
    print(f"{sentiment} Sentiment: {percentage:.2f}%")

# creating bar chart data
labels = ['Positive', 'Negative', 'Neutral']
values = [positive_percent, negative_percent, neutral_percent]
colors = ['#00FF00', '#FF0000', '#0000FF']

# Print the bar chart data
print("Bar chart data:", values)
"""