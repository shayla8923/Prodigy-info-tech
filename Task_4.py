import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import re

df = pd.read_csv("twitter_training.csv",header=None,names=["id", "topic", "sentiment", "text"])

df.dropna(inplace=True)
print(df.shape)
print(df['sentiment'].value_counts())

def clean(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|[^a-z\s]', '', text)
    return text.strip()

df['clean'] = df['text'].apply(clean)

counts = df['sentiment'].value_counts()
colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']

plt.figure(figsize=(6, 4))
plt.bar(counts.index, counts.values, color=colors)
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("sentiment_bar.png")
plt.show()

plt.figure(figsize=(5, 5))
plt.pie(counts.values, labels=counts.index,
        autopct='%1.1f%%', colors=colors)
plt.title("Sentiment Share")
plt.tight_layout()
plt.savefig("sentiment_pie.png")
plt.show()

stopwords = {'the','a','an','is','it','in','to','and',
             'i','my','for','of','this','was','are','be'}

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, sent in zip(axes, ['Positive', 'Negative', 'Neutral']):
    words = ' '.join(df[df['sentiment'] == sent]['clean']).split()
    words = [w for w in words if w not in stopwords and len(w) > 2]
    common = Counter(words).most_common(10)
    w, f = zip(*common)
    ax.barh(w, f, color=colors[['Positive','Negative','Neutral'].index(sent)])
    ax.set_title(f"{sent} — Top Words")
    ax.invert_yaxis()

plt.tight_layout()
plt.savefig("top_words.png")
plt.show()

df['length'] = df['clean'].apply(lambda x: len(x.split()))
avg = df.groupby('sentiment')['length'].mean()

plt.figure(figsize=(6, 4))
plt.bar(avg.index, avg.values, color=colors)
plt.title("Avg Tweet Length by Sentiment")
plt.ylabel("Word Count")
plt.tight_layout()
plt.savefig("tweet_length.png")
plt.show()