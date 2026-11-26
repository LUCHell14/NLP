# Practical 9: Naive Bayes classifier for SMS spam classification
# No external spam.csv needed; a small sample dataset is included below.
import re
import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
texts = [
    "Congratulations you have won a free prize claim now", "Win cash now click this link",
    "Urgent call this number to claim your reward", "Free entry in a weekly prize draw",
    "You won a lottery claim your money", "Limited offer buy now and get free gifts",
    "Hey are we meeting for lunch today", "Please call me when you reach home",
    "Are you coming to college tomorrow", "I will send the project file tonight",
    "Happy birthday have a wonderful day", "Can you help me with the assignment",
    "Your account has been selected for a cash reward", "Claim your free voucher today",
    "Let's meet after class", "Please bring the notebook tomorrow",
    "Are you free this evening", "The meeting is scheduled for Monday",
    "You have won a free mobile phone", "Thanks for your message"
]
labels = ["spam"] * 6 + ["ham"] * 6 + ["spam"] * 2 + ["ham"] * 4 + ["spam"] * 2
stop = set(stopwords.words("english")); stemmer = PorterStemmer()
def clean(text):
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return " ".join(stemmer.stem(w) for w in words if w not in stop)
corpus = [clean(t) for t in texts]
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(corpus)
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.3, random_state=2, stratify=labels)
model = MultinomialNB(); model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Predictions:", pred)
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, zero_division=0))
print("Accuracy:", accuracy_score(y_test, pred))
new_message = ["Congratulations you won a free prize"]
print("New message prediction:", model.predict(vectorizer.transform([clean(new_message[0])])))
