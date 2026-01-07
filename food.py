import tkinter as tk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ----------------- Training Data -----------------
data = [
    ("pasta tomato cheese olive", "Italian"),
    ("pizza mozzarella basil olive", "Italian"),
    ("noodles soy sauce ginger garlic", "Chinese"),
    ("fried rice soy sauce egg peas", "Chinese"),
    ("paneer masala curry turmeric", "Indian"),
    ("biryani rice chicken spices", "Indian"),
    ("taco beans salsa cheese", "Mexican"),
    ("quesadilla tortilla cheese beans", "Mexican"),
    ("sushi rice fish seaweed", "Japanese"),
    ("ramen noodles miso egg", "Japanese")
]

X_texts = [x[0] for x in data]
y_labels = [x[1] for x in data]

# Convert text data into numeric form
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X_texts)

# Train a simple Naive Bayes classifier
model = MultinomialNB()
model.fit(X, y_labels)

# ----------------- Prediction Function -----------------
def recommend_cuisine():
    user_input = entry_ingredients.get()
    if not user_input.strip():
        result_label.config(text="⚠ Please enter some ingredients.", fg="red")
        return

    # Transform user input
    user_vector = vectorizer.transform([user_input])
    prediction = model.predict(user_vector)[0]

    # Show result inside GUI
    result_label.config(text=f"🍴 Suggested Cuisine: {prediction}", fg="darkgreen")

# ----------------- GUI -----------------
root = tk.Tk()
root.title("Cuisine Recommendation System")
root.geometry("550x350")
root.configure(bg="#f9f9f9")

# Heading
label_title = tk.Label(root, text="🍴 Cuisine Recommendation System 🍴", 
                       font=("Arial", 16, "bold"), bg="#f9f9f9", fg="darkblue")
label_title.pack(pady=15)

# Input label
label_ing = tk.Label(root, text="Enter ingredients you like:", 
                     font=("Arial", 12), bg="#f9f9f9")
label_ing.pack()

# Entry box
entry_ingredients = tk.Entry(root, width=50, font=("Arial", 12))
entry_ingredients.pack(pady=10)

# Predict button
btn = tk.Button(root, text="Recommend Cuisine", command=recommend_cuisine, 
                bg="green", fg="white", font=("Arial", 12, "bold"), relief="raised")
btn.pack(pady=10)

# Result label (to display prediction inside GUI)
result_label = tk.Label(root, text="", font=("Arial", 14, "bold"), bg="#f9f9f9")
result_label.pack(pady=20)

# Run the app
root.mainloop()