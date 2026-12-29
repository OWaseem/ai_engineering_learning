from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

faq = [
    "How do I reset my password?",
    "What are your office opening hours?",
    "How can I get a copy of my invoice?",
    "Can I change the email address on my account?",
    "Do you offer a discount for annual plans?",
]
faq_vectors = model.encode(faq)
print("Each question became", faq_vectors.shape[1], "numbers")

query = "I forgot my login details"
scores = model.similarity(model.encode([query]), faq_vectors)[0]
for score, question in sorted(zip(scores.tolist(), faq), reverse=True):
    print(f"{score:.2f}  {question}")