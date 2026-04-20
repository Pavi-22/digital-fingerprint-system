from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import numpy as np

# Step 1: Input texts
texts = [
    "bro I am so tired 😭",
    "bro I am literally exhausted 😭",
    "I am feeling very fatigued today"
]

# Step 2: Load semantic model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Step 3: Convert texts into embeddings (meaning-based fingerprints)
embeddings = model.encode(texts)

# Step 4: Compute similarity
similarity = cosine_similarity(embeddings)

print("\n🧬 Digital Fingerprint Analysis Results:\n")

# Step 5: Compare each pair
n = len(texts)
for i in range(n):
    for j in range(i+1, n):
        score = similarity[i][j]
        print(f"Text {i+1} & Text {j+1} → Similarity: {score:.2f}")

        if score > 0.75:
            print("✅ Likely SAME author\n")
        elif score > 0.5:
            print("🤔 Similar content (may or may not be same author)\n")
        else:
            print("❌ Different authors\n")

# 🧠 Step 6: Personality Detection
def detect_personality(text):
    text = text.lower()

    if "😭" in text or "!" in text:
        return "Emotional"
    elif "bro" in text or "lol" in text or "dude" in text:
        return "Casual"
    elif len(text.split()) > 8:
        return "Analytical/Formal"
    else:
        return "Neutral"

print("\n🧠 Personality Analysis:\n")

for i, text in enumerate(texts):
    personality = detect_personality(text)
    print(f"Text {i+1}: {personality}")

# 📊 Step 7: Visualization (Heatmap)
plt.imshow(similarity, cmap='viridis')

labels = [f"Text {i+1}" for i in range(len(texts))]
plt.xticks(range(len(texts)), labels)
plt.yticks(range(len(texts)), labels)

# Show values inside boxes
for i in range(len(texts)):
    for j in range(len(texts)):
        plt.text(j, i, f"{similarity[i][j]:.2f}",
                 ha="center", va="center", color="white")

plt.title("Similarity Heatmap (Digital Fingerprint)")
plt.colorbar()
plt.show()