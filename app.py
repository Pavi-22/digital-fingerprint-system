import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# Load model once
model = SentenceTransformer('all-MiniLM-L6-v2')

# Personality detection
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

# UI Title
st.title("🧬 Digital Identity Fingerprint System")

st.write("Enter 3 texts to analyze writing style and similarity")

# Input boxes
text1 = st.text_area("Enter Text 1")
text2 = st.text_area("Enter Text 2")
text3 = st.text_area("Enter Text 3")

# Button
if st.button("Analyze"):

    texts = [text1, text2, text3]

    # Generate embeddings
    embeddings = model.encode(texts)

    # Similarity
    similarity = cosine_similarity(embeddings)

    st.subheader("🔍 Similarity Results")

    n = len(texts)
    for i in range(n):
        for j in range(i+1, n):
            score = similarity[i][j]
            st.write(f"Text {i+1} & Text {j+1} → {score:.2f}")

            if score > 0.75:
                st.success("Likely SAME author")
            elif score > 0.5:
                st.warning("Similar content (may differ)")
            else:
                st.error("Different authors")

    # Personality
    st.subheader("🧠 Personality Analysis")
    for i, text in enumerate(texts):
        st.write(f"Text {i+1}: {detect_personality(text)}")

    # Heatmap
    st.subheader("📊 Similarity Heatmap")

    fig, ax = plt.subplots()
    cax = ax.imshow(similarity)

    labels = ["Text 1", "Text 2", "Text 3"]
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{similarity[i][j]:.2f}",
                    ha="center", va="center", color="white")

    fig.colorbar(cax)
    st.pyplot(fig)