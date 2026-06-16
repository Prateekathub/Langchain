from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv  # Optional now, but fine to keep

load_dotenv()

# Load a local embedding model from Hugging Face
# 'all-MiniLM-L6-v2' is the industry standard for fast, local text embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Test the embedding model with a query
text = "What is the capital of India?"
vector = embedding_model.embed_query(text)

# Print the result (a long list of numbers representing the text's meaning)
print(f"Embedding generated successfully!")
print(f"Vector length (dimensions): {len(vector)}")
print(f"First 5 numbers of the vector: {vector[:32]}")