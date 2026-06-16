from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()

# Initialize your local TinyLlama model via Ollama
# Make sure Ollama is running in the background!
model = ChatOllama(model="tinyllama")

while True:
    user_input = input('You: ')
    
    if user_input == 'exit':
        break
        
    result = model.invoke(user_input)
    print("AI :", result.content)