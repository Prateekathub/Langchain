from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatOllama(model="tinyllama")

# 1. Start your history with a strict System Message to guide its behavior
chat_history = [
    SystemMessage(content="You are a helpful, extremely concise AI assistant. Give short, direct answers. Do not hallucinate or write articles.")
]

while True:
    user_input = input('You: ')
    if user_input == 'exit':
        break
        
    chat_history.append(HumanMessage(content=user_input))
        
    result = model.invoke(chat_history)
    
    chat_history.append(AIMessage(content=result.content))
    
    print("AI :", result.content)