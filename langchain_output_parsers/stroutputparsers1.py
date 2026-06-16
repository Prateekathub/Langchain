from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

model = ChatOllama(
    model="llama3.2:1b",
    temperature=0.3
)

template1 = PromptTemplate(
    template='Write a detailed Report on {topic}',
    input_variables=['topic']
)

template2 = PromptTemplate(
    template='Write a 5 line summary on the following text.\n\n{text}',
    input_variables=['text']
)

print("1. Generating detailed report locally...")
prompt1 = template1.invoke({'topic': 'black hole'}) 
result = model.invoke(prompt1)

print("2. Report generated. Creating 5-line summary locally...\n")
prompt2 = template2.invoke({'text': result.content})
result1 = model.invoke(prompt2)

print("--- Final Summary Output ---")
print(result1.content)