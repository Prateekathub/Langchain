from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser 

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

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result= chain.invoke({'topic':'black hole'})

print(result)
