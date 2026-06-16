from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


prompt = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)

model = ChatOllama(
    model="llama3.2:1b",
    temperature=0.3
)

parser = StrOutputParser()


chain = prompt | model | parser


result = chain.invoke({'topic': 'cricket'})

print(result)

chain.get_graph().print_ascii()