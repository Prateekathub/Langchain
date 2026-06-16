import streamlit as st
from langchain_core.prompts import PromptTemplate
from huggingface_hub import InferenceClient

# Initialize local TinyLlama client
client = InferenceClient(base_url="http://localhost:11434/v1")

# User inputs from select boxes
paper_input = st.selectbox("Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"])

style_input = st.selectbox("Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"])

length_input = st.selectbox("Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"])

# template definition from the screenshot
template = PromptTemplate(
    input_variables=['paper_input', 'style_input', 'length_input'],
    template="""Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}"""
)

# fill the placeholders
prompt = template.invoke({
    'paper_input': paper_input,
    'style_input': style_input,
    'length_input': length_input
})

if st.button('Summarize'):
    # Extract the string content from the LangChain prompt object
    messages = [{"role": "user", "content": prompt.to_string()}]
    
    # Call local TinyLlama
    completion = client.chat.completions.create(
        model="tinyllama",
        messages=messages
    )
    
    st.write(completion.choices[0].message.content)