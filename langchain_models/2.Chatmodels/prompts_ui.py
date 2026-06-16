import os
import streamlit as st
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# Keep your local model weights cleanly organized on your D drive cache
os.environ['HF_HOME'] = 'D:/huggingface_cache'

# Initialize the local TinyLlama model pipeline once
@st.cache_resource
def load_local_model():
    llm = HuggingFacePipeline.from_model_id(
        model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
        task='text-generation',
        pipeline_kwargs=dict(
            temperature=0.7,
            max_new_tokens=150,
            do_sample=True
        )
    )
    return ChatHuggingFace(llm=llm)

model = load_local_model()

# Streamlit UI Components (Matching your image configuration)
st.header('Research Tool')

user_input = st.text_input('Enter your prompt')

# Correcting the button syntax from the video snippet to execute code smoothly
if st.button('Submit'):
    if user_input.strip():
        with st.spinner('TinyLlama is thinking...'):
            # Invoke the local model using the user input string
            result = model.invoke(user_input)
            
            # Display the result to the UI surface
            st.write("### Response:")
            st.write(result.content)
    else:
        st.warning("Please enter a prompt before submitting!")