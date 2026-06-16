from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(  # <-- Fixed: Removed the accidental extra space and "("
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task='text-generation',  # <-- Fixed: Added missing comma at the end of this line
    
    pipeline_kwargs={
        "temperature": 1.7,
        "do_sample": True,
        "max_new_tokens": 128
    }
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of France?")

print(result.content)