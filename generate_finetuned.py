import time
from transformers import pipeline

generator = pipeline("text-generation", model="./finetuned-gpt2")

prompt = "Climate change is transforming the world by"

start = time.time()
output = generator(prompt, max_length=50)
end = time.time()

print(output[0]["generated_text"])
print("Time Taken:", round(end - start, 3), "seconds")
