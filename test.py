import requests
import time
start = time.time()
url = "http://146.185.79.148:11435/v1/completions"

payload = {
   "model": "RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic",                                                                                                                            
   "prompt":"Explain the differences between blue ocean strategy and traditional competitive strategy. Provide examples of companies that successfully created blue oceans and describe how they differentiated themselves from competition.",
    "max_tokens": 1024,   
    "temperature": 0.7
}

response = requests.post(url, json=payload)
data = response.json()

print(data)
# import requests
# from langchain.chat_models import ChatOllama
# 
# from langchain.schema import SystemMessage, HumanMessage
# base_url = "https://ailab.cic-swiss.ch"

# 
# chat = ChatOllama(model="qwen2.5:7b", temperature = 0.5, base_url = base_url)
# response = chat([
#             SystemMessage(content="""Respond the user question"""),

#             HumanMessage(content="Wie erstellt man eine Visitenkarte in InDesign??")
#         ])
# response = requests.post(
#     'https://ailab.cic-swiss.ch/api/generate',
#     json={"model": "llama3.3", "prompt": "What's the capital city of Sweden?"}
# )
end = time.time()
print("Time Taken ollama: ", end-start)
print(response.content)




# chat = ChatOllama(model="llama3.3", temperature = 0.5, base_url ="https://ailab.cic-swiss.ch")

   
# response = chat([
#     SystemMessage(content="Response the user query!!!"),
#     HumanMessage(content="Hi, how are you?")
# ])
# merged_answer = response.content



# print(merged_answer)