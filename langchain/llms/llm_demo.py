# from langchain.llms import OpenAI
from langchain_openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

llm=OpenAI(model='gpt-4o-mini')

result=llm.invoke("who is the highest rated chess player in the world")

print(result)


