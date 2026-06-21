from langchain_google_genai import ChatGoogleGenerativeAI  
from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

result = llm.invoke("Who has the highest chess rating in the world?")

print(result.content)