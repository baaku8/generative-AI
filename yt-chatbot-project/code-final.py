from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text

video_id = "A0pu92-pYhE"
api = YouTubeTranscriptApi()
transcript_list = api.fetch(video_id, languages=["en"])
transcript = " ".join(chunk.text for chunk in transcript_list)
print("✓ Transcript loaded successfully.")

# 2. Text Splitter (Moved inside the try block to prevent NameErrors)
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])
print(f"✓ Created {len(chunks)} text chunks.")

# 3. Generating Embeddings & Vector Store
embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
vector_store = FAISS.from_documents(chunks, embeddings)
print("✓ Vector store indexed.")

# 4. Retriever Configuration
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

parser = StrOutputParser()

prompt = PromptTemplate(
        template="""
        You are a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the context is insufficient, just say you don't know.

        Context:
        {context}
        
        Question: {question}
        """,
        input_variables=['context', 'question']
    )

question = "What is JVM?"
retrieved_docs = retriever.invoke(question)
context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

parallel_chain= RunnableParallel({
  'context': retriever | RunnableLambda(format_docs),
  'question':RunnablePassthrough()
})

main_chain = parallel_chain | prompt | llm | parser

result=main_chain.invoke('Can you summarize the video')
print(result)