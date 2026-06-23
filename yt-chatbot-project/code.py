
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

video_id = "A0pu92-pYhE"

try:
    # 1. Document Loader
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

    # 5. Prompt Construction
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

    final_prompt = prompt.invoke({"context": context_text, "question": question})

    # 6. Chat Model Initialization (Using modern Gemini interface)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    # 7. Invoking Model and safely printing .content
    answer = llm.invoke(final_prompt)
    print("\n--- AI Answer ---")
    print(answer.content)

except TranscriptsDisabled:
    print("Error: No captions available for this video.")
except Exception as e:
    print(f"An unexpected error occurred during processing: {e}")