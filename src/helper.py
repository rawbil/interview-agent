from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import load_summarize_chain
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import os, getpass
from .prompt_strings import QUESTION_PROMPT, REFINE_PROMPT, ANSWER_PROMPT

load_dotenv()

if "GROQ_API_KEY" not in os.environ:
    os.environ["GROQ_API_KEY"] = getpass.getpass("GROQ API key missing")
    
if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("GOOGLE API key missing")
    
groq_api_key = os.getenv("GROQ_API_KEY")
google_api_key = os.getenv("GOOGLE_API_KEY")



def file_processing(file_path):
    """Load the PDF document and create chunks"""
    # reader = PdfReader("data/Forex_Trading_For_Total_Beginners.pdf")
    reader = PdfReader(file_path)

    docs = [
        Document(
            page_content=page.extract_text(), 
            metadata={"page": i}
            )
        for i, page in enumerate(reader.pages[3:24])
        ]
    
    # Create a single document
    document = ""

    for doc in docs[2:]:
        document += doc.page_content
    
    final_doc = [Document(page_content=document)]
    
    # Split the document into chunks
    splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
    )
    chunks = splitter.split_documents(final_doc)
    
    return final_doc, chunks


def llm_pipeline(file_path):
    """Create LLM pipeline with the question and answer chains"""
    
    final_doc, chunks = file_processing(file_path)
    
    groq = ChatGroq(
     model="openai/gpt-oss-120b"
    )
    
    question_prompt = PromptTemplate.from_template(QUESTION_PROMPT)

    refine_prompt = PromptTemplate.from_template(REFINE_PROMPT)
    
    refine_chain = load_summarize_chain(
    llm=groq,
    chain_type="refine",
    verbose=False,
    question_prompt=question_prompt,
    refine_prompt=refine_prompt
    )

    questions = refine_chain.run(final_doc)
    
    quizes = questions.split("\n\n")
    
    # Vector Embeddings
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    embedding = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview"
    )
    
    chroma_store = Chroma.from_documents(documents=chunks, embedding=embedding)
    chroma_retriever = chroma_store.as_retriever()
    
    answer_prompt = PromptTemplate.from_template(
       answer_prompt
    )
    
    answer_chain = {"context": chroma_retriever, "question": RunnablePassthrough()} | ANSWER_PROMPT | groq
    
    return answer_chain, quizes 