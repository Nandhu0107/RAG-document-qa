from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from dotenv import load_dotenv
import os
import re

def clean_response(text):
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = re.sub(r'[`#_~]', '', text)
    text = re.sub(r'^\s*[-•]\s*', '', text, flags=re.MULTILINE)
    return text.strip()

load_dotenv()

api_key = os.getenv('API_KEY')
os.environ["GROQ_API_KEY"] = api_key



document = """TechNova AI Solutions is a software development company established in Chennai in 2020. The company specializes in Artificial Intelligence, Machine Learning, Data Science, and Cloud Computing.

The company currently has 120 employees across four departments: Data Science, Software Development, Human Resources, and Cloud Engineering.

The Data Science department has 30 employees and is managed by Priya Sharma. This department works on predictive analytics, recommendation systems, customer behavior analysis, and machine learning applications.

The company launched a project called SmartSales in January 2025. The main objective of SmartSales is to predict future product sales using historical sales data. The project uses Python, Pandas, Scikit-learn, and PostgreSQL. Arun Kumar is the project leader, and the development team consists of six members. The model achieved 92% accuracy during internal testing.

Another project, HealthPredict, was launched in June 2025. It focuses on predicting diabetes risk using patient health records. The project uses Python, TensorFlow, NumPy, and MongoDB. Meena Raj leads this project with a team of four data scientists. The model achieved 88% accuracy during testing.

The company's annual employee training program started in 2023. Employees receive training in Python, SQL, Power BI, Deep Learning, and Generative AI. Each training program lasts for six weeks.

TechNova AI Solutions plans to expand its Data Science department by hiring 15 additional employees in 2027."""

print(len(document))
print(document[:200])

text_splitter = RecursiveCharacterTextSplitter(chunk_size = 600, chunk_overlap = 100, length_function = len, separators = ["\n\n","\n",". "," "])
chunks = text_splitter.split_text(document)

print(len(chunks))
for i,chunk in enumerate(chunks):
    print(f"\nChunk {i+1}:")
    print(chunk)


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma.from_texts(texts=chunks,embedding=embeddings,persist_directory="./chroma_db")

print(len(chunks))
print(len(embeddings.embed_query('text')))

query = "what are the departments?"
results = vectorstore.similarity_search(query,k=2)
print(query)
for i,doc in enumerate(results):
    print(f"Result{i+1}:")
    print(doc.page_content)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)
qa_chain = RetrievalQA.from_chain_type(llm=llm,chain_type="stuff",retriever=vectorstore.as_retriever())

questions=["Who manages the Data Science department at TechNova AI Solutions, and how many employees work in that department?",

"What is the SmartSales project designed to predict, which technologies does it use, and who leads the project?",

"What is the main objective of the HealthPredict project, and what accuracy did its model achieve during testing?"]

for question in questions:
    print(question)
    try:
        answer=qa_chain.invoke(question)
        print("Answer:", clean_response(answer["result"]))
    except Exception as e:
        print(str(e))

