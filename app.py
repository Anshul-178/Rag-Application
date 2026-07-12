import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
import tempfile
import time
load_dotenv()
st.title("RAG-Powered PDF Assistant")
pdf=st.file_uploader("uplad your pdf",type=["pdf"])
if pdf is not None and st.button("Process pdf"):
    with st.spinner("Pdf uploading....."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf.getbuffer())
            pdf_path = tmp_file.name
        loader=PyPDFLoader(pdf_path)
        docs=loader.load()
        splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        chunks=splitter.split_documents(documents=docs)
        embeddings=HuggingFaceEmbeddings(model="BAAI/bge-small-en-v1.5")
        vectordatabase =Chroma.from_documents(documents=chunks,
        embedding=embeddings,
        persist_directory="chroma-db")
        st.session_state.vectordatabase=vectordatabase
    st.success("Pdf process succesfully")


if "vectordatabase"  in st.session_state:
        
        model=ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite",temperature=0.2)
        template=ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert PDF question-answering assistant.

        Your role:
        - Answer questions only from the provided PDF context.
        - Do not use outside knowledge.
        - Answer directly without introductory phrases such as:
          "Based on the provided context",
          "According to the document",
          "From the given text",
          or similar expressions.
        - If the answer is not present in the context, reply:
          "The provided PDF does not contain enough information to answer this question."
        - Keep your answers clear, accurate, and well-structured.
        - If possible, summarize the relevant information before giving the final answer.
        """
    ),
    (
        "human",
        """
        Context:
        {context}

        Question:
        {question}
        """
    )
])
        vectordatabase=st.session_state.vectordatabase
        retriever=vectordatabase.as_retriever(search_type="mmr",
                                   search_kwargs={"k": 5,
                                                  "fetch_k":10,
                                                  "lambda_mult":0.5
                                                  }
                                   )
        st.divider()
        query=st.text_input("Ask your Question :")
        if st.button("Submit"):
                if query:
                    with st.spinner("Generating answer...."):
                        document=retriever.invoke(query)
                        context="\n\n".join([doc.page_content for doc in document])
                        final_prompt=template.invoke({
                        "context":context,
                        "question":query
                        })
                        response=model.invoke(final_prompt)
                        st.write(response.content[0]["text"])
                else:
                    st.write("First enter your question")



    