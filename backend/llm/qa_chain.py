from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

QA_PROMPT = ChatPromptTemplate.from_template("""Use ONLY the context below to answer the student's question.
If the answer is not in the context, say: "This is not covered in the course."

Context: {context}

Question: {question}

Answer:""")

def build_qa_chain(retriever):
    llm = ChatOllama(model="llama3", temperature=0)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | QA_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain
