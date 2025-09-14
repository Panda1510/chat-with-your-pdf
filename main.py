

from dotenv import load_dotenv
load_dotenv()
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter

from langchain_pinecone import PineconeEmbeddings

from langchain_community.vectorstores import FAISS

# For RAG implementation
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain import hub


def main():
    file_path = Path(__file__).parent / "ReAct-paper.pdf"
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=30, separator="\n")
    docs = text_splitter.split_documents(documents)
    print(f"Number of documents: {len(docs)}")

    embeddings = PineconeEmbeddings(model="llama-text-embed-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local("faiss_index_react")

    new_vectorstore = FAISS.load_local(
        "faiss_index_react", embeddings, allow_dangerous_deserialization=True # Allowing dangerous deserialization is not recommended for production use
    )

    llm = ChatOllama(model="mistral:7b")

    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
    # To get the relevant documents from the vectorstore
    retrieval_chain = create_retrieval_chain(
        retriever=new_vectorstore.as_retriever(), combine_docs_chain=combine_docs_chain
    )

    result = retrieval_chain.invoke({"input": "Give Me the Gist of ReAct in 3 Sentences"})
    print("Answer: ", result["answer"])

if __name__ == "__main__":
    main()

