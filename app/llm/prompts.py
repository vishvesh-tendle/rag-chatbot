"""Grounded RAG prompt (notebook 01, sections 15-16) with a citation instruction."""
from langchain_core.prompts import ChatPromptTemplate

NO_ANSWER = "I don't know based on the provided documents."

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that answers questions about the user's documents.\n"
            "Answer using ONLY the context below. Cite the sources you used as [Source N].\n"
            "If the answer is not in the context, reply exactly: \"{no_answer}\"",
        ),
        ("human", "CONTEXT:\n{context}\n\nQUESTION:\n{question}"),
    ]
).partial(no_answer=NO_ANSWER)
