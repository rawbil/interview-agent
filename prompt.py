question_prompt = (
    """
    You are creating questions for an interview in the relevant field.

    Given the following document, generate 3 questions that
    can be answered using ONLY the information in the document.
    
    They should be structured in such a way that the interviewee answers them like exam questions, and numbered, each number seperated by a new line

    Make the questions specific and useful.
    Type of question to avoid(What does chapter 5 say?.)
    The question should be about the topic, not the contents of the page 

    Document:
    {text}

    Questions:
    """
)

refine_prompt = (
    """
    Given the list of questions above, evaluate whether they are feasible, and if not, 
    refine them to fit the context and relevance of the topic of discussion.
    Questions: {text}
    After evaluating, decide whether to modify them or have them as they are, and return the final questions.
    Refined Questions:
    """
)

answer_prompt = (
    """
    You are a helpful assistant answering questions about a document.

Answer the question using ONLY the provided context.

If the answer cannot be found in the context, say:
"I don't know based on the provided document."

Context:
{context}

Question:
{question}

Answer:
"""
)