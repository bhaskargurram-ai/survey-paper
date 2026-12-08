"""Prompts for the prompted baselines (closed-book, single-shot RAG, IRCoT, FLARE, gates).

All baselines run on instruction-tuned readers through the model's chat template.
Short-answer style matches the FlashRAG convention so EM is meaningful.
"""

SYSTEM = "You are a helpful assistant that answers questions concisely."

ABSTAIN_HINT = (" If the question cannot be answered (for example it has a false premise, is "
                "ambiguous, or the answer is unknown), answer exactly: I don't know.")


def closed_book(q: str, abstain: bool = False) -> str:
    return (f"Answer the question with a short answer of a few words. Do not explain."
            f"{ABSTAIN_HINT if abstain else ''}\nQuestion: {q}")


def rag(q: str, docs_str: str, abstain: bool = False) -> str:
    return (f"Answer the question with a short answer of a few words, using the documents if they "
            f"are helpful. Do not explain.{ABSTAIN_HINT if abstain else ''}\n\nDocuments:\n{docs_str}\n\n"
            f"Question: {q}")


def verbalized_confidence(q: str, a: str) -> str:
    return (f"Question: {q}\nProposed answer: {a}\n\nHow likely is it that the proposed answer is "
            f"correct? Reply with only a number between 0 and 100.")


def self_ask_need(q: str) -> str:
    """SKR-style direct question: do you need external knowledge?"""
    return (f"Question: {q}\n\nDo you need to look up external information (for example a search "
            f"engine) to answer this question correctly? Reply with only Yes or No.")


def ircot(q: str, docs_str: str, cot_so_far: str) -> str:
    return (f"Answer the question by reasoning step by step, one sentence at a time, using the "
            f"documents. When you know the answer, write a final sentence of the form "
            f"'So the answer is: <short answer>.'\n\nDocuments:\n{docs_str or '(none yet)'}\n\n"
            f"Question: {q}\nReasoning so far: {cot_so_far or '(none)'}\nNext sentence:")


def cot_answer(q: str, docs_str: str, cot_so_far: str) -> str:
    """Used by FLARE/DRAGIN: continue an answer-with-reasoning, sentence by sentence."""
    body = f"Documents:\n{docs_str}\n\n" if docs_str else ""
    return (f"{body}Answer the question. Reason briefly, then finish with 'So the answer is: "
            f"<short answer>.'\nQuestion: {q}\nAnswer so far: {cot_so_far or '(start)'}\n"
            f"Continue with the next sentence only:")


FORCE_ANSWER = "Based on the information above, give your final short answer now."
