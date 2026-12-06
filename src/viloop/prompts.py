"""Prompts shared by evaluation and training, so a fine-tuned model is trained on exactly what it is tested with."""

SHORT_ANSWER_SYSTEM = "Answer the following question based solely on the image content concisely with a single term."
OPENVIVQA_SYSTEM = "Answer the question about the image with a short Vietnamese phrase or sentence."

# bench -> (system prompt, user template); {q} = question, {q_strip} = stripped question. Images come first.
PROMPTS = {
    "infographic_single": (SHORT_ANSWER_SYSTEM, "Question: {q}\nAnswer:"),
    "infographic_multi": (SHORT_ANSWER_SYSTEM, "Question: {q_strip}"),
    "vitextvqa": (SHORT_ANSWER_SYSTEM, "Question: {q}\nAnswer:"),
    "openvivqa": (OPENVIVQA_SYSTEM, "Question: {q}\nAnswer:"),
}


def format_prompt(bench, question):
    system, template = PROMPTS[bench]
    return system, template.format(q=question, q_strip=question.strip())
