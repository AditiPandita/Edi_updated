from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Detect if CPU or GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

def generate_answer(context, question):
    if not context or not context.strip():
        return "The uploaded PDFs do not contain enough information for this question."

    # Build prompt prepending the exact system prompt rules to the template, placing question first to avoid truncation
    prompt = f"""Question: {question}

Instructions:
You are an intelligent AI Teacher Assistant.
Answer questions conversationally and professionally using ONLY the provided PDF context.
IMPORTANT RULES:
- Never copy raw PDF text directly
- Never repeat information
- Never dump chunks
- Summarize and explain naturally
- Behave like ChatGPT
- Use concise educational language
- Use bullet points when helpful
- Keep answers clean and readable
- If context is insufficient, say:
  “The uploaded PDFs do not contain enough information for this question.”
Your goal is to TEACH, not dump text.

Context:
{context}
"""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    
    # Generate with greedy search, a repetition penalty, and ngram size limit to prevent loops
    outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=False,
        repetition_penalty=1.3,
        no_repeat_ngram_size=3
    )
    
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return answer

def generate_quiz(context, topic):
    prompt = f"""Generate 5 multiple choice questions about '{topic}' based on the context below.

Context:
{context}

Format:
Q1: [Question text]
Options:
A. [Option]
B. [Option]
C. [Option]
D. [Option]
Correct Answer: [Letter]
Explanation: [Explanation]
"""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    
    # Generate with stable parameters
    outputs = model.generate(
        **inputs,
        max_new_tokens=350,
        do_sample=False,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3
    )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)