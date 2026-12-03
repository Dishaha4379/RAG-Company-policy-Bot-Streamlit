
import ollama
import time


def generate_answer(question, retrieved_chunks):

    # Prepare document context
    context = "\n".join(
        chunk for chunk, score in retrieved_chunks
    )

    prompt = f"""
You are a company policy assistant.

Answer using ONLY the document context.
If information is unavailable, say so.
Keep your answer short and clear.

DOCUMENT:
{context}

QUESTION:
{question}

ANSWER:
"""

    print("\nSending request to Ollama...")

    start_time = time.time()

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.2,
            "num_predict": 80,
            "num_ctx": 1024
        },
        keep_alive="10m"
    )

    end_time = time.time()

    answer = response["message"]["content"]

    # Calculate performance
    total_time = end_time - start_time

    eval_count = response.get("eval_count", 0)
    eval_duration = response.get("eval_duration", 0)

    print("\n--- PERFORMANCE REPORT ---")
    print("Total Ollama time:", round(total_time, 2), "seconds")

    if eval_duration > 0:
        speed = eval_count / (eval_duration / 1_000_000_000)
        print("Generated tokens:", eval_count)
        print("Generation speed:", round(speed, 2), "tokens/second")

    print("--------------------------")

    return answer
