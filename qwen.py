import lmstudio as lms

from datasets import load_dataset
from PIL import Image
import io

# This line will allow for loading the largest images in the dataset
Image.MAX_IMAGE_PIXELS = None

dataset = load_dataset("VLR-CVC/DocVQA-2026", split="val")
restrictions = '''
1. Source Adherence: Only provide answers found directly within the document. If the question is unanswerable given the provided image, the response must be exactly: "Unknown".
2. Multiple Answers (if there are): List multiple answers in their order of appearance, separated by a comma and a single space. Do not use the word "and". (Example: Answer A, Answer B)
3. Numbers & Units: Convert units to their standardized abbreviations (e.g., use kg instead of "kilograms", m instead of "meters"). Always place a single space between the number and the unit. (Example: 50 kg, 10 USD)
4. Percentages: Attach the % symbol directly to the number with no space. (Example: 50%)
5. Dates: Convert all dates to the standardized YYYY-MM-DD format. (Example: "Jan 1st 24" becomes 2024-01-01)
6. Decimals: Use a single period (.) as a decimal separator, never a comma. (Example: 3.14)
7. Thousands Separator: Do not use commas to separate large numbers. (Example: 1000, not 1,000)
8. No Filler Text: Output only the requested data. Do not frame your answer in full sentences (e.g., avoid "The answer is...").'''
model = lms.llm("qwen/qwen3-vl-8b")
judge_list = []

for sample in dataset:
    print("#" * 50)
    images = sample["document"]
    questions = sample["questions"]
    answers = sample["answers"]
    print(f"Number of pages: {len(images)}")

    image_handles = []
    for image in images:
        img_buffer = io.BytesIO()
        image.save(img_buffer, format='PNG')
        image_bytes = img_buffer.getvalue()
        image_handles.append(lms.prepare_image(image_bytes))

    for q, q_id, a in zip(questions['question'], questions['question_id'], answers['answer']):
        print("-" * 50)
        print(f"Question: {q}")
        print(f"Answer: {a}")
        chat = lms.Chat(restrictions)
        prompt = questions['question'][0]
        
        chat.add_user_message(prompt, images=image_handles)
        print("Generating......")
        try:
            result = model.respond(chat, config={
            "maxTokens": 32
            })
        except lms.LMStudioServerError as e:
            print(e)
            judge_list.append(False)
            continue
        print("\nModel Response:")
        print(result)
        print(f"\nSpeed: {result.stats.tokens_per_second:.4f} tokens/s")
        print(answers['answer'])
        judge_list.append(result == answers['answer'])
        print(f"Correct: {sum(judge_list)}/{len(judge_list)}, Accuracy: {sum(judge_list)/len(judge_list)}")