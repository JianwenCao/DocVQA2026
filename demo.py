from datasets import load_dataset
from PIL import Image

# This line will allow for loading the largest images in the dataset
Image.MAX_IMAGE_PIXELS = None

# 1. Load the dataset
dataset = load_dataset("VLR-CVC/DocVQA-2026", split="val")

# 2. Access a single sample (one document)
sample = dataset[0]

doc_id = sample["doc_id"]
category = sample["doc_category"]
print(f"Document ID: {doc_id} ({category})")

# 3. Access Images
# 'document' is a list of PIL Images (one for each page)
images = sample["document"]
print(f"Number of pages: {len(images)}")
images[0].show()  

# 4. Access Questions and Answers
questions = sample["questions"]
answers = sample["answers"]

# 5. Visualize Q&A pairs for a document
for q, q_id, a in zip(questions['question'], questions['question_id'], answers['answer']):
    print("-" * 50)
    print(f"Question ID: {q_id}")
    print(f"Question: {q}")
    print(f"Answer: {a}")
    print("-" * 50)