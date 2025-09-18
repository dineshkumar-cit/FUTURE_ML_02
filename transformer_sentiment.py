import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
import torch
import transformers
print(transformers.__version__)


# ======================
# 1. Load Your IMDB CSV
# ======================
df = pd.read_csv("IMDB Dataset.csv")

# Rename for Hugging Face format
df = df.rename(columns={"review": "text", "sentiment": "label"})

# Convert labels: positive → 1, negative → 0
df["label"] = df["label"].map({"positive": 1, "negative": 0})

# Split train/test
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# Create Hugging Face Dataset objects
train_dataset = Dataset.from_dict({"text": train_texts.tolist(), "label": train_labels.tolist()})
test_dataset = Dataset.from_dict({"text": test_texts.tolist(), "label": test_labels.tolist()})

# ======================
# 2. Tokenizer
# ======================
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=256)

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# Set format for PyTorch
train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

# ======================
# 3. Model
# ======================
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

# ======================
# 4. Training
# ======================
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch", # Changed from evaluation_strategy
    save_strategy="epoch",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    logging_dir="./logs",
    logging_steps=100,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset.shuffle(seed=42).select(range(5000)),  # use subset for speed
    eval_dataset=test_dataset.shuffle(seed=42).select(range(1000)),
    tokenizer=tokenizer
)

trainer.train()

# ======================
# 5. Evaluation
# ======================
results = trainer.evaluate()
print("✅ Evaluation Results:", results)

# ======================
# 6. Prediction Function
# ======================
def predict_sentiment(review_text):
    inputs = tokenizer(review_text, return_tensors="pt", padding=True, truncation=True, max_length=256)
    outputs = model(**inputs)
    prediction = torch.argmax(outputs.logits, dim=1).item()
    return "positive" if prediction == 1 else "negative"

# ======================
# 7. Test with New Review
# ======================
new_review = input("Enter your review: ")
print("🎯 Predicted Sentiment:", predict_sentiment(new_review))