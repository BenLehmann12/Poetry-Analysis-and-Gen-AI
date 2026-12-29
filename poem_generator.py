"""Fine-tune GPT-2 to write poems from tags. A GPU is strongly advised.
  pip install torch transformers accelerate pandas scikit-learn matplotlib vaderSentiment
  python poem_generator.py train PoetryFoundationData.csv
  python poem_generator.py write "Nature, Love" """
import sys
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                          DataCollatorForLanguageModeling)
from poetry_analysis import load

OUT = "poem_model"
PROMPT = "Tags: {}\nPoem:\n"

def train(path):
    tok = AutoTokenizer.from_pretrained("gpt2"); tok.pad_token = tok.eos_token
    df = load(path); df = df[df.tags.str.len() > 0].sample(frac=1, random_state=42)
    data = []
    for tags, poem in zip(df.tags, df.Poem):
        ids = tok(PROMPT.format(", ".join(tags)) + poem, truncation=True, max_length=511).input_ids
        data.append({"input_ids": ids + [tok.eos_token_id]})
    n = len(data) // 20
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    args = TrainingArguments(OUT, num_train_epochs=3, per_device_train_batch_size=8,
        learning_rate=5e-5, fp16=torch.cuda.is_available(), eval_strategy="epoch",
        save_strategy="no", report_to="none")
    t = Trainer(model=model, args=args, train_dataset=data[n:], eval_dataset=data[:n],
                data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    t.train(); t.save_model(OUT); tok.save_pretrained(OUT)

def write(tags):
    tok = AutoTokenizer.from_pretrained(OUT)
    model = AutoModelForCausalLM.from_pretrained(OUT).eval()
    x = tok(PROMPT.format(tags), return_tensors="pt")
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=200, do_sample=True, temperature=0.9, top_p=0.92,
                           no_repeat_ngram_size=3, pad_token_id=tok.eos_token_id)
    print(tok.decode(y[0, x.input_ids.shape[1]:], skip_special_tokens=True))

if __name__ == "__main__":
    {"train": train, "write": write}[sys.argv[1]](sys.argv[2])
