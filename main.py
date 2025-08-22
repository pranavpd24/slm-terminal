from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import get_peft_model, LoraConfig, TaskType


dataset = load_dataset('json', data_files='training_commands.jsonl')

def format_examples(example):
    return {'text':f"Instruction: {example['instruction']}\nResponse: {example['response']}"}

dataset = dataset.map(format_examples)

# print(dataset)



model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)


lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r = 8,
    lora_alpha=32,
    lora_dropout=0.1
)
model = get_peft_model(model, lora_config)


def tokenize(batch):
    return tokenizer(batch["text"],truncation = True, padding = "max_length", max_length = 128)

tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])


data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir="./slm-terminal",
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    save_steps=500,
    save_total_limit=2,
    logging_steps=50,
    learning_rate=5e-5,
    fp16=True
)


trainer = Trainer(
    model= model,
    args = training_args,
    data_collator=data_collator,
    train_dataset= tokenized_dataset["train"]
)


trainer.train()

trainer.save_model("./slm-terminal")
tokenizer.save_pretrained("./slm-terminal")

