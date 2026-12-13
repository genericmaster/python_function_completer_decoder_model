from transformers import AutoModelForCausalLM,BitsAndBytesConfig
from transformers import AutoTokenizer
from datasets import load_dataset
import torch as pt

device = pt.device('cuda' if pt.cuda.is_available() else 'cpu')

#model
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=pt.bfloat16,  # or torch.float16 on older GPUs (e.g. T4/RTX 20xx)
    bnb_4bit_quant_type="nf4",
)


model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-3.5-mini-instruct", 
    device_map=device, 
    torch_dtype="auto", 
     quantization_config=bnb_config,
    trust_remote_code=False, 
)
tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-mini-instruct")

#dataset
code_parrot_ds = load_dataset("codeparrot/codeparrot-clean-train",split="train",streaming=True).shuffle(seed=42,buffer_size=1000)

dataset_list = []
counter=0
for row in  code_parrot_ds.take(100):
    if len(row["content"])<2048:
        dataset_list.append(row["content"])
    if counter==8:
        counter+=1
        break
    
    
#TOKENIZE DATASET
input_batch = tokenizer(dataset_list,padding=True,return_tensors="pt").to(model.device)
print(input_batch)
print(input_batch.input_ids)

with pt.no_grad():
        output = model(**input_batch)
        logits = output.logits
        print(logits)
        print(logits.shape)



