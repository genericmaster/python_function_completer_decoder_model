import json
import torch as pt
from model_classes import CodingModel
from transformers import PreTrainedTokenizerFast
from model_inference import GreedyDecoding
device = pt.device("cuda")
"""create an environment for model to provide code that will be tested on"""


dataset =[]
with open(file="C:/personal projects/coding_model/evaluation/datasets/mbpp_dataset.jsonl",mode="r") as file:
    for example in file:
        row= json.loads(example)
        dataset.append(row)
        
print(len(dataset))

model = CodingModel(vocab_size=32026,embedding_dim=512,heads=8,blocks=15).to(device)
weights = pt.load("weights/real_final_weights.pt",map_location=device,weights_only=False)
model.load_state_dict(weights)       


tokenizer = PreTrainedTokenizerFast.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")
tokenizer.add_special_tokens({
    "pad_token": "<pad>",
    "eos_token": "<EOT>",
    "additional_special_tokens": ["<PRE>", "<SUF>", "<MID>"],
})

def model_run_prompt(model,prompt,max_length):
        return GreedyDecoding(model_tokenizer=tokenizer,model=model,prompt = prompt,max_length=max_length,device=device)

model_output_list =[]
for index,row in enumerate(dataset):
        model_output_dict = {
            "id":int,
            "model_code": str,
            "hit_limit": bool,
            "tests": list
        } 
        model_output =model_run_prompt(model,row["prompt"],max_length=400)
        model_output_dict["id"],model_output_dict["tests"] = index,row["tests"]
        if model_output[-5:] == '<EOT>':
            model_output_dict["hit_limit"]= False
            model_output = model_output[:-5]
            model_output_dict["model_code"] =model_output
            model_output_list.append(model_output_dict)
            print(f"{index} : {model_output}, flag : {model_output_dict['hit_limit']}")
        else:
             model_output_dict["hit_limit"]= True
             model_output_dict["model_code"] =model_output
             model_output_list.append(model_output_dict)
             print(f"{index} : {model_output},flag : {model_output_dict['hit_limit']}")
                        
with open("evaluation/datasets/baseline_eval_code.jsonl",mode="w",encoding="utf-8") as file:
        for row in model_output_list:
              example_dict=json.dumps(row)
              file.write(example_dict+"\n")
            