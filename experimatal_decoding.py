import torch as pt
from transformers import PreTrainedTokenizerFast
from model_classes import CodingModel
from model_inference import Greedydecoding


#TODO : DECODE INPUT  PROMPT✅
#TODO : MAKE IT A PYTORCH TENSOR✅
#TODO :  RUN FOWARD PASS AND CHECK IF LOGITS ✅
#TODO : ADD SOFTMAX✅
#TODO : DO LOOP FOR GREEDY DECODING✅
#TODO : DO CONDTIONAL LOGIC TO RETRIEVE CANDIDATE TOKENS✅

device = pt.device('cuda' if pt.cuda.is_available() else 'cpu' )
def adaptive_branching_decoding(tokenizer,model,prompt,threshold=0.1,branch_width=4,max_length=100):
    eot_id = pt.tensor(tokenizer.convert_tokens_to_ids('<EOT>'),dtype=pt.long,device=device)
    input_tokens = pt.tensor(tokenizer(prompt,add_special_tokens=False).input_ids,dtype=pt.long,device=device).unsqueeze(0)
    with pt.no_grad():
        result = token_candidates(tokenizer,model,input_tokens,eot_id,threshold,branch_width,max_length) 
        if isinstance(result,tuple):
            candidate_tokens,current_prompt = result
            for token in candidate_tokens:
                token_list=pt.tensor(token,device=device).reshape(-1,1)
                current_prompt_token = pt.cat([current_prompt,token_list],dim=1)
                print(Greedydecoding(tokenizer,model,current_prompt_token,max_length,device=device))
        else:
           return result
        
   
   
def token_candidates(tokenizer,model,input_tokens,eot_token,threshold,branch_width,max_length):
        generated_tokens =[]
        for _ in range(max_length):
            logits = model.forward(input_tokens)
            logits =logits[:, -1, :]
            prob_tokens= pt.softmax(logits,dim=-1)
            
            # compute difference between top_2 tokens
            top_2,__ = pt.topk(prob_tokens,k=2,dim=-1)
            token_difference = top_2[0,0] - top_2[0,1]
            
            if token_difference<threshold:
                top_k_tokens,token_indices = pt.topk(prob_tokens,k=branch_width,dim=-1)
                candidate_tokens=token_indices.squeeze(0).tolist()
                return candidate_tokens,input_tokens
            
            else:
                next_token = pt.argmax(logits,dim=-1,keepdim=True)
                generated_tokens.append(next_token.item())
                input_tokens = pt.cat([input_tokens,next_token],dim=1)

                if next_token.item() == eot_token:
                   break

        return tokenizer.decode(generated_tokens)

        
        

tokenizer = PreTrainedTokenizerFast.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")
tokenizer.add_special_tokens( 
    {"pad_token": "<pad>",
    "eos_token": "<EOT>",
    "additional_special_tokens": ["<PRE>", "<SUF>", "<MID>"],})

model = CodingModel(vocab_size=32026,embedding_dim=512,heads=8,blocks=15).to(device)
weights = pt.load('weights/real_final_weights.pt',weights_only=False,map_location=device)
model.load_state_dict(weights)
arithmetic_prompts = {
    "1_step": '''def double_price(price: float) -> float:
    """
    Double a price.

    Args:
        price: The original price.

    Returns:
        The doubled price, calculated as price * 2.
    """
''',
    "2_step": '''def price_with_fee(price: float, fee: float) -> float:
    """
    Calculate the price of two items plus a fixed fee.

    Args:
        price: The price of one item.
        fee: The fixed fee added to the order.

    Returns:
        The total, calculated as price * 2 + fee.
    """
''',
    "3_step": '''def discounted_total(price: float, quantity: int, discount: float) -> float:
    """
    Calculate an order total after a discount, split across two payments.

    Args:
        price: The price of one item.
        quantity: The number of items.
        discount: The amount taken off the order.

    Returns:
        The amount per payment, calculated as (price * quantity - discount) / 2.
    """
''',
    "4_step": '''def average_with_tax(a: float, b: float, c: float, tax: float) -> float:
    """
    Calculate the average of three prices, with tax added.

    Args:
        a: The first price.
        b: The second price.
        c: The third price.
        tax: The tax amount added to the average.

    Returns:
        The result, calculated as (a + b + c) / 3 + tax.
    """
''',
}

for name, prompt in arithmetic_prompts.items():
    print(f"===== {name} =====")
    print(adaptive_branching_decoding(tokenizer, model, prompt=prompt))