import  torch as pt
def GreedyDecoding(model_tokenizer, model, prompt, max_length,device):
    model.eval()
    eot_id = model_tokenizer.convert_tokens_to_ids("<EOT>")
    with pt.no_grad():
        ids = model_tokenizer.encode(prompt, add_special_tokens=False)
        decoder_input = pt.tensor(ids, dtype=pt.long, device=device).unsqueeze(0)
        generated = []
        for _ in range(max_length):
            logits = model.forward(decoder_input)[:, -1, :]
            logits=logits
            next_token = pt.argmax(logits, dim=-1, keepdim=True)
            generated.append(next_token.item())
            decoder_input = pt.cat([decoder_input, next_token], dim=1)
            if decoder_input.shape[1] > 2048:
                decoder_input = decoder_input[:, -2048:]
            if next_token.item() == eot_id:
               break
           
        full = ids+generated
    return model_tokenizer.decode(full)
    
def Greedydecoding(model_tokenizer, model, prompt, max_length,device):
    ids = prompt[0].tolist()
    model.eval()
    eot_id = model_tokenizer.convert_tokens_to_ids("<EOT>")
    with pt.no_grad():
        
        generated = []
        for _ in range(max_length):
            logits = model.forward(prompt)[:, -1, :]
            logits=logits
            next_token = pt.argmax(logits, dim=-1, keepdim=True)
            generated.append(next_token.item())
            prompt = pt.cat([prompt, next_token], dim=1)
            if next_token.item() == eot_id:
               break
           
        full = ids+generated
    return model_tokenizer.decode(full)