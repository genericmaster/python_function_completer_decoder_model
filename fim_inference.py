import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file=r'tokenizer/code_fim_tokenizer.model')
from model_classes import CodingModel
from model_classes import device
import torch as pt
model = CodingModel(vocab_size=32000, embedding_dim=512, heads=8, blocks=15).to(device)


def FIMInference(sp, model, prefix, suffix, max_length, temperature, top_k= 40):
    model.eval()
    with pt.no_grad():
        prefix_tokens = [sp.piece_to_id('<PRE>')] + sp.encode(prefix)
        suffix_tokens = [sp.piece_to_id("<SUF>")] + sp.encode(suffix)
        decoder_input = prefix_tokens + suffix_tokens + [sp.piece_to_id('<MID>')]
        decoder_input = pt.tensor(decoder_input,dtype=pt.long, device=device).unsqueeze(0)
        EOT_ID = sp.piece_to_id('<EOT>')
        for i in range(max_length):
                logits=model.forward(decoder_input)
                logits =logits[:, -1, :]
                logits = logits/temperature
                # top-k: keep the k most likely tokens, mask the rest
                values, _ = pt.topk(logits, top_k)
                logits[logits < values[:, -1:]] = float('-inf')
                # sample instead of argmax
                probs = pt.softmax(logits, dim=-1)
                next_token = pt.multinomial(probs, num_samples=1)
                decoder_input = pt.cat([decoder_input,next_token],dim=1)
                if decoder_input.shape[1] > 2048:
                    decoder_input = decoder_input[:, -2048:]
                if next_token == EOT_ID:
         
                    break
                   
        prompt_length =len(prefix_tokens + suffix_tokens) + 1
        generated_tokens = decoder_input.squeeze(0).tolist()[prompt_length:]
        print(f'Generated length: {len(generated_tokens)} tokens')
        print(f'Hit max length: {len(generated_tokens) >= max_length}')
        print(f'EOT appeared: {5 in decoder_input.squeeze(0).tolist()}')
        if generated_tokens and generated_tokens[-1] == EOT_ID:
            generated_tokens = generated_tokens[:-1]
        response = sp.decode(generated_tokens)
        return response
       
weights = pt.load(r'C:\personal projects\coding_model\weights\ft_mode_2.pt', map_location=device, weights_only=False)
model.load_state_dict(weights)


prefix = '''def fibonna
'''
suffix = '''
    return out
'''

print(FIMInference(sp,model,prefix=prefix,suffix=suffix,max_length=100,temperature=1,top_k=1))
