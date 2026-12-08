import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file='tokenizer/code_fim_tokenizer.model')
from model_classes import CodingModel
from model_classes import device
import torch as pt
model = CodingModel(vocab_size=32000, embedding_dim=512, heads=8, blocks=15).to(device)

def GreedyDecoding(sp,model,prompt,max_length=50):
    model.eval()
    with pt.no_grad():
        decoder_input = sp.encode(prompt)
        decoder_input = pt.tensor(decoder_input, dtype=pt.long, device=device).unsqueeze(0)
        endofcode_id = sp.piece_to_id('<EOT>')
        for _ in range(max_length):
            logits=model.forward(decoder_input)
            logits =logits[:, -1, :]
            logits = logits
            values, _ = pt.topk(logits, 1)
            logits[logits < values[:, -1:]] = float('-inf')
            probs = pt.softmax(logits, dim=-1)
            next_token = pt.multinomial(probs, num_samples=1)
            decoder_input = pt.cat([decoder_input,next_token],dim=1)
            if decoder_input.shape[1] > 2048:
                decoder_input = decoder_input[:, -2048:]
            if next_token == endofcode_id:
                break
        prompt_length = len(sp.encode(prompt))
        generated_tokens = decoder_input.squeeze(0).tolist()[prompt_length:]
        response = sp.decode(generated_tokens)
        return response
        


weights = pt.load(r'C:\personal projects\coding_model\weights\ft_mode_2.pt', map_location=device, weights_only=False)
model.load_state_dict(weights)
prompt='''def RMSE_loss(x,label):             
'''
print(GreedyDecoding(sp, model, prompt))