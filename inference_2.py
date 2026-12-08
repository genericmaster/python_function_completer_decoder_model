
import torch as pt
device = pt.device('cuda')
from transformers import PreTrainedTokenizerFast
from model_classes import CodingModel
from model_classes import device
model = CodingModel(vocab_size=32026, embedding_dim=512, heads=8, blocks=15).to(device)

tokenizer = PreTrainedTokenizerFast.from_pretrained("deepseek-ai/deepseek-coder-1.3b-base")
tokenizer.add_special_tokens({
    "pad_token": "<pad>",
    "eos_token": "<EOT>",
    "additional_special_tokens": ["<PRE>", "<SUF>", "<MID>"],
})

def GreedyDecoding(model_tokenizer, model, prompt, max_length=300):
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
