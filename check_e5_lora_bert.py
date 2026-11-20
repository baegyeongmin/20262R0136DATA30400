"""Exercise the real Transformers BERT API using synthetic inputs; no downloads/data."""
import hashlib
import json
import torch
from torch.nn import functional as F
from transformers import BertConfig,BertModel
import gpu_e5_query_lora as lora
import gpu_experiment as ge
ge.libs()

def frozen_sha(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if '.lora_' not in name:h.update(p.detach().numpy().tobytes())
    return h.hexdigest()

torch.set_num_threads(2);torch.manual_seed(42)
config=BertConfig(vocab_size=64,hidden_size=768,intermediate_size=1024,
                  num_hidden_layers=12,num_attention_heads=12,max_position_embeddings=16)
model=BertModel(config,add_pooling_layer=False).eval()
inputs={'input_ids':torch.randint(0,64,(2,8)),'attention_mask':torch.ones((2,8),dtype=torch.long)}
with torch.no_grad():baseline=ge.embed(model,inputs).clone()
assert lora.wrap_lora(model,lora.CONFIG)==24
assert len([p for p in model.parameters() if p.requires_grad])==48
model.eval()
with torch.no_grad():assert torch.equal(baseline,ge.embed(model,inputs))
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
model.enable_input_require_grads()
with torch.inference_mode():assert torch.allclose(baseline,ge.embed(model,inputs),atol=1e-7)
before=frozen_sha(model)
optimizer=torch.optim.AdamW(lora.lora_parameters(model),lr=1e-4,weight_decay=.01)
docs=F.normalize(torch.randn(20,768),dim=-1)
for _ in range(2):
    model.train();optimizer.zero_grad(set_to_none=True)
    q=ge.embed(model,inputs)
    loss=F.cross_entropy(q@docs.T/.03,torch.tensor([1,3]))
    loss.backward()
    assert sum(float(p.grad.abs().sum()) for p in lora.lora_parameters(model) if p.grad is not None)>0
    assert all(p.grad is None for n,p in model.named_parameters() if '.lora_' not in n)
    optimizer.step()
assert frozen_sha(model)==before
assert any(float(p.detach().abs().sum())>0 for n,p in model.named_parameters() if '.lora_b' in n)
model.eval()
with torch.inference_mode():assert not torch.equal(baseline,ge.embed(model,inputs))
print(json.dumps({'real_bert_lora_checks_passed':1,'lora_modules':24,'trainable_tensors':48,'frozen_weights_unchanged':1}))
