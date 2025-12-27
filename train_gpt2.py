from dataclasses import dataclass
import math
import torch
import torch.nn as nn
from torch.nn import functional as F




class CausalSelfAttention(nn.Module):
    def __init__(self,config):
        super().__init__()
        assert config.n_embed % config.n_head ==0
        self.n_head=config.n_head
        #key,query,value projections for all heads,but in a batch
        self.c_attn=nn.Linear(config.n_embed, 3 * config.n_embed)
        #output projection
        self.c_proj=nn.Linear(config.n_embed, config.n_embed)
        #regularization
        self.n_head=config.n_head
        self.n_embed=config.n_embed
        #not really a bias, but a mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("bias",torch.tril(torch.ones(config.block_size,config.block_size)).view(1,1,config.block_size,config.block_size))

    def forward(self,x):
        B,T,C=x.size() #batch size,sequence length,embedding dimensionality
        #calculate query,key,value matrices for all heads in batch and move head forward to be the batch dimension
        #nh is number of heads, hs is head size and C(number of channels)=nh*hs
        #e.g. for nh=6, hs=64,C=384
        qkv=self.c_attn(x) #(B,T,3*C)
        q,k,v=qkv.split(self.n_embed,dim=2) #split into q,k,v each of shape(B,T,C)
        k=k.view(B,T,self.n_head,C//self.n_head).transpose(1,2) #(B,nh,T,hs)
        q=q.view(B,T,self.n_head,C//self.n_head).transpose(1,2) #(B,nh,T,hs)
        v=v.view(B,T,self.n_head,C//self.n_head).transpose(1,2) #(B,nh,T,hs)
        #causal self-attention: (B,nh,T,hs) x (B,nh,hs,T) -> (B,nh,T,T)
        att=(q @ k.transpose(-2,-1)) * (1.0/math.sqrt(k.size(-1))) #scale dot-product
        att=att.masked_fill(self.bias[:,:,:T,:T]==0,float('-inf')) #apply the causal mask
        att=F.softmax(att,dim=-1) #softmax
        y=att @ v #(B,nh,T,T) x (B,nh,T,hs) -> (B,nh,T,hs)
        y=y.transpose(1,2).contiguous().view(B,T,C) # reassemble all head outputs side by side
        #output projection
        y=self.c_proj(y)
        return y
          

class MLP(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embed, 4 * config.n_embed)
        self.gelu=nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embed, config.n_embed)
    
    def forward(self,x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embed)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embed)
        self.mlp = MLP(config)

    def forward(self,x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x



@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 50257
    n_layer: int = 6
    n_head: int = 6
    n_embed: int = 384

class GPT(nn.Module):
    def __init__(self,config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte =  nn.Embedding(config.vocab_size, config.n_embed),
            wpe= nn.Embedding(config.block_size, config.n_embed),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embed),
        ))
        self.head = nn.Linear(config.n_embed, config.vocab_size)

    def forward(self,idx,target=None):
        #idx is shape of (B,T)
        B,T=idx.size()
        assert T<=self.config.block_size ,f"cannot forward sequence of length {T},block size of {self.config.block_size}"
        #forward the position and token embedding
        pos=torch.arange(0,T,dtype=torch.long,device=idx.device) #shape T
        pos_emb=self.transformer.wpe(pos) # shape (T,n_embed)
        tok_emb=self.transformer.wte(idx) # shape (B,T,n_embed)
        x=tok_emb+pos_emb
        #forward the blocks of the transformer
        for block in self.transformer.h:
            x=block(x)

        #forward the final layernorm and classifier
        x=self.transformer.ln_f(x)
        logits=self.head(x) #(B,T,vocab_size)
        loss=None
        if target is not None:
            loss=F.cross_entropy(logits.view(-1,logits.size(-1)),target.view(-1))
        return logits,loss


#---------------------------------------------------------------------------

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")

#get data batch
import tiktoken
enc=tiktoken.get_encoding('gpt2')
with open('input.txt','r') as f:
    text=f.read()
text=text[:1000]
tokens=enc.encode(text)
B,T=4,32
buf=torch.tensor(tokens[:B*T +1])
buf=buf.to(device)
x=buf[:-1].view(B,T)
y=buf[1:].view(B,T)

#get the logits
model=GPT(GPTConfig())
model.to(device)
# logits,loss=model(x,y)
optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
for i in range(50):
    optimizer.zero_grad()
    logits,loss=model(x,y)
    loss.backward()
    optimizer.step()
    print(f"step: {i}, loss: {loss.item()}")
# print(loss)





import sys; sys.exit(0)
num_return_sequence=5
max_length=30

model=GPT(GPTConfig())
model.eval()
model.to(device)

#prefix tokens
import tiktoken
enc=tiktoken.get_encoding('gpt2')
tokens=enc.encode("Hello, I'm  language model")
tokens=torch.tensor(tokens,dtype=torch.long)
tokens=tokens.unsqueeze(0).repeat(num_return_sequence,1)
x=tokens.to(device)


#generate, right now x is (B,T) where B=5,T=8
torch.manual_seed(42)
torch.cuda.manual_seed(42)
while x.size(1) < max_length :
    with torch.no_grad():
        logits=model(x)
        #keep only the last part
        logits=logits[:,-1,:]
        #do the softmax and find the probabilities
        probs=F.softmax(logits,dim=-1)
        #keep the top-k sampling and throw out the rest
        #topk_probs here becomes (5,50) topk_indices becomes (5,50)
        topk_probs,topk_indices=torch.topk(probs,50,dim=-1)
        #select a token from the topk probabilites
        ix=torch.multinomial(topk_probs,1) #(B,1)
        #gather the corresponding indices
        xcol=torch.gather(topk_indices,-1,ix) #(B,1)
        #append the sequence
        x=torch.cat((x,xcol),dim=1)

#print the generated text
for i in range(num_return_sequence):
    tokens=x[i,:max_length].tolist()
    decoded=enc.decode(tokens)
    print("> ",decoded)

