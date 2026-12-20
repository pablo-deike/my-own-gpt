"""Generate text from a model saved by v3.py, without re-training.

usage: uv run python generate.py v3.pt [--tokens 500] [--seed 1337]

The model classes below are a copy of the ones in v3.py, with the
hyperparameters passed in from the checkpoint instead of read from globals.
Dropout is left out: it has no weights and is switched off when generating.
Same checkpoint + same seed -> same text.
"""
import argparse

import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)), persistent=False)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)   # (B,T,hs)
        q = self.query(x) # (B,T,hs)
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        v = self.value(x) # (B,T,hs)
        return wei @ v # (B, T, hs)


class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size, n_embd, block_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))


class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head, n_embd, block_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):

    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T)) # (T,C)
        x = self.blocks(tok_emb + pos_emb) # (B,T,C)
        return self.lm_head(self.ln_f(x)) # (B,T,vocab_size)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits = self(idx[:, -self.block_size:])
            probs = F.softmax(logits[:, -1, :], dim=-1) # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('checkpoint', help='file written by v3.py, e.g. v3.pt')
parser.add_argument('--tokens', type=int, default=500, help='how many characters to generate')
parser.add_argument('--seed', type=int, default=1337)
args = parser.parse_args()

# weights_only=True: only tensors and plain Python values are unpickled, so a
# checkpoint can't run code when loaded. map_location: load on CPU even if it
# was trained on a GPU.
ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)

chars = ckpt['chars']
itos = { i:ch for i,ch in enumerate(chars) }
decode = lambda l: ''.join([itos[i] for i in l])

model = GPTLanguageModel(len(chars), **ckpt['config'])
model.load_state_dict(ckpt['model']) # strict: fails loudly if any weight is missing or extra
model.eval()

loss = ckpt['final_loss']
print(f"loaded {args.checkpoint}: train loss {loss['train']:.4f}, val loss {loss['val']:.4f}\n")

torch.manual_seed(args.seed)
context = torch.zeros((1, 1), dtype=torch.long)
print(decode(model.generate(context, max_new_tokens=args.tokens)[0].tolist()))
