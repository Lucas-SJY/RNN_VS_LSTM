import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from gensim.models import Word2Vec
from data import ds
from data import build_vocabs_train_w2v



class RNN(nn.Module): # a standard rnn
    def __init__(self, vocab_size, n_tags, embedding_matrix=None, embedding_dim=128, hidden_dim=128, pad_idx=1, bidirect=True, freeze_embedding=False):
        super().__init__()
        # pass in embedding_matrix if available
        if embedding_matrix is not None:
            if not isinstance(embedding_matrix, torch.Tensor):
                embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float32)
            self.emb = nn.Embedding.from_pretrained(
                embedding_matrix,
                freeze=freeze_embedding,
                padding_idx=pad_idx
            )
            embedding_dim = embedding_matrix.size(1)
        else:
            self.emb = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            bidirectional=bidirect,
            batch_first=True,
            nonlinearity="tanh"
        )
        out_dim = hidden_dim * (2 if bidirect else 1)
        self.fc = nn.Linear(out_dim, n_tags)

    def forward(self, x):
        x = self.emb(x)
        out, _ = self.rnn(x)
        out = self.fc(out)
        return out

'''
class LSTM(nn.Module):
    def __init__(self, vocab_size, n_tags, embedding_matrix, embedding_dim=128, hidden_dim=128, pad_idx=1, bidirect=True, freeze_embedding=False, num_layers=1, dropout=0.0):
        super().__init__()
        if not isinstance(embedding_matrix, torch.Tensor):
            embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float32)
        if freeze_embedding:
            self.register_buffer("embedding_matrix", embedding_matrix)
        else:
            self.embedding_matrix = nn.Parameter(embedding_matrix)
        
        embedding_dim = embedding_matrix.size(1)
        
        self.lstm = nn.LSTM(
            input_size = embedding_dim,
            hidden_size = hidden_dim,
            num_layers = num_layers,
            bidirectional = bidirect,
            batch_first = True,
            dropout = dropout if num_layers > 1 else 0.0
        )
        out_dim = hidden_dim * (2 if bidirect else 1)
        self.fc = nn.Linear(out_dim, n_tags)
    
    def forward(self, x):
        x = self.embedding_matrix[x]
        out, (h_n, c_n) = self.lstm(x)
        out = self.fc(out)
        return out
    '''
class LSTM(nn.Module):
    def __init__(self, vocab_size, n_tags, embedding_matrix, embedding_dim=128, hidden_dim=128, pad_idx=1, bidirect=True, freeze_embedding=False, num_layers=1, dropout=0.0, use_attention=False, num_heads=4):
        super().__init__()
        if not isinstance(embedding_matrix, torch.Tensor):
            embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float32)
        if freeze_embedding:
            self.register_buffer("embedding_matrix", embedding_matrix)
        else:
            self.embedding_matrix = nn.Parameter(embedding_matrix)
        
        self.pad_idx = pad_idx
        self.use_attention = use_attention
        embedding_dim = embedding_matrix.size(1)
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirect,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        lstm_out_dim = hidden_dim * (2 if bidirect else 1)
        
        # add self_attention
        if use_attention:
            self.self_attention = nn.MultiheadAttention(
                embed_dim=lstm_out_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            self.layer_norm = nn.LayerNorm(lstm_out_dim)
            self.dropout_layer = nn.Dropout(dropout)
        
        self.fc = nn.Linear(lstm_out_dim, n_tags)
    
    def forward(self, x):
        # x: [B, T]
        emb = self.embedding_matrix[x]  # [B, T, E]
        lstm_out, (h_n, c_n) = self.lstm(emb)  # [B, T, H]
        
        if self.use_attention:
            # Create key_padding_mask (True indicates positions to be masked)
            key_padding_mask = (x == self.pad_idx)  # [B, T]
            
            # Self-Attention
            attn_out, attn_weights = self.self_attention(
                query=lstm_out,
                key=lstm_out,
                value=lstm_out,
                key_padding_mask=key_padding_mask,
                need_weights=False
            )  # [B, T, H]
            
            # Residual connection + Layer Norm + Dropout
            out = self.layer_norm(lstm_out + self.dropout_layer(attn_out))
        else:
            out = lstm_out
        
        # Classification layer
        out = self.fc(out)  # [B, T, C]
        return out


if __name__ == "__main__":
    # Only do a forward test once, no training
    base_dir = os.path.dirname(__file__)
    train_csv = os.path.join(base_dir, "train.csv")

    word2id, tag2id, max_len, _, _ = build_vocabs_train_w2v(train_csv, embedding_dim=128)
    dataset = ds(train_csv, word2id, tag2id, max_len)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)
    print(f"Dataset size: {len(dataset)}")

    emb_dim = 128
    vocab_size = len(word2id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embedding_matrix = torch.randn(vocab_size, emb_dim, dtype=torch.float32, device=device)
    embedding_matrix[word2id["PAD"]] = 0.0

    model = RNN(
        vocab_size=vocab_size,
        n_tags=len(tag2id),
        embedding_matrix=embedding_matrix,
        hidden_dim=128,
        pad_idx=word2id["PAD"],
        freeze_embedding=False
    ).to(device)

    # get one batch for testing
    X, Y = next(iter(loader))
    if isinstance(X, list):
        if len(X) > 0 and isinstance(X[0], torch.Tensor):
            X = torch.stack(X).to(device)        # list[Tensor] -> [B, T]
        else:
            X = torch.as_tensor(X, dtype=torch.long, device=device)  # list[list[int]] -> [B, T]
    else:
        X = X.to(device)

    with torch.no_grad():
        logits = model(X)  # [B, T, C]
    B, T, C = logits.shape
    print(f"Forward OK. logits shape = [{B}, {T}, {C}]")
    print("Sample logits (first token of first sample):", logits[0, 0].cpu().numpy()[:10])

    print("\n=== Testing LSTM with Word2Vec ===")
    lstm_model = LSTM(
        vocab_size=vocab_size,
        n_tags=len(tag2id),
        embedding_matrix=embedding_matrix,
        hidden_dim=128,
        pad_idx=word2id["PAD"],
        bidirect=True,
        freeze_embedding=False,
        use_attention=True,
        num_layers=2,
        dropout=0.3
    ).to(device)

    with torch.no_grad():
        logits = lstm_model(X)
    B, T, C = logits.shape
    print(f"LSTM Forward OK. logits shape = [{B}, {T}, {C}]")
    print("LSTM Sample logits (first token of first sample):", logits[0, 0].cpu().numpy()[:5])