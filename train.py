import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from seqeval.metrics import f1_score, classification_report
from seqeval.scheme import IOB2
from collections import Counter

from data import ds, build_vocabs_train_w2v
from model import RNN, LSTM

def _collate_to_tensor(batch):
    X_list, Y_list = zip(*batch)
    return torch.stack(X_list), torch.stack(Y_list)

def train_rnn(
    train_csv: str,
    emb_dim: int = 128,
    hidden_dim: int = 128,
    batch_size: int = 32,
    lr: float = 1e-3,
    epochs: int = 10,
    bidirectional: bool = True,
    freeze_embedding: bool = False,
):
    
    base_dir = os.path.dirname(train_csv)
    out_dir = os.path.join(base_dir, "runs")
    os.makedirs(out_dir, exist_ok=True)

    word2id, tag2id, max_len, w2v_model, w2v_embedding_matrix = build_vocabs_train_w2v(train_csv, embedding_dim=emb_dim)
    id2tag = {i: t for t, i in tag2id.items()}

    full_dataset = ds(train_csv, word2id, tag2id, max_len)

    #split train val test, 8:1:1
    dataset_size = len(full_dataset)
    train_size = int(0.8 * dataset_size)
    val_size = int(0.1 * dataset_size)
    test_size = dataset_size - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(full_dataset, [train_size, val_size, test_size])
    
    print(f"Full dataset size: {dataset_size}")
    print(f"Training set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")
    print(f"Test set size: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate_to_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_to_tensor)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_to_tensor)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RNN(
        vocab_size=len(word2id),
        n_tags=len(tag2id),
        embedding_matrix=w2v_embedding_matrix,
        embedding_dim=emb_dim,
        hidden_dim=hidden_dim,
        pad_idx=word2id["PAD"],
        bidirect=bidirectional,
        freeze_embedding=freeze_embedding,
    ).to(device)

    # calculate class weights (though it is not used)
    print("\nCalculating class weights...")
    tag_counts = Counter()
    for X, Y in train_loader:
        for y in Y.flatten():
            if y.item() != tag2id["PAD"]:
                tag_counts[y.item()] += 1
    
    total = sum(tag_counts.values())
    tag_weights = torch.ones(len(tag2id))
    for tag_id, count in tag_counts.items():
        tag_weights[tag_id] = total / (count * len(tag2id))
    
    for tag, tag_id in tag2id.items():
        if tag.startswith("B-") or tag.startswith("I-"):
            tag_weights[tag_id] *= 1.5
    
    tag_weights[tag2id["PAD"]] = 0.0
    
    print("\nTag distribution and weights:")
    for tag_id in sorted(tag_counts.keys()):
        tag_name = id2tag[tag_id]
        count = tag_counts[tag_id]
        weight = tag_weights[tag_id].item()
        print(f"  {tag_name:15s}: count={count:5d} ({count/total*100:5.2f}%), weight={weight:.3f}")

    criterion = nn.CrossEntropyLoss(
        ignore_index=tag2id["PAD"],
        #weight=tag_weights.to(device),
        label_smoothing=0.1 # this could be tuned
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        # train loop
        model.train()
        total_train_loss, total_train_tokens, correct_train = 0.0, 0, 0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            B, T, C = logits.shape
            loss = criterion(logits.view(B * T, C), Y.view(B * T))
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * B
            with torch.no_grad():
                preds = logits.argmax(-1)
                mask = (Y != tag2id["PAD"])
                correct_train += (preds[mask] == Y[mask]).sum().item()
                total_train_tokens += mask.sum().item()
        
        avg_train_loss = total_train_loss / len(train_dataset)
        train_acc = correct_train / max(1, total_train_tokens)

        # evaluate
        model.eval()
        total_val_loss, total_val_tokens, correct_val = 0.0, 0, 0
        with torch.no_grad():
            for X, Y in val_loader:
                X, Y = X.to(device), Y.to(device)
                logits = model(X)
                B, T, C = logits.shape
                loss = criterion(logits.view(B * T, C), Y.view(B * T))
                total_val_loss += loss.item() * B
                preds = logits.argmax(-1)
                mask = (Y != tag2id["PAD"])
                correct_val += (preds[mask] == Y[mask]).sum().item()
                total_val_tokens += mask.sum().item()

        avg_val_loss = total_val_loss / len(val_dataset)
        val_acc = correct_val / max(1, total_val_tokens)

        #save training history
        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)
        
        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, train_acc={train_acc:.4f} | val_loss={avg_val_loss:.4f}, val_acc={val_acc:.4f}")

    # test
    print("\n--- Final Evaluation on Test Set ---")
    model.eval()
    y_true_all, y_pred_all = [], []
    with torch.no_grad():
        for X, Y in test_loader:
            X, Y = X.to(device), Y.to(device)
            logits = model(X)
            preds = logits.argmax(-1)
            for i in range(X.size(0)):
                true_len = (Y[i] != tag2id["PAD"]).sum().item()
                true_tags = [id2tag[tag_id.item()] for tag_id in Y[i][:true_len]]
                pred_tags = [id2tag[tag_id.item()] for tag_id in preds[i][:true_len]]
                y_true_all.append(true_tags)
                y_pred_all.append(pred_tags)
    
    final_f1_score = f1_score(y_true_all, y_pred_all, mode='strict', scheme=IOB2)
    print(f"Final Test F1 Score: {final_f1_score:.4f}")
    
    # some debug info
    print("\n--- Detailed Analysis ---")
    true_tags_flat = [tag for seq in y_true_all for tag in seq]
    pred_tags_flat = [tag for seq in y_pred_all for tag in seq]
    
    print(f"Total test sequences: {len(y_true_all)}")
    print(f"Total tokens: {len(true_tags_flat)}")
    
    print(f"\nTrue tag distribution:")
    for tag, count in Counter(true_tags_flat).most_common():
        print(f"  {tag:15s}: {count:5d} ({count/len(true_tags_flat)*100:5.2f}%)")
    
    print(f"\nPred tag distribution:")
    for tag, count in Counter(pred_tags_flat).most_common():
        print(f"  {tag:15s}: {count:5d} ({count/len(pred_tags_flat)*100:5.2f}%)")
    
    
    print("\n--- Classification Report ---")
    print(classification_report(y_true_all, y_pred_all, mode='strict', scheme=IOB2))

    # save train history and plot
    hist_df = pd.DataFrame(history)
    csv_path = os.path.join(out_dir, "rnn_training_history.csv")
    hist_df.to_csv(csv_path, index=False)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["epoch"], history["train_loss"], label="train_loss")
    plt.plot(history["epoch"], history["val_loss"], label="val_loss")
    plt.xlabel("epoch")
    plt.legend()
    plt.title("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(history["epoch"], history["train_acc"], label="train_acc")
    plt.plot(history["epoch"], history["val_acc"], label="val_acc")
    plt.xlabel("epoch")
    plt.legend()
    plt.title("Token Accuracy")

    plt.tight_layout()
    png_path = os.path.join(out_dir, "rnn_training_curves.png")
    plt.savefig(png_path)
    plt.close()

    ckpt_path = os.path.join(out_dir, "rnn_tagger.pt")
    torch.save(
        {
            "model_state": model.state_dict(),
            "word2id": word2id,
            "tag2id": tag2id,
            "max_len": max_len,
            "emb_dim": emb_dim,
            "hidden_dim": hidden_dim,
            "bidirectional": bidirectional,
        },
        ckpt_path,
    )

    X_sample, Y_sample = next(iter(test_loader))
    X_sample = X_sample.to(device)
    with torch.no_grad():
        preds = model(X_sample).argmax(-1).cpu().numpy()
    sample_txt = os.path.join(out_dir, "rnn_sample_predictions.txt")
    id2word = {i: w for w, i in word2id.items()}
    with open(sample_txt, "w", encoding="utf-8") as f:
        for b in range(min(5, X_sample.size(0))):
            ids = X_sample[b].cpu().numpy().tolist()
            words = [id2word.get(wid, "UNK") for wid in ids]
            gold = Y_sample[b].numpy().tolist()
            pred = preds[b].tolist()
            f.write(f"Sample {b}\n")
            f.write(f"Words: {' '.join(words)}\n")
            f.write(f"Gold:  {gold}\n")
            f.write(f"Pred:  {pred}\n\n")

    print(f"\nSaved: {ckpt_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {sample_txt}")

    return model, history, final_f1_score


def train_lstm(
    train_csv: str,
    emb_dim: int = 128,
    hidden_dim: int = 128,
    batch_size: int = 32,
    lr: float = 1e-3,
    epochs: int = 10,
    bidirectional: bool = True,
    freeze_embedding: bool = False,
    num_layers: int = 1,
    dropout: float = 0.0,
):
    
    base_dir = os.path.dirname(train_csv)
    out_dir = os.path.join(base_dir, "runs")
    os.makedirs(out_dir, exist_ok=True)

    word2id, tag2id, max_len, w2v_model, w2v_embedding_matrix = build_vocabs_train_w2v(train_csv, embedding_dim=emb_dim)
    id2tag = {i: t for t, i in tag2id.items()}

    full_dataset = ds(train_csv, word2id, tag2id, max_len)

    # split train val test, 8:1:1
    dataset_size = len(full_dataset)
    train_size = int(0.8 * dataset_size)
    val_size = int(0.1 * dataset_size)
    test_size = dataset_size - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(full_dataset, [train_size, val_size, test_size])
    
    print(f"Full dataset size: {dataset_size}")
    print(f"Training set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")
    print(f"Test set size: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate_to_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_to_tensor)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_to_tensor)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LSTM(
        vocab_size=len(word2id),
        n_tags=len(tag2id),
        embedding_matrix=w2v_embedding_matrix,
        embedding_dim=emb_dim,
        hidden_dim=hidden_dim,
        pad_idx=word2id["PAD"],
        bidirect=bidirectional,
        freeze_embedding=freeze_embedding,
        num_layers=num_layers,
        dropout=dropout,
        use_attention=True,  # enable self attention
        num_heads=4          # 4 attention heads
    ).to(device)

    # calculate class weights (though it is not used, exactly the same as RNN part, I should make this a function, but I have no time)
    print("\nCalculating class weights...")
    tag_counts = Counter()
    for X, Y in train_loader:
        for y in Y.flatten():
            if y.item() != tag2id["PAD"]:
                tag_counts[y.item()] += 1
    
    total = sum(tag_counts.values())
    tag_weights = torch.ones(len(tag2id))
    for tag_id, count in tag_counts.items():
        tag_weights[tag_id] = total / (count * len(tag2id))
    
    for tag, tag_id in tag2id.items():
        if tag.startswith("B-") or tag.startswith("I-"):
            tag_weights[tag_id] *= 1.5
    
    tag_weights[tag2id["PAD"]] = 0.0
    
    print("\nTag distribution and weights:")
    for tag_id in sorted(tag_counts.keys()):
        tag_name = id2tag[tag_id]
        count = tag_counts[tag_id]
        weight = tag_weights[tag_id].item()
        print(f"  {tag_name:15s}: count={count:5d} ({count/total*100:5.2f}%), weight={weight:.3f}")

    criterion = nn.CrossEntropyLoss(
        ignore_index=tag2id["PAD"],
        #weight=tag_weights.to(device),
        label_smoothing=0.05 #this could be tuned
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    # train loop
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss, total_train_tokens, correct_train = 0.0, 0, 0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            B, T, C = logits.shape
            loss = criterion(logits.view(B * T, C), Y.view(B * T))
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * B
            with torch.no_grad():
                preds = logits.argmax(-1)
                mask = (Y != tag2id["PAD"])
                correct_train += (preds[mask] == Y[mask]).sum().item()
                total_train_tokens += mask.sum().item()
        
        avg_train_loss = total_train_loss / len(train_dataset)
        train_acc = correct_train / max(1, total_train_tokens)

        # evaluate
        model.eval()
        total_val_loss, total_val_tokens, correct_val = 0.0, 0, 0
        with torch.no_grad():
            for X, Y in val_loader:
                X, Y = X.to(device), Y.to(device)
                logits = model(X)
                B, T, C = logits.shape
                loss = criterion(logits.view(B * T, C), Y.view(B * T))
                total_val_loss += loss.item() * B
                preds = logits.argmax(-1)
                mask = (Y != tag2id["PAD"])
                correct_val += (preds[mask] == Y[mask]).sum().item()
                total_val_tokens += mask.sum().item()

        avg_val_loss = total_val_loss / len(val_dataset)
        val_acc = correct_val / max(1, total_val_tokens)

        #save training history
        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)
        
        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, train_acc={train_acc:.4f} | val_loss={avg_val_loss:.4f}, val_acc={val_acc:.4f}")

    # final test (same debug info as RNN)
    print("\n--- Final Evaluation on Test Set ---")
    model.eval()
    y_true_all, y_pred_all = [], []
    with torch.no_grad():
        for X, Y in test_loader:
            X, Y = X.to(device), Y.to(device)
            logits = model(X)
            preds = logits.argmax(-1)
            for i in range(X.size(0)):
                true_len = (Y[i] != tag2id["PAD"]).sum().item()
                true_tags = [id2tag[tag_id.item()] for tag_id in Y[i][:true_len]]
                pred_tags = [id2tag[tag_id.item()] for tag_id in preds[i][:true_len]]
                y_true_all.append(true_tags)
                y_pred_all.append(pred_tags)
    
    final_f1_score = f1_score(y_true_all, y_pred_all, mode='strict', scheme=IOB2)
    print(f"Final Test F1 Score: {final_f1_score:.4f}")
    
    # some debug info
    print("\n--- Detailed Analysis ---")
    true_tags_flat = [tag for seq in y_true_all for tag in seq]
    pred_tags_flat = [tag for seq in y_pred_all for tag in seq]
    
    print(f"Total test sequences: {len(y_true_all)}")
    print(f"Total tokens: {len(true_tags_flat)}")
    
    print(f"\nTrue tag distribution:")
    for tag, count in Counter(true_tags_flat).most_common():
        print(f"  {tag:15s}: {count:5d} ({count/len(true_tags_flat)*100:5.2f}%)")
    
    print(f"\nPred tag distribution:")
    for tag, count in Counter(pred_tags_flat).most_common():
        print(f"  {tag:15s}: {count:5d} ({count/len(pred_tags_flat)*100:5.2f}%)")
    
    print("\n--- Classification Report ---")
    print(classification_report(y_true_all, y_pred_all, mode='strict', scheme=IOB2))

    hist_df = pd.DataFrame(history)
    csv_path = os.path.join(out_dir, "lstm_training_history.csv")
    hist_df.to_csv(csv_path, index=False)

    # save figures
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["epoch"], history["train_loss"], label="train_loss")
    plt.plot(history["epoch"], history["val_loss"], label="val_loss")
    plt.xlabel("epoch")
    plt.legend()
    plt.title("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(history["epoch"], history["train_acc"], label="train_acc")
    plt.plot(history["epoch"], history["val_acc"], label="val_acc")
    plt.xlabel("epoch")
    plt.legend()
    plt.title("Token Accuracy")

    plt.tight_layout()
    png_path = os.path.join(out_dir, "lstm_attn_training_curves.png")
    plt.savefig(png_path)
    plt.close()

    ckpt_path = os.path.join(out_dir, "lstm_attn_tagger.pt")
    torch.save(
    {
        "model_state": model.state_dict(),
        "word2id": word2id,
        "tag2id": tag2id,
        "max_len": max_len,
        "emb_dim": emb_dim,
        "hidden_dim": hidden_dim,
        "bidirectional": bidirectional,
        "num_layers": num_layers,
        "dropout": dropout,
        #"use_attention": use_attention, 
        #"num_heads": num_heads,
    },
    ckpt_path,
)

    X_sample, Y_sample = next(iter(test_loader))
    X_sample = X_sample.to(device)
    with torch.no_grad():
        preds = model(X_sample).argmax(-1).cpu().numpy()
    sample_txt = os.path.join(out_dir, "lstm_sample_predictions.txt")
    id2word = {i: w for w, i in word2id.items()}
    with open(sample_txt, "w", encoding="utf-8") as f:
        for b in range(min(5, X_sample.size(0))):
            ids = X_sample[b].cpu().numpy().tolist()
            words = [id2word.get(wid, "UNK") for wid in ids]
            gold = Y_sample[b].numpy().tolist()
            pred = preds[b].tolist()
            f.write(f"Sample {b}\n")
            f.write(f"Words: {' '.join(words)}\n")
            f.write(f"Gold:  {gold}\n")
            f.write(f"Pred:  {pred}\n\n")

    print(f"\nSaved: {ckpt_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {sample_txt}")

    return model, history, final_f1_score


if __name__ == "__main__":
    train_csv = os.path.join(os.path.dirname(__file__), "train.csv")
    
    #rnn
    print("="*50)
    print("Training RNN")
    print("="*50)
    rnn_model, rnn_history, rnn_f1 = train_rnn(
        train_csv=train_csv,
        epochs=50,
        emb_dim=128,
        hidden_dim=256,
        batch_size=32,
        lr=1e-3,
        bidirectional=True,
        freeze_embedding=True,
    )
    
    # lstm with attention
    print("\n" + "="*50)
    print("Training LSTM")
    print("="*50)
    lstm_model, lstm_history, lstm_f1 = train_lstm(
        train_csv=train_csv,
        epochs=100,
        emb_dim=128,
        hidden_dim=256,
        batch_size=64,
        lr=8e-4,
        bidirectional=True,
        freeze_embedding=True,
        num_layers=2,
        dropout=0.3,
    )
    
    print("\n" + "="*50)
    print("Training Complete")
    print("="*50)
    print(f"RNN Final Test F1 Score: {rnn_f1:.4f}")
    print(f"LSTM Final Test F1 Score: {lstm_f1:.4f}")