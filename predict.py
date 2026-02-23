import os
import torch
import pandas as pd
from torch.utils.data import DataLoader

from model import RNN, LSTM
from data import ds

def predict_on_test(test_csv_path: str, model_checkpoint_path: str, output_csv_path: str, model_type: str = "rnn"):
    # load model and run on test.csv, create submission.csv
    
    print(f"Loading {model_type.upper()} model from {model_checkpoint_path}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_checkpoint_path, map_location=device)

    word2id = checkpoint['word2id']
    tag2id = checkpoint['tag2id']
    max_len = checkpoint['max_len']
    emb_dim = checkpoint['emb_dim']
    hidden_dim = checkpoint['hidden_dim']
    bidirectional = checkpoint['bidirectional']
    
    id2tag = {i: t for t, i in tag2id.items()}

    # create model object
    if model_type.lower() == "lstm":
        num_layers = checkpoint.get('num_layers', 1)
        dropout = checkpoint.get('dropout', 0.0)
        
        # check attention
        model_state = checkpoint['model_state']
        has_attention_keys = any('self_attention' in key or 'layer_norm' in key for key in model_state.keys())
        
        # use attention if checkpoint indicates or keys exist
        use_attention = checkpoint.get('use_attention', has_attention_keys)
        num_heads = checkpoint.get('num_heads', 4)
        
        print(f"Detected use_attention={use_attention} (from checkpoint: {checkpoint.get('use_attention', 'N/A')}, from keys: {has_attention_keys})")
        
        # create a dummy embedding matrix
        # we don't need to actually use pre-trained embeddings, just need the correct size
        dummy_embedding = torch.zeros(len(word2id), emb_dim)
        
        model = LSTM(
            vocab_size=len(word2id),
            n_tags=len(tag2id),
            embedding_matrix=dummy_embedding,
            embedding_dim=emb_dim,
            hidden_dim=hidden_dim,
            pad_idx=word2id["PAD"],
            bidirect=bidirectional,
            num_layers=num_layers,
            dropout=dropout,
            use_attention=use_attention,
            num_heads=num_heads,
        ).to(device)
        
        print(f"LSTM config: num_layers={num_layers}, dropout={dropout}, use_attention={use_attention}, num_heads={num_heads}")
    else:  # RNN
        # the same as lstm
        dummy_embedding = torch.zeros(len(word2id), emb_dim)
        
        model = RNN(
            vocab_size=len(word2id),
            n_tags=len(tag2id),
            embedding_matrix=dummy_embedding,
            embedding_dim=emb_dim,
            hidden_dim=hidden_dim,
            pad_idx=word2id["PAD"],
            bidirect=bidirectional,
        ).to(device)
    
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    #prepare test data
    print(f"Loading test data from {test_csv_path}...")
    test_df = pd.read_csv(test_csv_path)
    test_dataset = ds(test_csv_path, word2id, tag2id, max_len)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # predict
    print("Generating predictions...")
    all_pred_tags = []
    with torch.no_grad():
        for X, _ in test_loader:  # Y 是占位符，我们不需要它
            X = X.to(device)
            logits = model(X)
            preds = logits.argmax(-1)

            for i in range(X.size(0)):
                # 获取原始句子的真实长度（通过 PAD id 定位）
                true_len = (X[i] != word2id["PAD"]).sum().item()
                
                pred_ids = preds[i][:true_len].cpu().numpy()
                # 使用 get 方法，如果遇到未知的 tag_id，默认为 'O'
                pred_tags = [id2tag.get(tag_id, "O") for tag_id in pred_ids]
                all_pred_tags.append(" ".join(pred_tags))


    if len(all_pred_tags) != len(test_df):
        raise ValueError(f"Mismatch in prediction count ({len(all_pred_tags)}) and test data rows ({len(test_df)})")

    submission_df = pd.DataFrame({
        'ID': test_df['ID'],
        'IOB Slot tags': all_pred_tags
    })
    
    submission_df.to_csv(output_csv_path, index=False)
    print(f"Submission file saved to {output_csv_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    test_path = os.path.join(base_dir, "test.csv")

    # 预测 RNN
    rnn_model_path = os.path.join(base_dir, "runs", "rnn_tagger.pt")
    rnn_output_path = os.path.join(base_dir, "rnn_submission.csv")

    if os.path.exists(rnn_model_path) and os.path.exists(test_path):
        print("="*50)
        print("Predicting with RNN model")
        print("="*50)
        predict_on_test(
            test_csv_path=test_path,
            model_checkpoint_path=rnn_model_path,
            output_csv_path=rnn_output_path,
            model_type="rnn"
        )
    else:
        print(f"Skipping RNN prediction: model or test file not found")

    # 预测 LSTM（兼容带/不带 attention）
    lstm_model_path = os.path.join(base_dir, "runs", "lstm_attn_tagger.pt")
    lstm_output_path = os.path.join(base_dir, "lstm_submission.csv")

    if os.path.exists(lstm_model_path) and os.path.exists(test_path):
        print("\n" + "="*50)
        print("Predicting with LSTM model")
        print("="*50)
        predict_on_test(
            test_csv_path=test_path,
            model_checkpoint_path=lstm_model_path,
            output_csv_path=lstm_output_path,
            model_type="lstm"
        )
    else:
        print(f"Skipping LSTM prediction: model or test file not found")
    

    lstm_plain_model_path = os.path.join(base_dir, "runs", "lstm_tagger.pt")
    lstm_plain_output_path = os.path.join(base_dir, "lstm_plain_submission.csv")

    if os.path.exists(lstm_plain_model_path) and os.path.exists(test_path):
        print("\n" + "="*50)
        print("Predicting with LSTM (plain) model")
        print("="*50)
        predict_on_test(
            test_csv_path=test_path,
            model_checkpoint_path=lstm_plain_model_path,
            output_csv_path=lstm_plain_output_path,
            model_type="lstm"
        )
    else:
        print(f"Skipping LSTM (plain) prediction: model or test file not found")

    print("\n" + "="*50)
    print("Prediction Complete")
    print("="*50)