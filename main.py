import os
import sys
import argparse
from train import train_rnn, train_lstm
from predict import predict_on_test

def main():
    parser = argparse.ArgumentParser(description='Train and predict NER model')
    parser.add_argument('train_csv', type=str, help='Path to training CSV file')
    parser.add_argument('test_csv', type=str, help='Path to test CSV file')
    parser.add_argument('output_csv', type=str, help='Path to output submission CSV file')
    parser.add_argument('--model', type=str, default='lstm', choices=['rnn', 'lstm'], 
                        help='Model type to train (default: lstm)')
    parser.add_argument('--epochs', type=int, default=50, 
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=64, 
                        help='Batch size (default: 64)')
    parser.add_argument('--lr', type=float, default=1e-3, 
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--hidden-dim', type=int, default=512, 
                        help='Hidden dimension (default: 512)')
    parser.add_argument('--num-layers', type=int, default=2, 
                        help='Number of LSTM layers (default: 2, ignored for RNN)')
    parser.add_argument('--dropout', type=float, default=0.3, 
                        help='Dropout rate (default: 0.3, ignored for RNN)')
    parser.add_argument('--skip-train', action='store_true', 
                        help='Skip training and only do prediction')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint for prediction (required if --skip-train is set)')
    
    args = parser.parse_args()
    
    # check files
    if not args.skip_train and not os.path.exists(args.train_csv):
        print(f"Error: Training file not found: {args.train_csv}")
        sys.exit(1)
    
    if not os.path.exists(args.test_csv):
        print(f"Error: Test file not found: {args.test_csv}")
        sys.exit(1)
    
    # create runs directory
    base_dir = os.path.dirname(args.train_csv) if args.train_csv else "."
    if not base_dir:
        base_dir = "."
    runs_dir = os.path.join(base_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    
    checkpoint_path = None
    
    # train
    if not args.skip_train:
        print("="*60)
        print(f"Training {args.model.upper()} model")
        print("="*60)
        
        if args.model == 'rnn':
            model, history, f1 = train_rnn(
                train_csv=args.train_csv,
                epochs=args.epochs,
                emb_dim=128,
                hidden_dim=args.hidden_dim,
                batch_size=args.batch_size,
                lr=args.lr,
                bidirectional=True,
                freeze_embedding=True,
            )
            checkpoint_path = os.path.join(runs_dir, "rnn_tagger.pt")
        else:  # lstm
            model, history, f1 = train_lstm(
                train_csv=args.train_csv,
                epochs=args.epochs,
                emb_dim=128,
                hidden_dim=args.hidden_dim,
                batch_size=args.batch_size,
                lr=args.lr,
                bidirectional=True,
                freeze_embedding=True,
                num_layers=args.num_layers,
                dropout=args.dropout,
            )
            checkpoint_path = os.path.join(runs_dir, "lstm_attn_tagger.pt")
        
        print(f"\nTraining complete! F1 Score: {f1:.4f}")
        print(f"Model saved to: {checkpoint_path}")
    else:
        # load checkpoints
        if args.checkpoint is None:
            print("Error: --checkpoint must be specified when --skip-train is used")
            sys.exit(1)
        if not os.path.exists(args.checkpoint):
            print(f"Error: Checkpoint not found: {args.checkpoint}")
            sys.exit(1)
        checkpoint_path = args.checkpoint
        print(f"Using existing checkpoint: {checkpoint_path}")
    
    # predict
    print("\n" + "="*60)
    print("Generating predictions")
    print("="*60)
    predict_on_test(
        test_csv_path=args.test_csv,
        model_checkpoint_path=checkpoint_path,
        output_csv_path=args.output_csv,
        model_type=args.model
    )
    
    print("\n" + "="*60)
    print("Complete!")
    print("="*60)
    print(f"Submission file: {args.output_csv}")


if __name__ == "__main__":
    main()