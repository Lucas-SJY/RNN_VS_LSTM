import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

from gensim.models import Word2Vec


import torch
import pandas as pd
from torch.utils.data import Dataset
from gensim.models import Word2Vec

class ds(Dataset):
    def __init__(self, csv_path, word2id, tag2id, max_len):
        df = pd.read_csv(csv_path)
        self.sentences = [str(s).split() for s in df["utterances"]]
        
        has_tags = "IOB Slot tags" in df.columns

        self.tags = [str(t).split() for t in df["IOB Slot tags"]]

        self.word2id = word2id
        self.tag2id = tag2id
        self.max_len = max_len
        self.X = []
        self.Y = []

        for sent, tag_seq in zip(self.sentences, self.tags):
            # change words to ids
            x = [self.word2id.get(word, self.word2id["UNK"]) for word in sent]
            
            # if there are tags, change tags to ids
            if has_tags:
                y = [self.tag2id.get(tag, self.tag2id["PAD"]) for tag in tag_seq]
            else:
                # Otherwise, create an empty tag sequence
                y = []

            # Truncate
            x = x[:max_len]
            y = y[:max_len]

            # padding if too short
            x += [self.word2id["PAD"]] * (max_len - len(x))
            y += [self.tag2id["PAD"]] * (max_len - len(y))

            self.X.append(x)
            self.Y.append(y)

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        # utility to get one sample
        return torch.tensor(self.X[idx], dtype=torch.long), torch.tensor(self.Y[idx], dtype=torch.long)


def build_vocabs_train_w2v(csv_path, embedding_dim=128, w2v_param=None):
    #build vocabularies and train w3v
    print("Building vocabs and training Word2Vec...")
    df = pd.read_csv(csv_path)
    
    sentences = [str(s).split() for s in df["utterances"]]
    tag_sequences = [str(t).split() for t in df["IOB Slot tags"]]

    # Build vocabulary
    word_counts = pd.Series([word for sent in sentences for word in sent]).value_counts()
    word2id = {word: i + 2 for i, word in enumerate(word_counts.index)}
    word2id["UNK"] = 0
    word2id["PAD"] = 1

    # Build tag set
    tag_counts = pd.Series([tag for seq in tag_sequences for tag in seq]).value_counts()
    tag2id = {tag: i + 1 for i, tag in enumerate(tag_counts.index)}
    tag2id["PAD"] = 0

    # Calculate max length
    max_len = max(len(s) for s in sentences)

    # train w2v
    w2v_params = {
        "vector_size": embedding_dim,
        "window": 5,
        "min_count": 1,
        "workers": 4,
    }
    if w2v_param:
        w2v_params.update(w2v_param)
    
    w2v_model = Word2Vec(sentences, **w2v_params)
    print(f"Word2Vec trained with vocabulary size: {len(w2v_model.wv.key_to_index)}")

    # Create embedding matrix
    vocab_size = len(word2id)
    embedding_matrix = torch.randn(vocab_size, embedding_dim)
    for word, i in word2id.items():
        if word in w2v_model.wv:
            embedding_matrix[i] = torch.tensor(w2v_model.wv[word])
    
    embedding_matrix[word2id["PAD"]] = 0.0 
    print(f"Embedding matrix shape: {embedding_matrix.shape}")

    return word2id, tag2id, max_len, w2v_model, embedding_matrix


def analyze_tag_distribution(csv_path, save_path=None):
    # this part is only for analyzing tag distribution, to view data and plot
    print("="*50)
    print("Analyzing Tag Distribution")
    print("="*50)
    
    df = pd.read_csv(csv_path)
    tag_sequences = [str(t).split() for t in df["IOB Slot tags"]]
    
    all_tags = [tag for seq in tag_sequences for tag in seq]
    tag_counter = Counter(all_tags)
    
    total_tags = len(all_tags)
    tag_stats = []
    
    print(f"\nTotal tags: {total_tags:,}")
    print(f"\nTag Distribution:")
    print("-" * 60)
    print(f"{'Tag':<20} {'Count':<10} {'Percentage':<12} {'Bar'}")
    print("-" * 60)
    
    for tag, count in tag_counter.most_common():
        percentage = (count / total_tags) * 100
        bar = '|' * int(percentage / 2)
        tag_stats.append({
            'tag': tag,
            'count': count,
            'percentage': percentage
        })
        print(f"{tag:<20} {count:<10,} {percentage:<11.2f}% {bar}")
    
    print("-" * 60)
    
    o_count = tag_counter.get('O', 0)
    entity_count = total_tags - o_count
    
    print(f"\nCategory Distribution:")
    print(f"  O (non-entity):  {o_count:,} ({o_count/total_tags*100:.2f}%)")
    print(f"  Entity tags:     {entity_count:,} ({entity_count/total_tags*100:.2f}%)")
    
    b_tags = {tag: count for tag, count in tag_counter.items() if tag.startswith('B-')}
    i_tags = {tag: count for tag, count in tag_counter.items() if tag.startswith('I-')}
    
    print(f"\nEntity Type Distribution:")
    print(f"  B- (Begin) tags: {sum(b_tags.values()):,}")
    print(f"  I- (Inside) tags: {sum(i_tags.values()):,}")
    
    plt.figure(figsize=(14, 8))
    
    plt.subplot(2, 2, 1)
    tags = [item['tag'] for item in tag_stats]
    counts = [item['count'] for item in tag_stats]
    colors = ['red' if tag == 'O' else 'steelblue' for tag in tags]
    
    plt.bar(range(len(tags)), counts, color=colors, alpha=0.7)
    plt.xticks(range(len(tags)), tags, rotation=45, ha='right')
    plt.ylabel('Count')
    plt.title('Tag Distribution (All Tags)')
    plt.yscale('log')
    plt.grid(axis='y', alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.pie([o_count, entity_count], 
            labels=['O (non-entity)', 'Entity tags'],
            autopct='%1.1f%%',
            colors=['lightcoral', 'lightblue'],
            startangle=90)
    plt.title('O vs Entity Tags')
    
    plt.subplot(2, 2, 3)
    entity_tags = [item for item in tag_stats if item['tag'] != 'O']
    if entity_tags:
        entity_names = [item['tag'] for item in entity_tags]
        entity_counts = [item['count'] for item in entity_tags]
        colors_entity = ['green' if tag.startswith('B-') else 'orange' for tag in entity_names]
        
        plt.bar(range(len(entity_names)), entity_counts, color=colors_entity, alpha=0.7)
        plt.xticks(range(len(entity_names)), entity_names, rotation=45, ha='right')
        plt.ylabel('Count')
        plt.title('Entity Tags Distribution (Excluding O)')
        plt.grid(axis='y', alpha=0.3)
    
    plt.subplot(2, 2, 4)
    entity_types = set([tag[2:] for tag in tags if tag.startswith('B-') or tag.startswith('I-')])
    entity_types = sorted(entity_types)
    
    if entity_types:
        b_counts = [b_tags.get(f'B-{etype}', 0) for etype in entity_types]
        i_counts = [i_tags.get(f'I-{etype}', 0) for etype in entity_types]
        
        x = np.arange(len(entity_types))
        width = 0.35
        
        plt.bar(x - width/2, b_counts, width, label='B- (Begin)', color='green', alpha=0.7)
        plt.bar(x + width/2, i_counts, width, label='I- (Inside)', color='orange', alpha=0.7)
        
        plt.xlabel('Entity Type')
        plt.ylabel('Count')
        plt.title('B- vs I- Tags by Entity Type')
        plt.xticks(x, entity_types, rotation=45, ha='right')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")
    
    plt.show()
    
    return tag_stats


if __name__ == "__main__":
    print("="*50)
    print("Test 1: Read train.csv and print first two rows")
    print("="*50)
    train_df = pd.read_csv("train.csv")
    print("First two rows of train.csv:")
    print(train_df.head(2))
    print("\n")
    
    print("="*50)
    print("Test 2: Build vocabularies and train Word2Vec")
    print("="*50)
    word2id, tag2id, max_len, w2v_model, embedding_matrix = build_vocabs_train_w2v(
        "train.csv", 
        embedding_dim=128
    )
    
    print(f"Vocabulary size: {len(word2id)}")
    print(f"Tag vocabulary size: {len(tag2id)}")
    print(f"Max length: {max_len}")
    print(f"Embedding matrix shape: {embedding_matrix.shape}")
    print("\n")

    print("="*50)
    print("Test 3: Word2Vec similarity and vector lookup")
    print("="*50)
    # Test Word2Vec similarity
    test_words = [w for w in list(word2id.keys())[2:7] if w in w2v_model.wv]  # Skip UNK and PAD
    if test_words:
        test_word = test_words[0]
        print(f"Test word: '{test_word}'")
        print(f"Vector (first 5 dims): {w2v_model.wv[test_word][:5]}")
        
        # Find most similar words
        if len(w2v_model.wv) > 1:
            similar = w2v_model.wv.most_similar(test_word, topn=3)
            print(f"Most similar words to '{test_word}':")
            for word, score in similar:
                print(f"  - {word}: {score:.4f}")
    print("\n")

    print("="*50)
    print("Test 4: Verify embedding matrix mapping")
    print("="*50)
    # Verify correspondence between embedding_matrix and word2id
    sample_words = [w for w in list(word2id.keys())[2:5] if w in w2v_model.wv]
    for word in sample_words:
        idx = word2id[word]
        matrix_vec = embedding_matrix[idx]
        w2v_vec = w2v_model.wv[word]
        match = np.allclose(matrix_vec, w2v_vec)
        print(f"Word: '{word}', Index: {idx}, Vectors match: {match}")
    print("\n")

    print("="*50)
    print("Test 5: Dataset creation and sampling")
    print("="*50)
    dataset = ds("train.csv", word2id, tag2id, max_len)
    print(f"Dataset length: {len(dataset)}")
    
    print("\nFirst sample:")
    x0, y0 = dataset[0]
    print(f"X length: {len(x0)}, Y length: {len(y0)}")
    print(f"X (first 10 word ids): {x0[:10]}")
    print(f"Y (first 10 tag ids): {y0[:10]}")
    
    print("\nSecond sample:")
    x1, y1 = dataset[1]
    print(f"X length: {len(x1)}, Y length: {len(y1)}")
    print(f"X (first 10 word ids): {x1[:10]}")
    print(f"Y (first 10 tag ids): {y1[:10]}")
    print("\n")

    print("="*50)
    print("Test 6: Special tokens (PAD, UNK) in embedding matrix")
    print("="*50)
    pad_idx = word2id["PAD"]
    unk_idx = word2id["UNK"]
    print(f"PAD index: {pad_idx}")
    print(f"PAD vector (first 5 dims): {embedding_matrix[pad_idx][:5]}")
    print(f"PAD vector is all zeros: {np.allclose(embedding_matrix[pad_idx], 0)}")
    print(f"\nUNK index: {unk_idx}")
    print(f"UNK vector (first 5 dims): {embedding_matrix[unk_idx][:5]}")
    print(f"UNK vector is non-zero: {not np.allclose(embedding_matrix[unk_idx], 0)}")
    
    print("\n" + "="*50)
    print("Test 7: Tag Distribution Analysis")
    print("="*50)
    tag_stats = analyze_tag_distribution("train.csv", save_path="tag_distribution.png")
    
    print("\n" + "="*50)
    print("All tests completed!")
    print("="*50)