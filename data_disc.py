import pandas as pd
from collections import Counter

# 读取训练数据
df = pd.read_csv("train.csv")
tag_sequences = [str(t).split() for t in df["IOB Slot tags"]]

# 统计所有唯一的标签
all_tags = [tag for seq in tag_sequences for tag in seq]
unique_tags = set(all_tags)

print(f"总共有 {len(unique_tags)} 个类别:")
print(sorted(unique_tags))

# 统计每个标签的数量
tag_counter = Counter(all_tags)
print(f"\n详细分布:")
for tag in sorted(unique_tags):
    count = tag_counter[tag]
    print(f"  {tag}: {count}")