import torch
import torch.nn as nn
import torch.optim as optim
import torchtext
from torchtext.datasets import IMDB
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import GloVe
from sklearn.metrics import accuracy_score

# 1. 数据预处理
# 定义字段：文本（Text）和标签（Label）
tokenizer = get_tokenizer("spacy", language="en")
TEXT = torchtext.data.Field(sequential=True, use_vocab=True, tokenize=tokenizer, include_lengths=True)
LABEL = torchtext.data.LabelField(sequential=False, use_vocab=True, batch_first=True, unk_token=None)

# 加载数据集
train_data, test_data = IMDB.splits(TEXT, LABEL)

# 构建词汇表，使用GloVe预训练词向量
TEXT.build_vocab(train_data, vectors=GloVe(name='6B', dim=100), max_size=25000, min_freq=10)
LABEL.build_vocab(train_data)

# 使用BucketIterator进行批处理
BATCH_SIZE = 64
train_iterator, test_iterator = torchtext.data.BucketIterator.splits(
    (train_data, test_data), batch_size=BATCH_SIZE, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
)

# 2. 构建LSTM模型
class SentimentLSTM(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim, output_dim, n_layers, dropout):
        super(SentimentLSTM, self).__init__()
        self.embedding = nn.Embedding(input_dim, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers, dropout=dropout, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)  # 因为是双向LSTM，所以乘以2
        self.dropout = nn.Dropout(dropout)

    def forward(self, text, text_lengths):
        embedded = self.embedding(text)
        packed_embedded = nn.utils.rnn.pack_padded_sequence(embedded, text_lengths)
        packed_output, (hidden, cell) = self.lstm(packed_embedded)
        output, output_lengths = nn.utils.rnn.pad_packed_sequence(packed_output)
        hidden = self.dropout(torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1))
        return self.fc(hidden)

# 3. 初始化模型
input_dim = len(TEXT.vocab)
embedding_dim = 100
hidden_dim = 256
output_dim = 1  # 二分类问题（正面或负面）
n_layers = 2
dropout = 0.5

model = SentimentLSTM(input_dim, embedding_dim, hidden_dim, output_dim, n_layers, dropout)

# 词嵌入初始化为预训练的GloVe向量
model.embedding.weight.data.copy_(TEXT.vocab.vectors)

# 4. 定义损失函数和优化器
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCEWithLogitsLoss()

# 将模型转移到GPU（如果有的话）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
criterion = criterion.to(device)

# 5. 训练模型
def train(model, iterator, optimizer, criterion):
    model.train()
    epoch_loss = 0
    epoch_accuracy = 0
    for batch in iterator:
        text, text_lengths = batch.text
        labels = batch.label
        optimizer.zero_grad()
        predictions = model(text, text_lengths).squeeze(1)
        loss = criterion(predictions, labels.float())
        acc = accuracy_score(labels.cpu().numpy(), torch.round(torch.sigmoid(predictions)).cpu().numpy())
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        epoch_accuracy += acc
    return epoch_loss / len(iterator), epoch_accuracy / len(iterator)

# 6. 测试模型
def evaluate(model, iterator, criterion):
    model.eval()
    epoch_loss = 0
    epoch_accuracy = 0
    with torch.no_grad():
        for batch in iterator:
            text, text_lengths = batch.text
            labels = batch.label
            predictions = model(text, text_lengths).squeeze(1)
            loss = criterion(predictions, labels.float())
            acc = accuracy_score(labels.cpu().numpy(), torch.round(torch.sigmoid(predictions)).cpu().numpy())
            epoch_loss += loss.item()
            epoch_accuracy += acc
    return epoch_loss / len(iterator), epoch_accuracy / len(iterator)

# 7. 训练和评估
num_epochs = 5
for epoch in range(num_epochs):
    train_loss, train_acc = train(model, train_iterator, optimizer, criterion)
    test_loss, test_acc = evaluate(model, test_iterator, criterion)
    print(f'Epoch {epoch+1}/{num_epochs}')
    print(f'Train Loss: {train_loss:.4f} | Train Accuracy: {train_acc*100:.2f}%')
    print(f'Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc*100:.2f}%')
