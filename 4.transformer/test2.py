from pathlib import Path
import pandas as pd
import numpy as np
import jieba
from collections import defaultdict
import re
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import torch.optim as optim
import GPUtil

# 一.read_file：读取TXT文件，提取每行的文本内容，忽略类别标签
def read_file(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                label, content = parts
                data.append(content) #只要content，不要label
    return data

# 二.calculate_stats：文本长度统计类，计算样本数量、字符数及长度分位数
class calculate_stats:
    def __init__(self,data):
        self.total_samples = len(data)
        self.len_ = []
        for content in data:
            self.len_.append(len(content))
        self.lower_quartile = np.percentile(self.len_, 25)
        self.median = np.median(self.len_)
        self.upper_quartile = np.percentile(self.len_, 75)
        self.percentile_90 = np.percentile(self.len_, 90)

    def stats(self):
        # 输出结果
        print(f"总字数: {sum(self.len_)}")
        print(f"样本数量: {self.total_samples}")
        print(f"平均每篇文章的字数: {sum(self.len_)/self.total_samples}")
        print(f"最长句子的字数:{max(self.len_)}")
        print(f"最短句子的字数:{min(self.len_)}")
        print(f"句子长度的25%分位数:{self.lower_quartile}")
        print(f"句子长度的50%分位数:{self.median}")
        print(f"句子长度的75%分位数:{self.upper_quartile}")
        print(f"句子长度的90%分位数:{self.percentile_90}")

# 三.filter_sentences_by_length：按照指定的最小和最大字符长度筛选文本
def filter_sentences_by_length(sentences, min_len, max_len):
    """
    筛选出字符长度大于min_len且小于max_len的所有句子。
    参数：
    sentences (list[str])：输入的句子列表。
    min_len (int)：最小字符长度，不包含该长度。
    max_len (int)：最大字符长度，不包含该长度。
    返回：
    List[str]：筛选后的句子列表。
    """
    filtered_sentences = [sentence for sentence in sentences if len(sentence) > min_len and len(sentence) < max_len]
    return filtered_sentences

# 四.merge_and_chunk：将所有文章的词语列表合并为一个长列表，再按照指定的Token数量重新分块
def merge_and_chunk(data, chunk_size):
    """
    将所有嵌套列表合并为一个长列表，然后按指定大小分块。
    参数：
    data:已完成分词的二维Token列表，外层列表存储所有文章，内层列表存储每篇文章的Token。(list[list[str]])
    例如：[["我", "喜欢", "中国"], ["中国", "发展", "很快"]]
    chunk_size:每个分块包含的最大Token数量(int)
    返回：
    chunks：重新分块后的二维Token列表，外层列表存储所有分块，内层列表存储每个分块中的Token。(list[list[str]])
    除最后一个分块可能不足chunk_size个Token外，其余分块长度均为chunk_size。
    例如：当chunk_size=4时，返回[["我", "喜欢", "中国", "中国"], ["发展", "很快"]]
    注意：重新分块不考虑原有文章的边界，因此一个分块可能包含多篇文章的部分内容。本函数不进行Padding，也不会删除原有Token。
    """
    # 1.将所有文章的Token列表合并为一个一维列表
    # merged_list为list[str]，按照原有顺序存储所有文章的Token
    merged_list = []
    for sublist in data:
        merged_list.extend(sublist)
    # 2.通过列表切片，按照指定的Token数量重新分块
    # range以chunk_size为步长生成每个分块的起始索引
    # 列表切片允许结束索引超过列表长度，超出范围时只返回实际能够截取到的元素
    chunks = [merged_list[i:i + chunk_size] for i in range(0, len(merged_list), chunk_size)]
    # 3.返回重新分块后的二维Token列表
    return chunks

# 五.merge_stopwords：读取指定目录下的所有TXT停用词文件，合并去重后返回集合，并可选择保存为TXT文件
def merge_stopwords(PATH= Path.cwd()/"DLdata",save=False,output_file_path=None):
    """
    合并多个TXT停用词文件，自动去重后返回停用词集合，并支持选择性保存。
    参数：
    PATH (Path)：数据文件夹路径，默认当前工作目录下的DLdata文件夹。
    save (bool)：是否将合并后的停用词保存到TXT文件，默认False。
    output_file_path (str或Path)：输出文件路径，默认None；未指定时保存到PATH/merged_stopwords.txt。
    返回：
    set[str]：合并并去重后的停用词集合，元素无固定顺序。
    """
    # 1.设置停用词目录路径
    stopwords_dir = PATH/"stopwords"
    # 2.获取停用词目录下所有TXT文件的路径
    stopwords_files = list(stopwords_dir.glob("*.txt"))
    # 3.初始化空集合，用于存储停用词并自动去重
    stopwords_set = set()
    # 4.遍历所有TXT文件，逐行读取停用词
    for file_path in stopwords_files:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                # 去除换行符和空格
                word = line.strip()
                if word:
                    stopwords_set.add(word)
    # 5.如果save=True，则将停用词集合保存到TXT文件
    if(save):
        # (1).确定输出路径：优先使用自定义路径，否则使用默认路径
        output_file_path = Path(output_file_path) if output_file_path is not None else PATH / "merged_stopwords.txt"
        # (2).将停用词逐行写入TXT文件，每个停用词占一行
        with open(output_file_path, 'w', encoding='utf-8') as output_file:
            for word in stopwords_set:
                output_file.write(word + '\n')
    # 7.返回合并去重后的停用词集合，无论是否保存文件都会返回
    return stopwords_set

# 六.词汇表类(和情感分类不大一样，要重新看)
class Vocab:
    """
    词汇表类，用于根据token构建token-id映射
    1.对已分词的文本数据，调用build方法，进行可选预处理、词频统计与筛选，并创建Vocab实例
    2.__init__负责添加必要的特殊Token，并建立Token-ID双向映射
    3.建好词汇表后，再调用单独的方法来进行编码
    """
    # __init__的作用：添加未知词、词汇表构建(不能直接用__init__构造实例，必须通过build或read_vocab方法来构造实例)
    def __init__(self, tokens=None):
        # tokens：一个包含所有token且去重好的的list;(这个列表里只能有token本身，不能再包含其他内容或者其他层次)
        # 1.定义四个特殊Token，固定其索引顺序
        # <pad>=0，<unk>=1，<sos>=2，<eos>=3
        special_tokens = ["<pad>", "<unk>", "<sos>", "<eos>"]
        # 2.将特殊Token放在列表最前面，再拼接传入的普通Token
        tokens = special_tokens + (tokens if tokens is not None else [])
        # 3.去重并保留首次出现的顺序，避免read_vocab重复加了一遍特殊Token
        tokens = list(dict.fromkeys(tokens))
        # 4.创建索引到Token的映射列表
        self.idx_to_token = tokens # idx_to_token是列表，包含了词汇表中所有收录的单词
        # 5.创建Token到索引的映射字典
        self.token_to_idx = {token: idx for idx, token in enumerate(tokens)} # token_to_idx是词汇表，是不重复的单词 + 索引构成的结果
        # 6.保存未知词和填充符的索引
        self.unk = self.token_to_idx["<unk>"]
        self.pad = self.token_to_idx["<pad>"]

    # build的作用：对已分词的文本进行可选预处理、词频统计、筛选和去重，最后创建Vocab实例
    #调用类方法装饰器@classmethod，使被修饰的方法允许我们在不进行实例化的情况下使用
    @classmethod
    def build(cls, text, min_freq=1
              , stopwords = set(["的", "和", "了", "在", "是", "就", "不", "也", "有", "但"])
              , preprocessing=False
              , reserved_tokens=None):
        # 参数：
        # cls：当前类本身，调用Vocab.build()时，cls就是Vocab类
        # text：已完成分词的二维Token列表，类型为list[list[str]]
        #       外层列表存储所有文章，内层列表存储每篇文章的Token
        #       例如：[["我", "喜欢", "中国"], ["中国", "发展", "很快"]]
        #       注意：本方法不负责分词，不能直接将原始字符串当作已分词文本传入
        # min_freq：最低词频，默认1；普通Token出现次数低于该值时，不加入词汇表
        # stopwords：停用词集合，preprocessing=True时用于过滤停用词
        # preprocessing：是否进行预处理，默认False；True时删除部分特殊字符和停用词
        # 注意：预处理仅用于精简词汇表，不会修改原始Token序列，未被收录的Token在编码时将映射为<unk>。
        # reserved_tokens：额外保留的Token列表，默认None(可以选择性输入的"通用词汇表"，假设text本身太短词太少的话)

        # 1.初始化词频字典，用于统计每个单词的出现频率，默认词频为0
        token_freqs = defaultdict(int)
        # 2.定义需要保护的特殊Token，不参与普通文本清理
        special_tokens = {"<pad>", "<unk>", "<sos>", "<eos>"}
        # 3.遍历所有文章，进行可选预处理并统计词频
        for tokens in text:
            if preprocessing:
                # (1).删除普通Token中的标点等特殊字符，但保留特殊Token和中文、字母、数字、下划线及空白字符
                tokens = [token if token in special_tokens else re.sub(r'[^\w\s]', '', token) for token in tokens]
                # (2).删除空字符串和停用词，特殊Token和其他Token始终保留
                tokens = [token for token in tokens if token and (token in special_tokens or token not in stopwords)]
            # (3).遍历当前文章中的每个Token，出现一次就将词频加1
            for token in tokens:
                token_freqs[token] += 1
        # 4.保留额外指定的Token，并添加满足最低词频要求的普通Token
        # 特殊Token不参与普通词频筛选，由__init__统一添加
        uniq_tokens = list(reserved_tokens if reserved_tokens else [])
        uniq_tokens += [token for token, freq in token_freqs.items() if freq >= min_freq and token not in special_tokens]
        # 5.去除重复Token，保留首次出现的顺序
        uniq_tokens = list(dict.fromkeys(uniq_tokens))
        # 6.创建并返回Vocab实例
        return cls(uniq_tokens)

    def __len__(self):
        return len(self.idx_to_token)

    def __getitem__(self, token):
        return self.token_to_idx.get(token, self.unk)

    def convert_tokens_to_ids(self, tokens):
        return [self[token] for token in tokens]

    def convert_ids_to_tokens(self, indices):
        return [self.idx_to_token[index] for index in indices]

    def save_vocab(self, path):
        # 将当前Vocab实例中的词汇表保存到JSON文件
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.idx_to_token, f, ensure_ascii=False)

    @classmethod
    def read_vocab(cls, path):
        # 从JSON文件中读取词汇表，并重新构建Vocab实例
        with open(path, 'r', encoding='utf-8') as f:
            tokens = json.load(f)
        return cls(tokens)

# 七.Dataset类
class TransformerDataset(Dataset):
    def __init__(self,data):
        # 初始化数据集，将传入的数据保存在实例变量data中
        self.data = data

    def __len__(self):
        # 返回数据集的大小
        return len(self.data)

    def __getitem__(self,i):
        # 根据索引i获取数据集中的第i个样本
        return self.data[i]

# 八.collate_fn：对DataLoader取出的一个batch进行张量转换、构造预测目标和Padding
def collate_fn(examples):
    """
    参数：examples (list[list[int]])：由DataLoader从Dataset中取出的当前batch的所有样本，外层列表存储当前batch中的所有分块，内层列表存储每个分块的Token ID序列。
    例如：[[2, 4, 5, 6, 3], [2, 7, 8, 3]]
    返回值：
        seq (torch.Tensor)：模型的输入序列，维度为(batch_size, seq_len)。
        y_true (torch.Tensor)：模型的真实预测目标，维度为(batch_size, seq_len)。
    """
    # 1.将每个样本的Token ID列表转换为一维Tensor
    seq = [torch.tensor(ex) for ex in examples]
    # seq为list[torch.Tensor]，每一行对应着一个Tensor，这个Tensor存着一个样本中的所有token。

    # 2.构造自回归语言模型的真实预测目标
    # (1).ex[1:]：去掉每个样本的第一个Token，使整个序列向左移动一位
    # (2).+ [1]：在序列末尾拼接一个<unk>的Token ID，使预测目标与输入序列长度一致
    # (3).torch.tensor()：将处理后的Token ID列表转换为一维Tensor
    # 虽然仅凭seq就可以推导出y_true，但提前构造与seq逐位置对应的y_true，可以在一次前向传播后并行计算所有位置的预测损失，无需逐个Token计算，从而提高训练效率。
    # 简单来说就算算损失函数用的，并且训练时可以并行计算更快。
    y_true = [torch.tensor(ex[1:] + [1]) for ex in examples]

    # 3.对当前batch中的所有样本进行动态Padding，并合并为二维Tensor
    # pad_sequence是PyTorch提供的序列填充工具，默认使用0作为填充值，将当前batch中的所有序列补齐至该batch中的最长序列长度
    seq = pad_sequence(seq, batch_first=True)
    y_true = pad_sequence(y_true, batch_first=True)

    # 4.返回模型输入序列和真实预测目标
    # seq和y_true均为二维Tensor，维度为(batch_size, seq_len)
    return seq, y_true

# 九.PositionalEncoding：位置编码类
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=10000, batch_first=True):
        """
        创造位置编码层
        参数:
        d_model (int): 嵌入向量的维度。
        dropout (float): Dropout 概率。
        max_len (int): 序列的最大长度（注意与矩阵中的seq_len区分开来）
        """
        super().__init__()
        # 1.定义Dropout层，在词嵌入向量与位置编码相加后进行随机失活，以缓解模型过拟合。
        self.dropout = nn.Dropout(p=dropout)
        # 2.创建一个空白的编码矩阵,形状为(max_len, d_model);通过给空白的位置编码矩阵填上具体值,来构成真正的位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        # 3.接下来开始生成正弦余弦编码公式中的各个元素
        # 3.1位置索引(pos)，形状为(max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 3.2计算公式中的分母
        # 由于sin和cos公式的分母是一致的，所以只需计算出一组分母，就可给sin和cos函数通用，这组分母的数量是 d_model/2
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        # 3.3计算出正弦余弦值，并赋值给原本设置好的位置编码矩阵
        # 计算正弦位置编码: PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        # 所有行上、从0开始、每2列赋予一个sin值
        pe[:, 0::2] = torch.sin(position * div_term)
        # 计算余弦位置编码: PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        # 所有行上，从1开始，每2列赋予一个cos值
        pe[:, 1::2] = torch.cos(position * div_term)
        if batch_first:
            # 4.使用unsqueeze添加batch维度，将原本二维的结构转变为三维，形状变为 (1, max_len, d_model)
            pe = pe.unsqueeze(0)
        else:
            # 4.使用unsqueeze添加batch维度，将原本二维的结构转变为三维，形状变为 (1, max_len, d_model)
            # 5.使用transpose交换了维度，因此pe的最终结构是(max_len, 1, d_model)，这是batch_first=False下合理的结构
            pe = pe.unsqueeze(0).transpose(0, 1)  # (max_len, 1, d_model)
        # 位置编码与batch无关，对所有batch都一样;
        # 所以forward相加原始张量时会通过广播的方式复制成(batch_size, seq_len, input_dimension)或(seq_len, batch_size, input_dimension)
        # 6.将位置编码矩阵注册为模型的缓冲区，不会作为模型参数更新
        self.register_buffer('pe', pe) # 这一步相当于定义了self.pe，但规定pe不参与模型参数更新
        self.batch_first = batch_first

    def forward(self, x):
        """
        前向传播函数，给输入添加位置编码。
        参数:
        x (Tensor)：embedding后的张量。
            batch_first=True时，形状为(batch_size, seq_len, d_model)；
            batch_first=False时，形状为(seq_len, batch_size, d_model)。
        返回值:
        Tensor: 添加了位置编码的输入张量，形状不变。
        """
        # 添加位置编码，注意这里对位置编码进行了切片以匹配输入的序列长度
        # 也就是说，会根据x中的seq_len对原本设置的max_len进行裁剪
        if self.batch_first:
            # batch_first：需要截断的是中间的维度(seq_len维度)
            x = x + self.pe[:, :x.size(1), :]
        else:
            # 非batch_first：需要截断的是第一个维度
            x = x + self.pe[:x.size(0), :]
        # 应用 Dropout 并返回
        return self.dropout(x)

# 十.create_padding_mask：创建填充掩码，防止注意力机制关注Padding位置
def create_padding_mask(seq, pad_token=0):
    # seq: (batch_size, seq_len)
    # 创建一个与输入序列形状相同的布尔类型掩码
    # 普通Token对应的位置为False，Padding对应的位置为True
    # 在Transformer的布尔掩码中，True表示禁止关注，False表示允许关注
    padding_mask = seq == pad_token  # (batch_size, seq_len)
    return padding_mask

# 十一.create_look_ahead_mask：创建前瞻掩码（因果掩码），防止模型在预测时获取未来Token的信息
def create_look_ahead_mask(seq_len, start_seq=1):
    # 创建一个形状为(seq_len, seq_len)的布尔类型上三角矩阵
    # 当start_seq=1时，主对角线及其下方为False，主对角线上方为True
    # True表示禁止关注未来Token，False表示允许关注当前位置及之前的Token
    mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool),diagonal=start_seq)# 上三角矩阵
    return mask  # (seq_len, seq_len)

# 十二.DecoderOnlyTransformer：构建用于自回归语言建模和文本生成的Transformer模型，预测每个位置的下一个Token
class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size, embedding_dim,
                 dim_feedforward=256, num_head=2, num_layers=2,
                 dropout=0.1, max_len=1000, activation: str = "relu", batch_first=True):
        """
        vocab_size (int)：词汇表大小，即模型能够识别和预测的Token数量。
        embedding_dim (int)：每个Token经过Embedding后的向量维度，同时也是Transformer的d_model。
        dim_feedforward (int)：Transformer内部前馈神经网络的中间层维度。
        num_head (int)：多头注意力机制中的注意力头数，embedding_dim必须能够被num_head整除。
        num_layers (int)：Transformer解码器层的堆叠数量。
        dropout (float)：Dropout概率，用于缓解模型过拟合。
        max_len (int)：位置编码支持的最大序列长度。
        activation (str)：前馈神经网络使用的激活函数，默认relu。
        batch_first (bool)：是否将batch_size放在张量的第一个维度。
        """
        super().__init__()
        self.embedding_dim = embedding_dim  # 保存嵌入维度

        # 1.定义词嵌入层，将离散的Token ID映射为连续的、可训练的embedding向量
        # 张量形状：(batch_size, seq_len) -> (batch_size, seq_len, embedding_dim)
        self.embeddings = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        # 2.定义位置编码层，为每个Token的embedding向量添加位置信息
        # 张量形状保持不变：(batch_size, seq_len, embedding_dim)
        self.position_embedding = PositionalEncoding(embedding_dim, dropout, max_len, batch_first=batch_first)
        # 3.定义一个Transformer解码器层
        # 注意：标准Decoder-only Transformer不包含交叉注意力层，而PyTorch提供的TransformerDecoderLayer包含该结构
        decoder_layer = nn.TransformerDecoderLayer(embedding_dim, num_head, dim_feedforward, dropout, activation, batch_first=batch_first)
        # 4.将num_layers个Transformer解码器层依次堆叠，构成完整的Transformer解码器(每一层的输出作为下一层的输入，逐层提取Token之间的上下文信息)
        # 张量形状保持不变：(batch_size, seq_len, embedding_dim)
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers)
        # 5.定义全连接输出层，将解码器输出映射到词汇表大小
        # nn.Linear可以直接接收三维Tensor，并且只对最后一个维度进行线性变换，因此无需进行池化或展平操作
        # 张量形状：(batch_size, seq_len, embedding_dim) -> (batch_size, seq_len, vocab_size)
        self.output = nn.Linear(embedding_dim, vocab_size)

    def forward(self, seq, tgt_mask=None, tgt_key_padding_mask=None):
        """
        参数：
        seq (Tensor)：经过词汇表编码和Padding后的Token ID序列，形状为(batch_size, seq_len)。
        tgt_mask (Tensor)：前瞻掩码（因果掩码），形状为(seq_len, seq_len)，用于防止自注意力机制关注未来的Token。
        tgt_key_padding_mask (Tensor)：填充掩码，形状为(batch_size, seq_len)，用于防止自注意力机制关注Padding位置。
        返回值：
        log_probs (Tensor)：每个位置对词汇表中所有Token的预测对数概率，形状为(batch_size, seq_len, vocab_size)。
        注意：以下张量维度均以batch_first=True为例，当前模型尚未完整支持batch_first=False。
        """
        # 1.创建掩码
        # (1).创建填充掩码，防止自注意力机制关注Padding位置
        # 普通Token对应的位置为False，Padding对应的位置为True
        # tgt_key_padding_mask的形状为(batch_size, seq_len)
        if tgt_key_padding_mask is None:
            tgt_key_padding_mask = create_padding_mask(seq)
        # (2).创建前瞻掩码
        if tgt_mask is None:
            tgt_mask = create_look_ahead_mask(seq.size(1)).to(seq.device)
            # create_padding_mask() 不需要.to(seq.device)这样修改，因为它直接通过 seq == pad_token 进行计算，结果自然与seq位于同一设备。
        # 2.通过词嵌入层将输入的Token ID转换为embedding向量
        # 张量形状：(batch_size, seq_len) -> (batch_size, seq_len, embedding_dim)
        seq = self.embeddings(seq)
        # 3.为embedding向量添加位置编码，使模型能够感知Token在序列中的先后顺序
        # 张量形状保持不变：(batch_size, seq_len, embedding_dim)
        seq = self.position_embedding(seq)
        # 4.将添加位置编码后的序列输入多层Transformer解码器
        # PyTorch提供的nn.TransformerDecoderLayer包含自注意力层和交叉注意力层，而标准Decoder-only Transformer不包含交叉注意力层。
        # 为了继续使用PyTorch提供的解码器结构，这里将seq同时作为tgt和memory传入，并为两个注意力层分别设置前瞻掩码和填充掩码，防止未来信息泄露和Padding干扰。
        # 由于tgt和memory均为同一个seq，因此两层注意力可以共用同一份前瞻掩码和填充掩码。
        # 张量形状保持不变：(batch_size, seq_len, embedding_dim)
        output = self.transformer(tgt=seq, memory=seq
                                  , tgt_mask=tgt_mask
                                  , tgt_key_padding_mask=tgt_key_padding_mask
                                  , memory_mask=tgt_mask
                                  , memory_key_padding_mask=tgt_key_padding_mask)
        # 5.通过全连接输出层，将每个Token对应的隐藏向量映射到整个词汇表
        # 此时每个样本中的每个Token位置都会产生vocab_size个预测分数（Logits），分别对应词汇表中的所有Token
        # 张量形状：(batch_size, seq_len, embedding_dim) -> (batch_size, seq_len, vocab_size)
        output = self.output(output)  # 将解码器输出映射到词汇表大小
        # 6.对最后一个维度（vocab_size维度）执行Log Softmax，将预测分数转换为对数概率
        # F.log_softmax等价于先执行Softmax再取自然对数，但具有更好的数值稳定性
        # 后续可以配合nn.NLLLoss和collate_fn中构造的y_true，并行计算所有位置的预测损失
        # 张量形状保持不变：(batch_size, seq_len, vocab_size)
        log_probs = F.log_softmax(output, dim=-1)  # 计算Log Softmax以获取对数概率
        # 7.返回序列中每个位置对下一个Token的预测对数概率
        return log_probs  # 返回log概率分布

# 十三.print_gpu_status：GPU状态监控
def print_gpu_status():
    # 获取所有 GPU 的状态
    gpus = GPUtil.getGPUs()
    for gpu in gpus:
        print(f"GPU ID: {gpu.id}")
        print(f"GPU Name: {gpu.name}")
        print(f"使用率: {gpu.load * 100:.2f}%")
        print(f"显存使用量: {gpu.memoryUsed}MB")
        print(f"显存总量: {gpu.memoryTotal}MB")
        print(f"显存占用率: {gpu.memoryUtil * 100:.2f}%")
        print(f"温度: {gpu.temperature}°C")
        print("-" * 30)

def main():
    # 1.设置数据文件夹路径
    PATH = Path.cwd() / "DLdata"
    # 2.读取原始训练集和测试集
    train_data = pd.read_csv(PATH / "cnews.train.txt", sep="\t", names=["label", "content"])
    test_data = pd.read_csv(PATH / "cnews.test.txt", sep="\t", names=["label", "content"])
    # 3.查看数据集的基本信息
    # (1).查看训练集前5行
    # print(train_data.head())
    #   label                                            content
    # 0    体育  马晓旭意外受伤让国奥警惕 无奈大雨格外青睐殷家军记者傅亚雨沈阳报道 来到沈阳，国奥队依然没有...
    # 1    体育  商瑞华首战复仇心切 中国玫瑰要用美国方式攻克瑞典多曼来了，瑞典来了，商瑞华首战求3分的信心也...
    # (2).按 label 分组，统计每个类别的非空 content 数量
    # print(train_data.groupby("label").count())
    # label     content
    # 体育        5000
    # 娱乐        5000
    # ...

    # 4.对训练集和测试集进行分层随机抽样
    # (1).训练集抽样并保存为txt文件
    sampled_df = train_data.groupby('label').sample(n=500, random_state=1424).reset_index(drop=True)
    output_file_path = PATH / "cnews_train_sampled.txt"
    with open(output_file_path, 'w', encoding='utf-8') as f:
        for index, row in sampled_df.iterrows():
            f.write(f"{row['label']}\t{row['content']}\n")
    print(f"Sampled data saved to {output_file_path}")
    # (2).测试集抽样并保存为txt文件
    sampled_df = test_data.groupby('label').sample(n=500, random_state=1424).reset_index(drop=True)
    output_file_path = PATH / "cnews_test_sampled.txt"
    with open(output_file_path, 'w', encoding='utf-8') as f:
        for index, row in sampled_df.iterrows():
            f.write(f"{row['label']}\t{row['content']}\n")
    print(f"Sampled data saved to {output_file_path}")

    # 5.读取抽样后的训练集
    file_path = PATH / "cnews_train_sampled.txt"
    data = read_file(file_path)
    # 调用read_file()读取TXT文件，仅提取content列，忽略label列
    # 返回list[str]，每行对应一篇文章的文本内容

    # 6.解决句子长度差异太大问题
    # 法一：按照文本字符长度筛选训练集
    # 保留字符长度大于300且小于3000的文章，不符合长度要求的文章直接丢弃，返回筛选后的文本列表
    # filtered_data = filter_sentences_by_length(data, 300, 3000)
    # 法二：重组
    # (1).分词(重组之前，要先进行分词)
    # data_split为list[list[str]]，外层列表存储所有文章，内层列表存储每篇文章的词语
    # 例如：[['第一篇文章的词1', '词2', ...], ['第二篇文章的词1', '词2', ...], ...]
    data_split = [jieba.lcut(sentence) for sentence in data]
    # (2).为现有的句子添加起始符号<sos>和终止符号<eos>
    # processed_data为list[list[str]]，外层列表存储所有文章，内层列表存储添加了起始符号和终止符号的词语序列
    # 例如：[['<sos>', '第一篇文章的词1', '词2', ..., '<eos>'], ['<sos>', '第二篇文章的词1', '词2', ..., '<eos>'], ...]
    processed_data = []
    for content in data_split:
        # <sos>表示一篇文章的开始，<eos>表示一篇文章的结束
        # processed_data仍为list[list[str]]，每篇文章的词语列表前后分别增加一个特殊Token
        # 例如：[['<sos>', '词1', '词2', '<eos>'], ['<sos>', '词1', '词2', '<eos>'], ...]
        content = ["<sos>"] + content + ["<eos>"]
        processed_data.append(content)
    # (3).重新分块
    chunks = merge_and_chunk(processed_data, 512)
    # chunks为list[list[str]]，每个子列表对应一个分块，最多包含512个Token
    # 重新分块的目的：统一训练样本seq_len的长度，减少Padding带来的无效计算和显存开销，提高训练效率。
    # 缺点：
    # ①.重新分块可能在文章中间切断，导致原有上下文信息丢失。
    # ②.不同文章之间通常不存在语义关联，虽然模型可以根据<eos>预测下一个<sos>，但上一篇文章的上下文通常无法为下一篇文章的起始词提供有效的语义信息，可能增加模型学习的难度。
    # ③.<sos>和<eos>仅用于标记文章边界，无法阻止不同文章之间的注意力交互，可能造成语义干扰。
    # 因此，这种方法本质上是以牺牲部分上下文连续性和语义合理性为代价，换取更高的训练效率。

    # 7.读取并合并本地停用词文件，返回set集合
    stopwords_set = merge_stopwords()

    # 8.根据分块后的Token构建词汇表，启用预处理并过滤停用词
    vocab = Vocab.build(chunks, min_freq=1, stopwords=stopwords_set, preprocessing=True)
    # 将训练使用的词汇表保存到本地，方便后续模型测试时直接加载
    vocab.save_vocab("Decoder_vocab.json")
    ordinal_token = []
    # ordinal_token为list[list[int]]，外层列表存储所有重新分块后的训练样本，内层列表存储每个分块经过词汇表编码后的Token ID序列。
    # 除最后一个分块可能不足512个Token外，其余分块长度均为512。
    for tokens in chunks:
        ordinal_token.append(vocab.convert_tokens_to_ids(tokens))

    # 9.定义超参数
    batch_size = 16
    vocab_size = len(vocab)
    embedding_dim = 128  # input_dimension为128
    seq_len = 512
    num_epochs = 30
    num_head = 2
    lr = 0.05
    patience = 5  # 提前停止的耐心值，连续5个epoch的平均损失未下降则停止训练

    # 10.构建Dataset和DataLoader
    dataset = TransformerDataset(ordinal_token)
    dataloader = DataLoader(dataset,batch_size=batch_size,collate_fn=collate_fn)
    # 11.初始化Decoder-only Transformer模型
    model = DecoderOnlyTransformer(vocab_size, embedding_dim, max_len = seq_len, num_head = num_head, batch_first=True)
    # 12.设置模型训练设备，并将模型移动至指定设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    # 13.定义Adam优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # 14.定义损失函数
    criterion = nn.NLLLoss()
    # 15.设置训练模式
    model.train()
    # 16.开始训练循环
    # loss_records:用于保存每个epoch的平均损失
    loss_records = []
    # best_loss:用于记录历史最低的平均损失，初始化为正无穷大
    best_loss = float('inf')
    # best_epoch:用于记录历史最低平均损失对应的epoch
    best_epoch = 0
    # patience_counter:用于记录连续未出现更低平均损失的epoch数量
    patience_counter = 0
    for epoch in range(num_epochs):
        # total_loss:用于保存当前epoch的累计损失
        total_loss = 0
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(device), targets.to(device)
            # 正向传播
            outputs = model(inputs)
            # 计算损失
            loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # 累计损失
            total_loss += loss.item()
            if (batch_idx + 1) % 50 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx+1}/{len(dataloader)}, Loss: {loss.item()}")
            # 每个batch后删除不需要的变量，释放GPU内存
            del inputs, targets, outputs, loss
            # 通常不需要在每个Batch后释放空闲缓存显存
            # torch.cuda.empty_cache()
        average_loss = total_loss / len(dataloader)
        loss_records.append(average_loss)
        print_gpu_status()
        print(f"Epoch {epoch + 1} completed, Average Loss: {average_loss}, best_loss: {best_loss:.6f}")

        # 提前停止机制
        # (1).如果当前epoch的平均损失低于历史最低损失，则更新最优记录并保存模型权重
        if average_loss < best_loss:
            best_loss = average_loss
            best_epoch = epoch + 1
            patience_counter = 0 # 损失出现改善，将连续未改善的epoch计数器重新置零
            # 使用固定的文件名保存模型权重，每次保存都会覆盖之前的最优权重，因此最终只保留历史平均损失最低的模型权重
            torch.save(model.state_dict(), 'Decoder_best_weights.pth')
            print(f"Best model saved! Epoch: {best_epoch}, Loss: {best_loss:.6f}")
        # (2).如果当前epoch的平均损失未低于历史最低损失，则将计数器加1
        else:
            patience_counter += 1
            print(f"Early Stopping Counter: {patience_counter}/{patience}")
        # (3).如果连续未改善的epoch数量达到patience，则提前结束训练
        if patience_counter >= patience:
            print(f"Early stopping triggered at Epoch {epoch + 1}")
            break
    print("Training completed.")
    print(f"Best Epoch: {best_epoch}, Best Loss: {best_loss:.6f}")

# 十四.top_k_sampling：根据Top-K采样策略，从模型的预测结果中随机采样下一个Token
def top_k_sampling(logits, top_k=10, temperature=0.8,
                   forbidden_token_ids=(0, 1, 2)):
    """
    从模型的预测分数中进行Top-K采样，返回采样得到的Token ID。
    参数：
        logits (Tensor)：模型输出的预测分数，形状为(1, seq_len, vocab_size)。
                         当前模型实际返回的是Log Softmax计算后的对数概率。
        top_k (int)：仅从预测分数最高的K个Token中进行随机采样。
        temperature (float)：采样温度，用于控制文本生成的随机性，必须大于0。
        forbidden_token_ids (tuple)：禁止生成的特殊Token ID，默认屏蔽<pad>、<unk>和<sos>。
    返回值：
        int：被随机采样选中的Token在原始词汇表中的ID。
    注意：当前函数仅支持batch_size=1的单句文本生成。
    """
    # 1.检查采样参数是否合法
    if temperature <= 0:
        raise ValueError("temperature必须大于0")
    if top_k <= 0:
        raise ValueError("top_k必须大于0")
    if logits.size(0) != 1:
        raise ValueError("当前函数仅支持batch_size=1的单句文本生成")

    # 2.获取模型最后一个时间步的预测结果
    # 因为最后一个位置对应的是对下一个尚未生成的Token的预测
    # 由于当前函数仅支持单句文本生成，因此直接消除batch维度
    # 张量形状：(1, seq_len, vocab_size) -> (vocab_size,)
    logits = logits[0, -1, :]

    # 3.禁止模型生成填充符、未知词和起始符
    # 将<pad>、<unk>和<sos>对应的预测分数设置为负无穷
    # 使其经过后续Softmax计算后的概率为0，从而无法被随机采样选中
    for token_id in forbidden_token_ids:
        logits[token_id] = float("-inf")

    # 4.通过Temperature调整预测概率分布
    # temperature必须大于0，通过除法改变各Token预测分数之间的差距
    # temperature小于1：扩大分数差距，使概率分布更加集中，降低随机性
    # temperature等于1：不改变预测分数
    # temperature大于1：缩小分数差距，使概率分布更加平缓，提高随机性
    logits = logits / temperature

    # 5.进行Top-K筛选，获取预测分数最高的K个Token及其对应的索引
    # min用于防止top_k超过词汇表大小
    # top_k_logits和top_k_indices的形状均为(k,)
    top_k_logits, top_k_indices = torch.topk(logits, k=min(top_k, logits.size(-1)), dim=-1)

    # 6.将Top-K筛选后的对数分数转换为普通概率，并重新归一化
    # 使保留下来的K个Token的概率之和为1，用于后续随机采样
    # 模型forward返回的是Log Softmax计算后的对数概率，而不是普通概率。
    # 此外，经过特殊Token屏蔽、Temperature缩放和Top-K筛选后，
    # 原有概率分布已经发生改变，因此需要通过Softmax重新归一化。
    # probabilities的形状为(k,)
    probabilities = F.softmax(top_k_logits, dim=-1)

    # 7.根据概率分布随机采样一个Token
    # multinomial返回的是被抽中Token在Top-K候选列表中的位置索引，而不是该Token在原始词汇表中的ID。
    # 张量形状：(k,) -> (1,)
    sampled_index = torch.multinomial(probabilities, num_samples=1)

    # 8.根据候选位置索引获取原始词汇表中的真实Token ID，并转换为Python整数
    next_token_id = top_k_indices[sampled_index].item()
    return next_token_id

# 十五.generate_sequence：通过自回归方式逐个生成Token，构建完整的Token ID序列
def generate_sequence(model, initial_input, eos_token_id=3,
                      max_length=100, top_k=10, device=None,
                      seq_len=512, temperature=0.8,
                      forbidden_token_ids=(0, 1, 2)):
    """
    参数：
        model (nn.Module)：已经完成训练并加载模型权重的语言模型。
        initial_input (list[int])：用户输入文本经过词汇表编码后的Token ID列表。
        eos_token_id (int)：结束符<eos>对应的Token ID。
        max_length (int)：最多生成的新Token数量，不包含用户输入的Token。
        top_k (int)：Top-K采样中保留的候选Token数量。
        device (torch.device或str)：模型推理使用的设备。
        seq_len (int)：模型支持的最大输入序列长度。
        temperature (float)：采样温度，控制文本生成的随机性。
        forbidden_token_ids (tuple)：禁止模型生成的特殊Token ID。
    返回值：
        list[int]：包含原始输入和模型新生成Token的完整Token ID列表。
    """
    # 1.设置模型为评估模式，关闭Dropout等训练时使用的机制
    model.eval()

    # 2.如果未指定运行设备，则直接获取模型当前所在的设备
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 3.初始化生成序列
    # 使用list()复制原始输入列表，避免后续append操作修改initial_input
    generated_seq = list(initial_input)

    # 4.关闭梯度计算，减少推理过程中的显存开销
    with torch.no_grad():
        # 5.自回归生成，每次循环预测一个新的Token
        for _ in range(max_length):
            # (1).截取最近的seq_len个Token，防止超过位置编码的最大长度
            input_ids = generated_seq[-seq_len:]
            # (2).将Token ID列表转换为Tensor，添加batch维度(输入到模型transformer里必须是三维数据)，并移动至指定设备
            # 张量形状：(当前序列长度,) -> (1, 当前序列长度)
            input_seq = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
            # (3).将当前序列输入模型，预测下一个Token
            # 模型与训练时一样，仍然会为输入序列中的每个Token位置输出预测结果
            # 但自回归生成时，只需要最后一个位置的预测结果，因为该位置可以根据当前输入窗口中的全部上下文预测下一个Token
            # log_probs形状：(1, 当前序列长度, vocab_size)
            log_probs = model(input_seq)
            # (4).使用Top-K采样策略，从log_probs中随机采样下一个Token
            next_token = top_k_sampling(log_probs, top_k=top_k, temperature=temperature, forbidden_token_ids=forbidden_token_ids)
            # (5).将新生成的Token添加到序列末尾
            # 下一次循环时，新生成的Token也会作为模型的输入
            generated_seq.append(next_token)
            # (6).如果生成了<eos>结束符，则停止本次文本生成
            if next_token == eos_token_id:
                break
    # 6.返回包含原始输入和新生成Token的完整序列
    return generated_seq

# 十六.one_sentence_tokens_to_ids：对单句文本进行分词并转换为Token ID
def one_sentence_tokens_to_ids(sentence, vocab_table):
    """
    参数：
        sentence (str)：需要进行编码的单句文本。
        vocab_table (Vocab)：训练时构建并保存的词汇表。
    返回值：
        list[int]：单句文本经过词汇表编码后的Token ID列表。
    注意：该函数只接受单个字符串，不接受列表或嵌套列表。
    """
    # 1.检查输入是否为字符串
    if not isinstance(sentence, str):
        raise TypeError("当前函数只能接受单个字符串")
    # 2.使用jieba对输入文本进行分词
    test_split = jieba.lcut(sentence)
    # 3.为输入文本添加起始符号<sos>
    # 训练阶段需要同时添加<sos>和<eos>，因为训练数据是完整文本；推理阶段只添加<sos>，因为用户输入的是等待模型续写的文本。
    # <eos>应当由模型自行预测生成，并作为自回归生成的停止条件。
    content = ["<sos>"] + test_split
    # 4.直接使用训练时构建的词汇表进行编码
    return vocab_table.convert_tokens_to_ids(content)

# 十七.one_sentence_ids_to_tokens：将Token ID序列还原为文本，并过滤特殊Token
def one_sentence_ids_to_tokens(content, vocab_table):
    """
    参数：
        content (list[int])：需要解码的Token ID列表。
        vocab_table (Vocab)：训练时构建并保存的词汇表。
    返回值：
        str：完成解码并过滤特殊Token后的文本。
    """
    # 1.使用词汇表将Token ID转换回原始Token
    content = vocab_table.convert_ids_to_tokens(content)
    # 2.定义需要从最终生成文本中删除的特殊Token
    remove_tokens = {"<pad>", "<sos>", "<eos>", "<unk>"}
    # 3.过滤特殊Token，并将剩余Token拼接成完整文本
    result = "".join([
        token for token in content if token not in remove_tokens
    ])
    # 4.返回生成的文本
    return result

# 十八.one_sentence_test：封装单句文本的编码、自回归生成和解码流程
def one_sentence_test(sentence, vocab_table, model,
                      top_k=10, temperature=0.8,
                      max_length=100, seq_len=512, device=None):
    """
    参数：
        sentence (str)：用户输入的待续写文本。
        vocab_table (Vocab)：训练时构建并保存的词汇表。
        model (nn.Module)：已经加载模型权重的语言模型。
        top_k (int)：Top-K采样中保留的候选Token数量。
        temperature (float)：采样温度。
        max_length (int)：最多生成的新Token数量。
        seq_len (int)：模型支持的最大输入序列长度。
        device (torch.device或str)：模型推理使用的设备。
    返回值：
        str：模型新生成的文本，不包含用户原始输入。
    """
    # 1.将用户输入的文本转换为Token ID列表
    content = one_sentence_tokens_to_ids(sentence, vocab_table)
    # 2.调用generate_sequence函数进行自回归文本生成
    generate_seq = generate_sequence(
        model=model,
        initial_input=content,
        eos_token_id=vocab_table["<eos>"],
        max_length=max_length,
        top_k=top_k,
        device=device,
        seq_len=seq_len,
        temperature=temperature,
        forbidden_token_ids=(
            vocab_table["<pad>"],
            vocab_table["<unk>"],
            vocab_table["<sos>"]
        )
    )
    # 3.generate_sequence返回的序列同时包含原始输入和新生成的Token
    # 因此通过切片去除用户原始输入，只保留模型新生成的Token
    generated_ids = generate_seq[len(content):]
    # 4.将模型新生成的Token ID还原为文本并返回
    return one_sentence_ids_to_tokens(generated_ids, vocab_table)

def test():
    # 1.加载训练时保存的词汇表
    vocab = Vocab.read_vocab("Decoder_vocab.json")

    # 2.定义模型超参数，必须与训练时保持一致
    vocab_size = len(vocab)
    embedding_dim = 128
    seq_len = 512
    num_head = 2

    # 3.定义文本生成相关超参数
    max_new_tokens = 100  # 单次最多生成100个新Token
    temperature = 0.8     # 采样温度，控制生成结果的随机性
    top_k = 10            # 仅从预测分数最高的10个Token中进行采样

    # 4.设置模型运行设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 5.初始化模型，模型结构必须与训练时保持一致
    model = DecoderOnlyTransformer(vocab_size, embedding_dim, max_len=seq_len, num_head=num_head, batch_first=True)

    # 6.加载训练完成后保存的最优模型权重
    checkpoint_path = "Decoder_best_weights.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)

    # 7.设置评估模式，关闭Dropout等训练时使用的机制
    model.eval()
    print("模型加载成功！")
    print("请输入文本，输入exit退出测试。")

    # 8.通过循环实现人工交互测试
    while True:
        # (1).接收用户输入
        text = input("\n用户：")
        if text.strip().lower() == "exit":
            break
        if not text.strip():
            continue
        # (2).调用单句文本测试函数，完成编码、自回归生成和解码
        generated_text = one_sentence_test(
            sentence=text,
            vocab_table=vocab,
            model=model,
            top_k=top_k,
            temperature=temperature,
            max_length=max_new_tokens,
            seq_len=seq_len,
            device=device
        )
        # (3).输出模型新生成的文本
        print(f"模型：{generated_text}")

if __name__=="__main__":
    # main()    # 模型训练
    test()    # 模型测试