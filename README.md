# Transformer From Scratch (PyTorch + SCAN)

从零逐模块手写实现经典 Encoder-Decoder **Transformer**（对照原论文 *Attention Is All You Need*, Vaswani et al., 2017），并在 **SCAN（自然语言指令 → 机器人底层动作序列）** 任务上完成端到端训练与自回归贪心解码验证。

---

## 目录结构

```text
.
├── transformer.py      # 从零实现的完整 Encoder-Decoder Transformer 模型
├── train_scan.py       # SCAN 数据集加载、NoamLR 训练循环与批量贪心解码评估
├── requirements.txt    # 依赖清单
├── .gitignore          # 忽略本地缓存、数据集与模型权重
└── README.md
```

---

## 模型结构与实现亮点

完全采用纯 PyTorch 原生组件实现（未调用 `nn.Transformer` 封装），整体数据流对应原论文 Figure 1（Post-LN 结构）：

```text
Source Tokens (B, L_src)
  └─▶ TokenEmbedding (×√d_model) ─▶ PositionEncoding (+Dropout)
        └─▶ N × EncoderLayer (Self-Attn + FFN, Post-LN) ─▶ memory

Target Tokens (B, L_tgt)
  └─▶ TokenEmbedding (×√d_model) ─▶ PositionEncoding (+Dropout)
        └─▶ N × DecoderLayer (Masked Self-Attn + Cross-Attn + FFN, Post-LN)
              └─▶ Generator Linear (d_model ─▶ tgt_vocab_size)
```

### 核心模块清单（`transformer.py`）

| 模块 | 职责说明 |
| :--- | :--- |
| `TokenEmbedding` | 词嵌入查表并乘以 $\sqrt{d_{\text{model}}}$ 缩放，支持 `padding_idx` |
| `PositionEncoding` | 正余弦绝对位置编码，使用 `register_buffer` 注册，兼容奇偶 `d_model` 并含越界检查 |
| `attention` | 缩放点积注意力，兼容 bool / 0-1 整型 mask 与注意力权重 Dropout |
| `MultiHeadAttention` | 线性投影、多头拆分/拼接与输出投影 $W_O$，同时兼容 3D / 4D mask |
| `PositionwiseFeedForward` | 逐位置两层前馈网络 `Linear -> ReLU -> Dropout -> Linear` |
| `SublayerConnection` | 通用 Post-LN 残差封装：`LayerNorm(x + Dropout(Sublayer(x)))` |
| `EncoderLayer` / `DecoderLayer` | 编码器层（Self-Attn + FFN）与解码器层（Masked Self-Attn + Cross-Attn + FFN） |
| `Encoder` / `Decoder` / `Transformer` | 多层堆叠、Padding / Causal Mask 生成、`encode()` / `decode()` 独立推理接口与 Xavier 初始化 |

**关键细节处理**：
- `_reset_parameters()` 在 Xavier Uniform 初始化后，会重新将 `nn.Embedding` 的 `padding_idx` 行置零，防止 `<pad>` 初始向量被覆盖。
- 推理阶段使用 `encode()` 一次编码并复用 `memory`，配合 `greedy_decode_batch()` 实现全 batch 并行自回归解码。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载 SCAN 数据集

```bash
git clone --depth 1 https://github.com/brendenlake/SCAN.git data/SCAN
```

### 3. 启动训练与评估

```bash
python train_scan.py --epochs 20
```

常用参数可按需覆盖：

```bash
python train_scan.py \
  --data_dir data/SCAN \
  --epochs 20 \
  --batch_size 128 \
  --d_model 128 \
  --num_layers 3 \
  --heads 4 \
  --d_ff 256
```

训练过程中会自动在测试集上计算 **Exact Match（整条动作序列完全一致率）** 与 **Token Accuracy**，并将最优权重保存为 `scan_transformer.pt`。

---

## SCAN 任务适配配置与实测结果

### 数据集概况（`simple_split`）

- **任务定义**：将英文导航指令翻译为底层离散动作序列（6 种基础动作：`I_WALK`、`I_RUN`、`I_JUMP`、`I_LOOK`、`I_TURN_LEFT`、`I_TURN_RIGHT`）
- **样本规模**：训练集 `16,728` 条 / 测试集 `4,182` 条
- **词表与长度**：`src_vocab = 17`、`tgt_vocab = 10`（含 `<pad>/<bos>/<eos>/<unk>`）；最大源长 `9`，最大目标长 `48`

### 适配超参数

| 超参数 | 数值 | 说明 |
| :--- | :--- | :--- |
| `d_model` | `128` | 相对论文 Base（512）大幅缩小以适配小词表、避免过拟合 |
| `num_layers` | `3` | Encoder / Decoder 各 3 层 |
| `heads` (`h`) | `4` | 每头维度 `d_k = 32` |
| `d_ff` | `256` | FFN 中间隐层维度 |
| `dropout` | `0.1` | 子层与位置编码 Dropout |
| `max_len` | `128` | 位置编码最大支持长度 |
| Optimizer / LR | `Adam + NoamLR` | `betas=(0.9, 0.98)`，`warmup_steps=800`，`lr_factor=0.5`，梯度裁剪 `1.0` |
| **总参数量** | **`998,538`** | 约 1M 参数 |

### 实测评估指标

- **测试环境**：NVIDIA GeForce RTX 4070 Laptop GPU，PyTorch `2.11.0+cu128`，`epochs = 20`，`batch_size = 128`
- **Test Exact Match（整句完全匹配率）**：**`97.85%`（`4,092 / 4,182`）**
- **Test Token Accuracy**：**`99.86%`**

### 测试集自回归预测样例

```text
[OK] IN  : jump left and look around right
     OUT : I_TURN_LEFT I_JUMP I_TURN_RIGHT I_LOOK I_TURN_RIGHT I_LOOK I_TURN_RIGHT I_LOOK I_TURN_RIGHT I_LOOK

[OK] IN  : turn right twice after jump left
     OUT : I_TURN_LEFT I_JUMP I_TURN_RIGHT I_TURN_RIGHT

[OK] IN  : run right after turn left twice
     OUT : I_TURN_LEFT I_TURN_LEFT I_TURN_RIGHT I_RUN

[OK] IN  : walk right after turn around right twice
     OUT : I_TURN_RIGHT I_TURN_RIGHT I_TURN_RIGHT I_TURN_RIGHT I_TURN_RIGHT I_TURN_RIGHT I_TURN_RIGHT I_TURN_RIGHT I_TURN_RIGHT I_WALK
```
