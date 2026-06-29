"""
config.py  ——  训练框架全局配置
所有模块通过  from config import cfg  统一访问。
修改此文件即可切换模型、损失、优化器、调度器等，train.py 无需动。
"""

import os


class Config:

    # ==================================================================
    #  1. 数据路径
    # ==================================================================
    DATA_ROOT  = r"data/L4S"                           # 修改为实际路径
    IMG_DIR    = os.path.join(DATA_ROOT, "img")
    LABEL_DIR  = os.path.join(DATA_ROOT, "label")      # RGB 标签（palette2index.py 输入）
    INDEX_DIR  = os.path.join(DATA_ROOT, "index")      # 单通道索引图（训练读取）
    TRAIN_TXT  = os.path.join(DATA_ROOT, "train.txt")
    VAL_TXT    = os.path.join(DATA_ROOT, "val.txt")
    TEST_TXT   = os.path.join(DATA_ROOT, "test.txt")

    # ==================================================================
    #  2. 类别定义
    #     标签文件必须为单通道索引图（index/ 目录，由 palette2index.py 生成）。
    #     换数据集时只需修改 PALETTE 和 CLASSES 两个列表，其他模块自动适配。
    #
    #     PALETTE[i]  = 第 i 类的 [R, G, B] 颜色 → test.py / predict.py 输出彩色图用
    #     CLASSES[i]  = 第 i 类的人类可读名称 → 日志 / 指标报告用
    #     NUM_CLASSES  = len(PALETTE) → 模型输出通道数自动确定
    #
    #     示例：滑坡二分类
    #       PALETTE  = [[0,0,0], [255,0,0]]       # 背景黑色, 滑坡红色
    #       CLASSES  = ["background", "landslide"]
    #
    #     示例：道路提取五分类
    #       PALETTE  = [[255,255,255], [0,0,0], [255,0,0], [0,255,0], [0,0,255]]
    #       CLASSES  = ["bg", "road", "building", "tree", "car"]
    # ==================================================================
    PALETTE = [
        [0,   0,   0],    # 0: 背景
        [255, 0,   0],    # 1: 滑坡
    ]
    CLASSES = ["background", "landslide"]
    NUM_CLASSES = len(PALETTE)              # 自动计算，无需手动修改

    @property
    def PALETTE_TUPLES(self):
        """调色板的 tuple 格式，供 colorize_mask 等可视化函数直接使用"""
        return [tuple(rgb) for rgb in self.PALETTE]

    # ==================================================================
    #  3. 图像预处理
    # ==================================================================
    IMG_SIZE = (128,128)               # (H, W)
    IN_CHANNELS = 14                     # 输入通道数（RGB=3）

    # ---- 预处理流水线 ----
    # 阶段1: MinMax 归一化（将每个通道缩放到 [0, 1]）
    #   x' = (x - min) / (max - min)
    #   如果不需要 MinMax，设为 None
    #   格式: [[min_ch1, max_ch1], [min_ch2, max_ch2], ...]
    #   示例 (RGB):     MINMAX_RANGES = [[0, 255], [0, 255], [0, 255]]
    #   示例 (多波段):   MINMAX_RANGES = [[0, 1], [0, 1], ..., [0, 10000], ...]
    MINMAX_RANGES = [
    [0.000000, 3.111136],
    [0.000000, 19.761549],
    [0.000000, 31.551830],
    [0.000000, 33.160149],
    [0.000000, 12.812408],
    [0.000000, 7.673794],
    [0.000000, 7.408016],
    [0.000000, 8.312891],
    [0.000000, 5.101800],
    [0.000000, 60.235146],
    [0.000000, 6.258621],
    [0.000000, 21.442421],
    [0.000000, 4.040945],
    [0.000000, 5.121427],
]  # 使用时必须根据数据集手动配置

    # 阶段2: Z-Score 标准化（将每个通道标准化到 N(0,1)）
    #   x' = (x - mean) / std
    #   每个通道的均值和标准差，长度必须等于 IN_CHANNELS
    MEAN = [-0.4914, -0.3074, -0.1277, -0.0625, 0.0439, 0.0803, 0.0644, 0.0802, 0.3000, 0.4082, 0.0823, 0.0516, 0.3338, 0.7819]  # 示例: ImageNet 均值
    STD  = [0.9325, 0.8775, 0.8860, 0.8869, 0.8857, 0.8418, 0.8354, 0.8491, 0.9061, 1.6072, 0.8848, 0.9232, 0.9018, 1.2913]  # 示例: ImageNet 标准差

    # 预处理开关（可选）
    PREPROCESS = {
        "minmax":   True,  # 是否启用 MinMax 归一化（需先配置 MINMAX_RANGES）
        "zscore":   True,   # 是否启用 Z-Score 标准化（需先配置 MEAN, STD）
    }

    # ==================================================================
    #  4. 模型选择
    #     内置: unet | resnet34_unet | deeplabv3plus
    #     自定义: 将模型文件放入 models/ 目录，类名用 __model_name__ 属性声明，
    #             然后在此处填写对应名称，框架自动发现，无需修改任何其他文件。
    # ==================================================================
    MODEL_NAME = "resnet34_unet"

    # ---- 模型专属超参数字典（每个模型读取自己 key 下的参数）----
    # 新增模型时在此嵌套字典中添加对应 key 即可，不污染顶层命名空间
    MODEL_PARAMS = {
        "unet": {
            "base_features":      64,    # 第一层特征图数量
            "bilinear":           True,  # True=双线性上采样 False=转置卷积
        },
        "resnet34_unet": {
            "bilinear":         True,  # True=双线性上采样 False=转置卷积
            "decode_channels":  64,    # 解码器统一通道数
            "dropout":          0.1,   # seg_head dropout 概率
            "pretrained":       False,  # 是否使用 ImageNet 预训练权重
        },
        "deeplabv3plus": {
            "backbone":           "resnet50",  # timm 模型名: resnet50 / resnet101
            "output_stride":      16,           # 8 或 16
            "pretrained":         True,         # 是否使用 ImageNet 预训练权重
        },
        "dual_resnet34_unet": {
            "en1":              [0, 11],      # encoder1 接收通道
            "en2":              [12, 13],      # encoder2 接收通道
            "bilinear":         True,         # True=双线性上采样 False=转置卷积
            "decode_channels":  64,           # 解码器统一通道数
            "dropout":          0.1,          # seg_head dropout 概率
        },
    }

    def get_model_params(self) -> dict:
        """获取当前模型的专属超参数，找不到时返回空 dict"""
        return self.MODEL_PARAMS.get(self.MODEL_NAME.lower(), {})

    # ==================================================================
    #  5. 损失函数
    #     可选: "ce" | "dice" | "combined" | "focal" | "tversky"
    #            | "lovasz" | "boundary"
    # ==================================================================
    LOSS_NAME     = "combined"          # 切换损失函数

    # combined = CE_WEIGHT * CE + DICE_WEIGHT * Dice
    CE_WEIGHT     = 0.5
    DICE_WEIGHT   = 0.5

    # focal loss
    FOCAL_ALPHA   = 0.25
    FOCAL_GAMMA   = 2.0

    # tversky loss
    TVERSKY_ALPHA = 0.3                 # FP 惩罚权重
    TVERSKY_BETA  = 0.7                 # FN 惩罚权重（滑坡漏检更严重时增大）

    # 各类别权重（None=不加权），处理严重不平衡时设置
    # 例: CLASS_WEIGHTS = [1.0, 8.0]
    CLASS_WEIGHTS = None

    # label smoothing（CE系列有效，0=关闭）
    LABEL_SMOOTHING = 0.0

    # ==================================================================
    #  6. 优化器
    #     可选: "adam" | "adamw" | "sgd" | "rmsprop"
    # ==================================================================
    OPTIMIZER    = "adamw"              # 切换优化器

    LR           = 1e-4
    WEIGHT_DECAY = 1e-4
    MOMENTUM     = 0.9                  # SGD / RMSprop
    NESTEROV     = True                 # SGD Nesterov

    # ==================================================================
    #  7. 学习率调度器
    #     可选: "cosine" | "step" | "poly" | "warmup_cosine" | "none"
    # ==================================================================
    LR_SCHEDULER   = "warmup_cosine"    # 切换调度器

    # cosine / warmup_cosine
    COSINE_T_MAX   = 100                # cosine 周期长度（epoch 数）
    COSINE_ETA_MIN = 1e-6

    # step
    STEP_SIZE      = 30
    STEP_GAMMA     = 0.1

    # poly
    POLY_POWER     = 0.9

    # warmup（warmup_cosine 使用）
    WARMUP_EPOCHS  = 5

    # ==================================================================
    #  8. 训练控制
    # ==================================================================
    EPOCHS        = 100
    BATCH_SIZE    = 4
    NUM_WORKERS   = 4
    PIN_MEMORY    = True
    GRAD_CLIP     = 1.0                 # 梯度裁剪最大范数（0=关闭）

    VAL_INTERVAL  = 5                   # 每隔 N epoch 验证一次
    SAVE_INTERVAL = 10                  # 每隔 N epoch 保存一次权重快照

    # ---- 早停 ----
    EARLY_STOP_ENABLED = True           # True=开启早停
    EARLY_STOP_PATIENCE = 4            # 连续多少次验证无提升则停止
    EARLY_STOP_METRIC   = "mIoU"        # 监控指标: "mIoU" | "mDice" | "PA"

    # ==================================================================
    #  9. 输出 / 日志
    # ==================================================================
    EXP_NAME    = "res34_l4s"               # 实验名，用于区分不同运行
    OUTPUT_DIR  = "runs"  # 所有输出的根目录

    # 以下路径自动由 EXP_NAME 生成，无需手动修改
    @property
    def EXP_DIR(self):
        return os.path.join(self.OUTPUT_DIR, self.EXP_NAME)

    @property
    def CKPT_DIR(self):
        return os.path.join(self.EXP_DIR, "checkpoints")

    @property
    def LOG_DIR(self):
        return os.path.join(self.EXP_DIR, "logs")

    @property
    def PRED_DIR(self):
        return os.path.join(self.EXP_DIR, "predictions")

    @property
    def BEST_MODEL(self):
        return os.path.join(self.CKPT_DIR, "best.pth")

    @property
    def LAST_MODEL(self):
        return os.path.join(self.CKPT_DIR, "last.pth")

    # ==================================================================
    #  10. 其他
    # ==================================================================
    SEED   = 42
    DEVICE = "cuda"                     # "cuda" | "cpu"
    AMP    = True                       # 混合精度训练（需要 CUDA）


cfg = Config()
