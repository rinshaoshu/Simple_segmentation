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
    DATA_ROOT  = r"data/sen12"                           # 修改为实际路径
    IMG_DIR    = os.path.join(DATA_ROOT, "img")
    LABEL_DIR  = os.path.join(DATA_ROOT, "index")      # RGB 标签（palette2index.py 输入）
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
    IN_CHANNELS = 15                     # 输入通道数（RGB=3）

    # ---- 预处理流水线 ----
    # 阶段1: MinMax 归一化（将每个通道缩放到 [0, 1]）
    #   x' = (x - min) / (max - min)
    #   如果不需要 MinMax，设为 None
    #   格式: [[min_ch1, max_ch1], [min_ch2, max_ch2], ...]
    #   示例 (RGB):     MINMAX_RANGES = [[0, 255], [0, 255], [0, 255]]
    #   示例 (多波段):   MINMAX_RANGES = [[0, 1], [0, 1], ..., [0, 10000], ...]
    MINMAX_RANGES = [
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
        [-50.000000, 10000.000000],
    ]

    # 阶段2: Z-Score 标准化（将每个通道标准化到 N(0,1)）
    #   x' = (x - mean) / std
    #   每个通道的均值和标准差，长度必须等于 IN_CHANNELS
    MEAN = [
        0.127872,  # 通道 0
        0.127878,  # 通道 1
        0.127874,  # 通道 2
        0.127873,  # 通道 3
        0.127874,  # 通道 4
        0.127877,  # 通道 5
        0.127872,  # 通道 6
        0.127872,  # 通道 7
        0.127872,  # 通道 8
        0.127872,  # 通道 9
        0.127868,  # 通道 10
        0.127868,  # 通道 11
        0.127871,  # 通道 12
        0.127872,  # 通道 13
        0.127867,  # 通道 14
    ]
    STD = [
        0.139042,  # 通道 0
        0.139046,  # 通道 1
        0.139041,  # 通道 2
        0.139038,  # 通道 3
        0.139038,  # 通道 4
        0.139043,  # 通道 5
        0.139039,  # 通道 6
        0.139038,  # 通道 7
        0.139039,  # 通道 8
        0.139040,  # 通道 9
        0.139039,  # 通道 10
        0.139039,  # 通道 11
        0.139040,  # 通道 12
        0.139041,  # 通道 13
        0.139042,  # 通道 14
    ]
    # 预处理开关（可选）
    PREPROCESS = {
        "minmax":   True,  # 是否启用 MinMax 归一化（需先配置 MINMAX_RANGES）
        "zscore":   True,   # 是否启用 Z-Score 标准化（需先配置 MEAN, STD）
    }

    # ==================================================================
    #  4. 模型选择
    #     内置: unet | deeplabv3plus
    #     自定义: 将模型文件放入 models/ 目录，类名用 __model_name__ 属性声明，
    #             然后在此处填写对应名称，框架自动发现，无需修改任何其他文件。
    # ==================================================================
    MODEL_NAME = "unet"

    # ---- 模型专属超参数字典（每个模型读取自己 key 下的参数）----
    # 新增模型时在此嵌套字典中添加对应 key 即可，不污染顶层命名空间
    MODEL_PARAMS = {
        "unet": {
            "base_features":      64,    # 第一层特征图数量
            "bilinear":           True,  # True=双线性上采样 False=转置卷积
        },
        "deeplabv3plus": {
            "backbone":           "resnet50",  # timm 模型名: resnet50 / resnet101 / mobilenetv3
            "output_stride":      16,           # 8 或 16
            "pretrained":         True,         # 是否使用 ImageNet 预训练权重
        },
        "rtfnet": {
            "num_resnet_layers":  152,          # 18/34/50/101/152
            "in_channels":        4,            # 总输入通道数（RGB + Thermal）
            "thermal_channels":   1,            # Thermal 通道数（默认放最后 1 通道）
        },
        "cmx": {
            "backbone":           "mit_b2",     # mit_b0 ~ mit_b5
            "in_chans_rgb":       3,            # 第一分支通道数（从第0通道开始）
            "in_chans_x":         12,           # 第二分支通道数（紧接着第一分支）
            "decoder_embed_dim":  512,          # 解码器嵌入维度
            "dropout_ratio":      0.0,          # 解码器 Dropout
        },
        "sa_gate": {
            "backbone":           "resnet101",  # resnet50 / resnet101 / resnet152
            "in_chans_path1":     3,            # 第一分支通道数
            "in_chans_path2":     12,           # 第二分支通道数
            "deep_stem":          True,         # 深度 stem
            "stem_width":         64,           # stem 宽度
            "output_stride":      16,           # 8 或 16
            "pretrained":         None,         # 预训练 .pth 路径（可选）
            "bn_eps":             1e-5,
            "bn_momentum":        0.1,
        },
    }

    def get_model_params(self) -> dict:
        """获取当前模型的专属超参数，找不到时返回空 dict"""
        return self.MODEL_PARAMS.get(self.MODEL_NAME.lower(), {})

    # ==================================================================
    #  5. 损失函数
    #     可选: "ce" | "dice" | "combined" | "focal_dice" | "focal"
    #            | "tversky" | "lovasz" | "boundary"
    # ==================================================================
    LOSS_NAME     = "focal_dice"          # 切换损失函数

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

    # img smoothing（CE系列有效，0=关闭）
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
    EXP_NAME    = "dual_l4s"               # 实验名，用于区分不同运行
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


cfg = Config()
