import rasterio
import matplotlib.pyplot as plt
import numpy as np

with rasterio.open('data/L4S/index/L4S_0008.tif') as src:
    print(f"波段数: {src.count}")
    print(f"影像尺寸: {src.height} × {src.width}\n")

    # 读取所有波段
    bands = []
    for i in range(1, src.count + 1):
        data = src.read(i)
        bands.append(data)
        print(f"波段{i}: 数据类型 = {data.dtype}, 尺寸 = {data.shape}, 范围 = {data.min():.2f} - {data.max():.2f}")

    # 显示大图
    n_bands = len(bands)
    cols = 3
    rows = (n_bands + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 5))
    axes = axes.flatten()

    for i, (ax, data) in enumerate(zip(axes, bands)):
        im = ax.imshow(data, cmap='viridis')
        # 在标题中显示波段号、尺寸和数据类型
        ax.set_title(f' {i + 1}\n{data.shape[0]}×{data.shape[1]}  {data.dtype}',
                     fontsize=12)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 隐藏多余的子图
    for j in range(len(bands), len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()