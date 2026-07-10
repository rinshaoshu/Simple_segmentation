import os


def list_files_to_txt(directory, output_file="files_list.txt"):
    """
    将指定目录下的所有文件名称（不含后缀）保存到txt文件中。

    参数:
        directory (str): 要遍历的目录路径。
        output_file (str): 输出的txt文件名，默认为"files_list.txt"。
    """
    try:
        items = os.listdir(directory)
    except FileNotFoundError:
        print(f"错误：目录 '{directory}' 不存在。")
        return
    except PermissionError:
        print(f"错误：没有权限访问目录 '{directory}'。")
        return

    # 过滤出文件，并去除后缀名
    files = []
    for item in items:
        item_path = os.path.join(directory, item)
        if os.path.isfile(item_path):
            # 去掉后缀名
            name_without_ext = os.path.splitext(item)[0]
            files.append(name_without_ext)

    if not files:
        print("在指定目录下未找到任何文件。")
        return

    # 写入txt文件
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for file_name in files:
                f.write(file_name + '\n')
        print(f"成功！共找到 {len(files)} 个文件，名称（不含后缀）已保存到 '{output_file}'")
    except IOError as e:
        print(f"写入文件时出错: {e}")


if __name__ == "__main__":
    # ========== 只需在这里修改路径 ==========
    target_dir = r"data/test/index"  # 修改为您的实际目录路径
    # =====================================

    list_files_to_txt(target_dir)