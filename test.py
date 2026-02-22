from langchain_text_splitters import RecursiveCharacterTextSplitter

def test_splitter():
    # 1. 模拟你的原始文本
    raw_text = """1.  height: 155-160, weight: 75-95, 建议尺码: S,
2.  height: 158-165, weight: 95-105, 建议尺码: M,
3.  height: 160-168, weight: 105-115, 建议尺码: L,
4.  height: 162-170, weight: 115-125, 建议尺码: XL,
5.  height: 165-172, weight: 125-135, 建议尺码: 2XL,
6.  height: 168-175, weight: 135-145, 建议尺码: 3XL,
7.  height: 170-178, weight: 145-155, 建议尺码: 4XL,
8.  height: 155-162, weight: 85-100, 建议尺码: S,
9.  height: 160-165, weight: 100-110, 建议尺码: M,
10. height: 163-168, weight: 110-120, 建议尺码: L,
11. height: 165-170, weight: 120-130, 建议尺码: XL,
12. height: 168-173, weight: 130-140, 建议尺码: 2XL,
13. height: 170-175, weight: 140-150, 建议尺码: 3XL,
14. height: 172-180, weight: 150-165, 建议尺码: 4XL,
15. height: 175-185, weight: 165-180, 建议尺码: 5XL"""

    # 2. 定义分割器 (请在这里填入你 config 里的实际数值进行测试)
    chunk_size = 50  # 建议设为 100 左右
    chunk_overlap = 0 # 建议设为 0
    separators = ["\n\n", "\n", ",", "!", " ", ""]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len
    )

    # 3. 执行分割
    chunks = splitter.split_text(raw_text)

    # 4. 打印结果
    print(f"--- 分割测试结果 ---")
    print(f"配置: chunk_size={chunk_size}, overlap={chunk_overlap}")
    print(f"总共切成了 {len(chunks)} 块\n")

    for i, chunk in enumerate(chunks):
        # 用特殊符号包裹，方便看清边界是否包含换行或空格
        print(f"Chunk {i+1} (长度 {len(chunk)}):")
        print(f"内容: 「{chunk}」")
        print("-" * 30)

if __name__ == "__main__":
    test_splitter()