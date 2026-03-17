# -*- coding: utf-8 -*-
# --------------------------------------------
# 项目名称: LLM任务型对话Agent (智能运维问答系统)
# 版权所有  ©丁师兄大模型
# --------------------------------------------
# 【本文件功能说明 - 面试核心考点】
# 1. merge_docs: 负责多路召回结果的去重，并且执行“子文档查父文档”的上下文扩展逻辑！
# 2. post_processing: 负责解析大模型生成的【1】【2】引用符，并去 MongoDB 里把对应的关联图片和页码捞出来。
# --------------------------------------------

import re
from langchain_core.documents import Document
from src.client.mongodb_config import MongoConfig

# 连接之前存入了完整 metadata 和图片的 MongoDB 集合
manual_collection = MongoConfig.get_collection("manual_text")


def merge_docs(docs1, docs2):
    """
    【面试高光：多路召回去重 + 父子文档 (Small-to-Big) 还原】
    接收 BM25 和 Milvus 两路召回的子文档切片，将它们合并去重，并替换为包含完整上下文的父文档。
    """
    merged_docs =[]
    merged_ids = set() # 用 set 来做 O(1) 复杂度的哈希去重
    candidate_docs = docs1 + docs2 # 把两路召回的文档强行拼接在一起
    
    for doc in candidate_docs:
        # 【核心架构落地】：检查召回的这个切片，有没有 "爸爸" (parent_id)
        parent_id = doc.metadata.get("parent_id")
        
        if parent_id:
            # 如果有爸爸，说明当前召回的只是一个滑动窗口切出来的“子碎块”。
            # 我们直接拿着 parent_id 去 MongoDB 里，把那个完整的、大的父文档捞出来！
            # 这样喂给大模型的上下文就会非常完整，不会出现前言不搭后语的情况。
            parent_mg = manual_collection.find_one({"unique_id": parent_id})
            unique_id = parent_mg["unique_id"]
            
            # 去重逻辑：如果这个父文档已经被加进去了，就跳过
            if unique_id and unique_id not in merged_ids:
                merged_ids.add(unique_id)
                # 重新构造成标准的 Document 对象
                parent_doc = Document(page_content=parent_mg["page_content"], metadata=parent_mg["metadata"])
                merged_docs.append(parent_doc)
        else:
            # 如果没有 parent_id (比如本身切片就很大，没做子切分)，就按正常的去重逻辑处理
            unique_id = doc.metadata.get("unique_id")
            if unique_id and unique_id not in merged_ids:
                merged_ids.add(unique_id)
                merged_docs.append(doc)
                
    return merged_docs


def post_processing(response, docs):
    """
    【面试高光：后处理与图文溯源展示】
    大模型生成的文本类似于："重启服务器的步骤如下...【1】【2】"
    这个函数负责把 【1】【2】 抠出来，并转换成前端可以渲染的结构化图片数据。
    """
    # 1. 用正则表达式找出所有形如 【1】, 【1，2】 的引用标记
    all_cites = re.findall("[【](.*?)[】]", response) 
    cites =[]
    
    for cite in all_cites:
        # 清洗掉多余的符号，把中文逗号替换，然后拆分成纯数字列表
        cite = re.sub("[{} 【】]", "", cite)
        cite = cite.replace(",", "，")
        cite =[int(k) for k in cite.split("，") if k.isdigit()]
        cites.extend(cite)
        
    cites = list(set(cites)) # 去重，比如 [1, 2, 1] 变成 [1, 2]
    
    # 【工程细节】：把生成的回答里的引用标记删掉 (或者你可以选择保留，取决于前端怎么展示)
    answer = re.sub("[【](.*?)[】]", "", response)
    answer = re.sub("[{}【】]", "", answer)

    related_images = []
    pages =[]
    
    # 2. 根据抠出来的索引，去候选文档列表 (docs) 里找图片
    for index in cites:
        if index > len(docs): # 防御性编程：防止大模型幻觉瞎编了一个不存在的索引导致数组越界
            continue
            
        # 注意：大模型生成的索引是从 1 开始的，而 Python 数组是从 0 开始的，所以要 index-1
        images = docs[index-1].metadata["images_info"]
        pages.append(docs[index-1].metadata["page"])
        
        # 把这个文档关联的所有有效图片抽出来
        for image in images:
            if image["title"]:
                related_images.append(image)
                
    pages = sorted(list(set(pages))) # 整理引用的页码并去重
    
    # 3. 组装成 JSON 友好的 dict 返回给前端接口
    return {
        "answer": answer,
        "cite_pages": pages, # 告诉前端原文在第几页
        "related_images": related_images # 告诉前端有哪些关联图片
    }


# =====================================================================
# 🎙️ 面试实战话术与复习笔记
# =====================================================================
"""
【攻克简历问题 17: 如果要把答案相关的图片展示出来，你打算怎么做？】
[你的架构师级回答 (结合 utils.py)]：
在底层，我们在切分解析 PDF 时就已经将图文信息绑定存入了 MongoDB。
在上层，我编写了严格的 post_processing 后处理逻辑。我会使用正则（Regex）捕获大模型生成的 `【索引】`，然后将其作为下标，去检索时保留的 docs 列表中提取 `metadata["images_info"]`。
为了防止大模型产生“索引幻觉”（比如一共就5篇参考文档，它生成了【8】），我加入了 `if index > len(docs)` 的边界异常处理。最终将洗净的文本、原文页码、关联图片通过 RESTful API 结构化地返回给前端，前端直接渲染图片卡片。

【大厂高压面试题：你的 merge_docs 里有一个 for 循环在查 MongoDB，这会有什么性能隐患？】
[绝杀回答（用来装逼的顶级思路）]：
面试官您看得非常准！我目前的做法是在 for 循环里用 `find_one` 逐条查 Mongo，这在工程上叫“N+1查询问题”。如果一次检索命中了 50 个切片，就要请求 50 次数据库，这在高并发下绝对是 I/O 瓶颈。
在未来的优化迭代中，我打算将其重构为：先遍历一遍 `candidate_docs`，收集所有需要查询的 `parent_id` 存入一个 List，然后使用 MongoDB 的 `$in` 操作符，发起**一次**批量查询。这样可以把 I/O 延迟降到最低，
进一步突破系统目前的 3k+ token/s 吞吐量。
"""