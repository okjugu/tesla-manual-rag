# -*- coding: utf-8 -*-
# --------------------------------------------
# 项目名称: LLM任务型对话Agent (基于大模型的智能车书问答系统)
# 版权所有  ©丁师兄大模型
# --------------------------------------------
# 【本文件功能说明】
# 这是整个 RAG 系统的数据基建入口（离线部分）。
# 主要负责：把原始 PDF 文档 -> 提取文字 -> 大模型深度清洗 -> 语义切块 -> 构建索引灌入数据库。
# --------------------------------------------

import os
import pickle
from src.parser.pdf_parse import load_pdf, texts_split
from src.retriever.bm25_retriever import BM25
from src.retriever.tfidf_retriever import TFIDF
from src.retriever.faiss_retriever import FaissRetriever
from src.retriever.milvus_retriever import MilvusRetriever 
from src.constant import raw_docs_path, clean_docs_path, split_docs_path
from src.client.llm_clean_client import request_llm_clean

# =====================================================================
# 步骤 1：解析原始 PDF 文档 (Document Loading)
# =====================================================================
# 判断本地是否存在解析好的缓存文件。这里使用了 pickle，它的好处是可以把 Python 对象原封不动存进磁盘。
if not os.path.exists(raw_docs_path):
    # 如果没有缓存，则调用 load_pdf()，把 PDF 按页提取成粗糙的文本
    raw_docs = load_pdf()
    print("文档page数:", len(raw_docs))
    # 将提取的原始数据写入缓存文件，下次运行直接秒读，不用重新解析 PDF
    pickle.dump(raw_docs, open(raw_docs_path, "wb"))
else:
    # 直接加载本地缓存数据
    raw_docs = pickle.load(open(raw_docs_path, "rb"))
    print("加载文档page数:", len(raw_docs))


# =====================================================================
# 步骤 2：大模型数据清洗 (Data Cleaning - 简历核心亮点🔥)
# 对应简历：【利用 deepseek 对解析后数据进行清洗和规整】
# =====================================================================
# PDF 直接抽出来的文本通常包含乱码、断行、页眉页脚。这一步用 LLM 来做“精加工”。
if not os.path.exists(clean_docs_path):
    # 调用大模型 (DeepSeek等) 对乱七八糟的文本进行逻辑纠错和格式整理
    clean_docs = request_llm_clean(raw_docs)
    print("清洗后文档page数:", len(clean_docs))
    # 因为调用大模型 API 耗时且花钱，所以洗完的数据必须立刻存入缓存
    pickle.dump(clean_docs, open(clean_docs_path, "wb"))
else:
    # 直接加载清洗完毕的高质量数据缓存
    clean_docs = pickle.load(open(clean_docs_path, "rb"))
    print("加载清洗文档page数:", len(clean_docs))


# =====================================================================
# 步骤 3：文档切分 (Text Splitting)
# 对应简历：【文本切分使用混合切分策略（分块/语义/滑窗），提高切分质量】
# =====================================================================
# 大模型上下文有限，必须把洗好的整页文本切成小块 (Chunks)。
if not os.path.exists(split_docs_path):
    # 调用 texts_split 函数。注意：这里虽然只有一行，但底层的实现包含了简历里说的“语义切分”逻辑。
    split_docs = texts_split(clean_docs)
    print("解析后文档总数:", len(split_docs))
    # 保存切分好的文本块缓存
    pickle.dump(split_docs, open(split_docs_path, "wb"))
else:
    # 加载切片缓存
    split_docs = pickle.load(open(split_docs_path, "rb"))
    print("加载解析文档总数:", len(split_docs))


# =====================================================================
# 步骤 4：索引入库与召回测试 (Indexing & Retrieval)
# 对应简历：【多路混合检索，融合稠密语义召回...和关键词召回BM25...利用Milvus存储】
# =====================================================================

# 4.1 构建基于 BM25 的稀疏检索库（纯看关键词词频，抗“口语化”较弱，但精准词汇匹配强）
bm25_retriever = BM25(split_docs) 
# 测试 BM25 召回效果：拿着问题去库里捞最相关的 3 个文本块
candidate_docs = bm25_retriever.retrieve_topk("介绍一下离车后自动上锁功能", topk=3)
print("BM25召回样例:")
print(candidate_docs)
print("="*100)

# 4.2 构建基于 Milvus 的稠密向量检索库（理解上下文语义，抗“口语化”强，底层使用了 BGE-M3 等 Embedding 模型）
milvus_retriever = MilvusRetriever(split_docs) 
# 测试向量数据库召回效果：同样捞 Top 3
candidate_docs = milvus_retriever.retrieve_topk("介绍一下离车后自动上锁功能", topk=3)
print("BGE-M3召回样例:")
print(candidate_docs)

# 注意：在真实的业务查询（infer.py）中，会把这两路（甚至三路）的 candidate_docs 合并去重，
# 然后再交给 Reranker 模型做二次打分重排，最后送给大模型生成答案。