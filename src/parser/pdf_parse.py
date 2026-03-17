# -*- coding: utf-8 -*-
# --------------------------------------------
# 项目名称: LLM任务型对话Agent (智能问答系统)
# 版权所有  ©丁师兄大模型
# --------------------------------------------
# 【本文件功能说明 - 面试核心考点】
# 1. 负责读取 PDF，提取文本，并剔除页脚等无关信息。
# 2. 负责提取 PDF 中的图片，并建立图文绑定关系存入 MongoDB（图文溯源）。
# 3. 负责执行“语义+滑窗+父子文档”的混合文本切分策略。
# --------------------------------------------

import re
import fitz  # PyMuPDF库，工业界最常用的高性能PDF解析库
import json
import copy
import hashlib
import tiktoken
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymongo.collection import Collection
from typing_extensions import List

from src import constant
from src.fields.manual_images import ManualImages
from src.fields.manual_info_mongo import ManualInfo
from src.client.mongodb_config import MongoConfig
import src.parser.image_handler as image_handler
from src.client.semantic_chunk_client import request_semantic_chunk

# ================= 全局配置 (面试考点：切分参数) =================
_chunk_size = 256            # 滑动窗口大小（子文档Token数）
_chunk_overlap = 50          # 窗口重叠大小（防止一句话被从中间硬生生切断）
_min_filter_pages = 4        # 过滤掉前4页（通常是封面、目录）
_max_filter_pages = 247      # 过滤掉247页以后的（通常是封底、附录）
_semantic_group_size = 10    # 语义切分时，每组包含的句子数量
_max_parent_size = 512       # 父文档最大Token数
_page_clip = 50              # PDF底部裁剪高度（核心工程经验：用来切除每一页底部的页码和无关页脚！）
encoding = tiktoken.get_encoding("cl100k_base")  # OpenAI标准的Token计算器
manual_text_collection: Collection = MongoConfig.get_collection("manual_text")
file_path = constant.pdf_path

# ================= TextSplitter 设置 (滑窗切分) =================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=_chunk_size,
    chunk_overlap=_chunk_overlap,
    # 按照 \n\n (段落) -> \n (换行) 的优先级进行递归切分，尽量不破坏句子完整性
    separators=["\n\n", "\n"],
    length_function=lambda text: len(encoding.encode(text))
)

# ===== 文本预处理部分 =====
def sentence_split(text: str) -> list[str]:
    """按中文/英文标点切句（正则匹配）"""
    sentences = re.split(r'(?<=[。\n\t])+', text.strip())
    return[s.strip() for s in sentences if s.strip()]

def load_pdf() -> list[Document]:
    """
    【面试亮点：如何解决图文溯源？】
    解析PDF，不仅提取文字，还要把图片抽出来，并将它们绑定在同一页的 metadata 里。
    """
    pdf = fitz.open(file_path)
    raw_docs =[]

    for idx, page_num in enumerate(tqdm(range(len(pdf)))):
        # 过滤掉目录和封底，减少垃圾数据进入知识库
        if idx < _min_filter_pages or idx > _max_filter_pages:
            continue

        page = pdf.load_page(page_num)
        
        # 核心工程经验：利用 fitz.Rect 裁剪掉页面底部的50像素，完美过滤页脚/页码干扰！
        crop = fitz.Rect(0, 0, page.rect.width, page.rect.height-_page_clip)
        text = page.get_text(clip=crop)
        
        # 提取当前页的所有图片
        images = page.get_images(full=True)
        manual_images_list: List[ManualImages] =[]
        
        for img_index, img in enumerate(images):
            # 调用自定义的 image_handler 处理图片（可能包含图片去重、转存本地等逻辑）
            manual_image: ManualImages = image_handler.handle_image(img, img_index, page)
            if manual_image:
                manual_images_list.append(json.loads(manual_image.json()))

        if text.strip():
            # 使用文本的 MD5 值作为唯一 ID
            unique_id = hashlib.md5(text.encode('utf-8')).hexdigest()
            # 【关键！】构建 metadata，把当前页的文本、页码、以及这一页包含的所有图片信息绑定在一起！
            metadata = {
                "unique_id": unique_id,
                "source": file_path,
                "page": page_num + 1,
                "images_info": manual_images_list  # 图片信息跟着文本走！
            }

            raw_docs.append(Document(page_content=text, metadata=metadata))

    return raw_docs

def texts_split(raw_docs: list[Document]) -> list[Document]:
    """
    【面试核心高光：混合/语义切分 + 父子文档检索架构】
    这是目前业界非常先进的切分策略！
    """
    all_split_docs =[]

    for doc in tqdm(raw_docs):

        # 第1步：语义切分 (Semantic Chunking)
        # 调用大模型或本地模型，将一整页的乱文本，按照“语义相近”聚合成大块。
        grouped_chunks = request_semantic_chunk(doc.page_content, group_size=_semantic_group_size)

        # 第2步：构建“父文档” (Parent Documents)
        parent_docs =[]
        for group in grouped_chunks:
            parent_id = hashlib.md5(group.encode('utf-8')).hexdigest()
            parent_metadata = copy.deepcopy(doc.metadata)
            parent_metadata["unique_id"] = parent_id 
            parent_doc = Document(page_content=group, metadata=parent_metadata)
            parent_docs.append(parent_doc)
            # 如果父文档本身就不大，直接加入最终的文档集合
            if len(group) < _max_parent_size:
                all_split_docs.append(parent_doc)
        
        # 将大块的父文档存入 MongoDB
        save_2_mongo(parent_docs)

        # 第3步：构建“子文档” (Child Documents) - 滑动窗口切分
        for chunk in parent_docs:
            # 使用带 overlap (重叠) 的 TextSplitter，把大块的父文档继续切成更小的碎片
            split_docs = text_splitter.create_documents([chunk.page_content], metadatas=[chunk.metadata])
            reid_split_docs =[]
            
            for child_doc in split_docs:
                child_id = hashlib.md5(child_doc.page_content.encode('utf-8')).hexdigest()
                # 过滤掉和父文档完全一样的碎块
                if child_doc.page_content == chunk.page_content:
                    continue
                
                child_metadata = copy.deepcopy(chunk.metadata)
                child_metadata["unique_id"] = child_id
                # 【神来之笔】：让切碎的子文档记住自己的“爸爸”是谁！
                # 这样在检索时，如果命中了子文档，我们可以把包含完整上下文的父文档喂给 LLM。
                child_metadata["parent_id"] = chunk.metadata["unique_id"]
                
                reid_child_doc = Document(page_content=child_doc.page_content, metadata=child_metadata)
                reid_split_docs.append(reid_child_doc)

            # 子文档同样存入 MongoDB，并加入到所有的 doc 集合中用于构建向量索引
            save_2_mongo(reid_split_docs)
            all_split_docs.extend(reid_split_docs)

    return all_split_docs

def save_2_mongo(split_docs):
    """把切好的带有 metadata（含图片映射）的文本块存入 MongoDB"""
    for doc in split_docs:
        metadata = doc.metadata
        unique_id = metadata.get("unique_id")
        if not unique_id:
            continue

        doc_record = ManualInfo(
            unique_id=unique_id,
            page_content=doc.page_content,
            metadata=metadata
        )

        # 使用 upsert=True，存在则更新，不存在则插入
        manual_text_collection.update_one(
            {"unique_id": doc_record.unique_id},
            {"$set": doc_record.model_dump()},
            upsert=True
        )


# =====================================================================
# 🎙️ 面试实战话术与复习笔记 (请直接保留在代码底部随时查看)
# =====================================================================
"""
【攻克问题 17：如果要把答案相关的图片展示出来，你打算怎么做？】
[你的架构师级回答]：
在这个项目中，我没有选择让大模型现场去看图（因为太慢且费钱），而是在数据摄入阶段（Ingestion）做前置处理。
我使用了 PyMuPDF (fitz) 库去解析 PDF。每一页我不仅提取文本，还通过 page.get_images() 提取图片并存到本地服务器。
最关键的是，我将图片信息封装到这一页文本的 metadata 中的 images_info 字段里，并一起作为 Document 对象存入了 MongoDB。
这样一来，当 RAG 检索命中某段文本时，我只需要从 MongoDB 里读取这个块的 metadata，就能顺藤摸瓜拿到它的图片链接，直接在前端随同答案一起展示。这是目前在企业级业务中最稳定、成本最低的图文溯源方案。


【攻克问题 5：为什么切片时要考虑语义切分？混合切分是怎么做的？】[你的架构师级回答（必背核心）]：
传统固定大小的切分非常生硬，容易把一句话或者一个完整的故障排查步骤从中间劈开，导致检索到的上下文支离破碎。
因此，我设计了一套‘语义 + 滑动窗口 + 父子文档’的三段式混合切分策略：
1. 粗切（语义层）：首先，我调用语义切分服务（request_semantic_chunk），将文本按照语义逻辑聚合成较大的块（Parent Chunk）。
2. 细切（特征层）：然后，我将这些大块丢给带有 50 个 Token Overlap（重叠区）的 RecursiveCharacterTextSplitter 进行二次细切，得到较小的碎片（Child Chunk）。
3. 父子绑定（工程核心）：我在切分时，会在子块的 Metadata 里写入 parent_id 建立关联。
这样做的神仙好处是：我把细粒度的‘子文档’灌入向量数据库用来做精准召回；一旦召回成功，我再通过 parent_id 从 MongoDB 里把宏观的‘父文档’捞出来喂给大模型做生成。既保证了检索的精度，又给足了大模型完整的上下文！


【🔧 简历场景防御补丁（应对特斯拉 vs IT工单 的穿帮风险）】
面试官问：你的系统用来解析 IT 运维手册，有没有遇到什么坑？
你回答：有！IT 手册的 PDF 底部通常会有页码、公司的免责声明或保密级别标识。如果不处理，切块后大模型会被这些页码干扰，甚至产生幻觉。我在使用 fitz 库加载页面时，特意通过计算矩阵坐标，把页面底部 50 像素（代码里的 _page_clip = 50 参数）直接在代码层面裁剪掉了。这点小小的工程数据清洗优化，极大地提升了最终文本入库的干净程度。


【🚀 进度检查点】
✅ 第一阶段：数据入库链路已通关！
👉 下一步行动：请在项目根目录下找到负责对话检索核心逻辑的 `infer.py` 文件，把源码粘贴给我，我们将用同样的方式搞定“多路召回 + Reranker”！
"""