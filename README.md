# 车书问答系统源码_精简版

这个目录适合作为 GitHub 源码仓库，不是开箱即跑的完整运行目录。

保留内容：
- 核心源码：`src/`、`infer.py`、`build_index.py`、`final_score.py`、`generate_sft_data.py`
- 基础配置：`requirements.txt`、`config.ini`
- 小体积必要数据：`data/Tesla_Manual.pdf`、`data/stopwords.txt`

已排除的大体积内容：
- 微调输出和 checkpoint
- 检索训练目录
- MongoDB 数据目录
- 日志、索引、缓存、pickle/db 文件

## 目录约定

- 仓库目录：源码和小数据，适合 `git clone`
- 运行时目录：建议单独放在服务器本地，例如 `runtime/`
- 模型目录：建议单独放在服务器本地，例如 `models/`

## 关键环境变量

部署前至少配置这些变量：

```bash
export PROJECT_ROOT=/path/to/repo
export RUNTIME_ROOT=/path/to/repo/runtime
export MODEL_ROOT=/path/to/models
export RERANKER_ROOT=/path/to/RAG-Retrieval

export LOCAL_LLM_BASE_URL=http://127.0.0.1:8000/v1
export LOCAL_LLM_MODEL_NAME=/path/to/your/local-llm
export SEMANTIC_CHUNK_URL=http://127.0.0.1:6000/v1/semantic-chunks

export MONGO_HOST=127.0.0.1
export MONGO_PORT=27017
export MONGO_DB_NAME=mydatabase

export DOUBAO_API_KEY=your-key
export DOUBAO_BASE_URL=your-base-url
export DOUBAO_MODEL_NAME=your-model-name
```

## 拉到服务器后不能直接跑的原因

- 需要本地 LLM 服务
- 需要 MongoDB
- 需要模型目录
- 需要运行时索引和缓存目录
- 评测和训练脚本还依赖单独的数据文件

## 推荐部署方式

1. 只把这个目录上传到 GitHub。
2. 服务器上 `git clone`。
3. 在服务器本地准备：
   - `runtime/`
   - `models/`
   - MongoDB
   - 本地 LLM 服务
   - semantic chunk 服务
4. 用环境变量告诉代码这些资源的实际位置。

后续如果要做真正可部署版本，优先继续处理：
- 启动脚本
- `requirements` 精简
- 运行时目录初始化
- 服务器部署文档
