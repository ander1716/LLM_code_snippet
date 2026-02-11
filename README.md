# LLM_code_snippet
大模型开发代码片段，方便学习和回溯

# overview
包管理工具使用`uv`,开发工具`PyCharm`  

# how to use
安装依赖
```bash
#  进入虚拟运行环境(mac)
  source .venv/bin/activate
# 安装依赖
   uv pip install --requirements pyproject.toml
   
#   将.env.example文件复制为.env 补充自己对应平台的API_KEY
  cp .env.example .env
# 运行
#   使用开发工具PyCharm运行run
```

# List
[最基础的rag示例](https://github.com/ander1716/LLM_code_snippet/blob/main/rag/rag-simple-example.py)  
[rag优化——摘要索引](https://github.com/ander1716/LLM_code_snippet/blob/main/rag/rag-summary-index.py)  
[rag优化——父子索引](https://github.com/ander1716/LLM_code_snippet/blob/main/rag/parent-child-index.py)  
[rag优化——假设性问题索引](https://github.com/ander1716/LLM_code_snippet/blob/main/rag/hypothesis-question.py)  
[rag优化——元数据索引](https://github.com/ander1716/LLM_code_snippet/blob/main/rag/metadata-index.py)  
