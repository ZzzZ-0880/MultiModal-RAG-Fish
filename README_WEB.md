# NEPTUNE SENSE - 鱼类知识问答系统

###  访问地址
```
http://127.0.0.1:7862
```

###  启动方式

#### 方法 1：使用启动脚本（推荐）
双击运行 `start_web.bat`

#### 方法 2：命令行启动
```bash
cd G:\LangChain   #代码所在地址
python web_interface.py
```

###  系统信息

- **知识库：** 9 个文档块（灯笼鱼科和新灯鱼科）
- **视觉模型：** Qwen3-VL-Plus
- **文本模型：** Qwen-Max
- **向量模型：** Text-Embedding-V4
- **向量数据库：** Chroma

###  使用示例

#### 纯文本查询
- "光彩标灯鱼的形态特征是什么？"
- "金焰灯笼鱼分布在哪些海域？"
- "粗短灯笼鱼的体型有什么特点？"

#### 图文混合查询
1. 上传鱼类图片
2. 输入问题："这是什么鱼？它的活动范围在哪？"
3. 点击提交

###  技术架构

```
用户输入（文本+图像）
    ↓
图像理解（Qwen3-VL-Plus）
    ↓
向量检索（Chroma + Text-Embedding-V4）
    ↓
答案生成（Qwen-Max）
    ↓
流式输出到前端
```

###  文件说明

- `web_interface.py` - Web 应用主程序
- `Demo.ipynb` - RAG 数据处理流程
- `chroma_db_fish/` - 向量数据库目录
- `start_web.bat` - 快速启动脚本

###  注意事项

1. 确保已安装所有依赖包
2. 确保 API Key 有效
3. 确保端口 7862 未被占用
4. 首次启动可能需要加载模型，请耐心等待

###  停止应用

在命令行窗口按 `Ctrl + C` 或直接关闭窗口

---

**Powered by LangChain + Chroma + Qwen**
