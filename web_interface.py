import gradio as gr
import os
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.messages import HumanMessage
import base64

# --- 初始化组件 ---
print("正在初始化系统...")

# Embedding 模型
embedding_model = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key="API-KEY",
)

# 加载向量数据库
vectorstore = Chroma(
    persist_directory="./chroma_db_fish",
    embedding_function=embedding_model,
    collection_name="fish_doc_rag_collection"
)

# 创建检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

# 多模态模型（用于图像理解）
vision_llm = ChatOpenAI(
    model="qwen3-vl-plus",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="API-KEY",
    temperature=0.3,
    max_tokens=4096,
    top_p=0.8,
)

# 文本模型（用于最终问答）
text_llm = ChatOpenAI(
    model="qwen-max",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="API-KEY",
    temperature=0.3,
    streaming=True,
)

# 图像描述提示词模板
prompt_template = """
你是一位资深海洋生物学家和鱼类分类学专家。你的任务是基于图片内容，对其进行全面、专业、细致的形态学分析，并生成一份详细且结构化的描述报告。

请围绕以下方面进行分析，但需要遵循固定结构，可灵活调整描述的侧重点和篇幅，力求全面、结构化、专业。

【形态特征】
- 体型与比例：详细描述整体体型、身体轮廓，并尽可能精确地估算关键比例（如体长/体高、体长/头长、头长/吻长、头长/眼径等）。
- 头部描述：（如：头部大小、吻长、眼径、眼间距比例，口裂形状，牙齿特征等）
- 鳍的形态：精确计数各鳍条数量（如：背鳍X—X；臀鳍X—X；胸鳍X—X；腹鳍X；尾鳍X—X—X），描述鳍的位置、形状、大小、基部长度等。
- 鳞片与体表：描述鳞片类型（圆鳞/栉鳞）、大小、排列、是否易脱落，侧线的完整性与走向，体表是否有特殊标记、斑纹或附属结构。
- 特殊结构：详细描述发光器的分布模式、大小、数量、位置关系；其他特化结构如触须、棘刺、鳍丝等（如：脂鳍位置、棘刺等）。
- 鳃部结构：（如：鳃耙6+1+14—15的数量与形状等）

输出要求：
1.  严格遵循【】结构，不可遗漏任何部分。
2.  使用严谨生物学专业学术术语描述可见特征。
3.  结构化呈现，按照逻辑顺序输出内容。
4.  描述应流畅自然，如同一篇连贯的形态学描述段落，可适当使用连接词。
5.  禁止对图像进行物种鉴定，**严禁**根据特征推测或命名物种（例如，不得出现"这很可能是XXX种"、"属于YYY属"等语句）。
5.  优先使用"X.XX—X.XX倍"格式描述比例，使用"X—X"格式描述可变范围（如"背鳍14—15；臀鳍19—21；体长为体高的4.60—5.48倍"等）。
6.  数值信息（如比例、数量）基于图片可见内容估算或计数。
7.  无法辨认的特征则填写"未见该特征"。
---
请开始分析图片：
"""

print("系统初始化完成！")

# --- 图像编码函数 ---
def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

# --- 核心问答函数（支持流式输出）---
def multi_modal_rag_chat_stream(user_query, user_image):
    """
    多模态 RAG 问答函数（流式输出版本）
    """
    try:
        final_query = user_query

        # --- 步骤 1: 如果有图像，进行图像理解 ---
        if user_image is not None:
            yield "🔍 正在分析图像...\n\n"

            image_path = user_image
            base64_image = encode_image_to_base64(image_path)

            vision_message = HumanMessage(content=[
                {"type": "text", "text": prompt_template},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
            ])

            image_description = vision_llm.invoke([vision_message]).content
            yield f"✅ 图像分析完成！\n\n🔎 正在检索相关知识...\n\n"

            final_query = f"用户上传的图像内容描述如下：\n{image_description}\n\n基于此图像信息，{user_query}"
        else:
            yield "🔎 正在检索相关知识...\n\n"

        # --- 步骤 2: 向量检索 ---
        retrieved_docs = retriever.invoke(final_query)
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])

        yield f"✅ 检索完成，找到 {len(retrieved_docs)} 个相关文档。\n\n💡 正在生成答案...\n\n---\n\n"

        # --- 步骤 3: 答案生成（流式）---
        rag_prompt_template = f"""
你是一位资深的海洋生物学家和鱼类分类学专家。你的所有回答必须严格基于以下检索到的文档内容。

请仔细阅读并分析下面提供的信息：

检索到的文档内容：
{context}

---

用户问题：
{final_query}

---

请遵循以下要求进行回答：
1.  **身份角色**：始终以"资深海洋生物学家和鱼类分类学专家"的身份和语气进行回答。
2.  **信息来源**: **必须**基于上述"检索到的文档内容"提供的信息进行回答。禁止使用"用户问题"部分引入的、在"检索到的文档内容"中未出现的新信息或物种名称。
3.  **专业规范**：使用严谨的生物学专业术语，保持回答的学术性和规范性，结构清晰。
4.  **回答范围**：如果"检索到的文档内容"中**明确包含**用户问题所涉及的鱼类信息（如物种名称、形态特征等），请基于这些信息进行详细回答。
5.  **未知情况**：如果"检索到的文档内容"中**完全没有**包含用户问题所涉及的鱼类或具体信息，请**严格**回答："此鱼类信息正在持续更新中！"。
6.  **避免幻觉**：不得编造、猜测或从"用户问题"中提取信息（尤其是图像描述部分）来回答，除非该信息在"检索到的文档内容"中能找到明确对应。

请给出你的回答：
"""

        messages = [HumanMessage(content=rag_prompt_template)]

        # 流式输出
        answer_buffer = "🔎 正在检索相关知识...\n\n✅ 检索完成\n\n💡 正在生成答案...\n\n---\n\n"
        for chunk in text_llm.stream(messages):
            if chunk.content:
                answer_buffer += chunk.content
                yield answer_buffer

    except Exception as e:
        yield f"❌ 发生错误: {str(e)}"

# --- 创建 Gradio 界面 ---
with gr.Blocks(title="🐟 NEPTUNE SENSE - 鱼类知识问答系统") as demo:

    # 标题
    gr.Markdown(
        """
        # 🐟 NEPTUNE SENSE

        ## MultiModal-RAG for Ichthyological Knowledge Base Construction
        ### 基于多模态 RAG 技术的鱼类识别与知识系统

        ---

        **使用方法：**
        1. （可选）上传鱼类图像
        2. 输入您的问题
        3. 点击"提交"获取答案
        """
    )

    with gr.Row():
        # 左侧输入区
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="filepath",
                label=" 上传鱼类图像（可选）",
                height=300
            )
            text_input = gr.Textbox(
                label=" 输入您的问题",
                placeholder="例如：这是什么鱼？它的活动范围在哪？",
                lines=3
            )
            submit_btn = gr.Button(" 提交", variant="primary", size="lg")
            clear_btn = gr.Button(" 清空", size="sm")

        # 右侧输出区
        with gr.Column(scale=2):
            output = gr.Textbox(
                label=" AI 回答",
                lines=20,
                max_lines=30
            )

    # 示例问题
    gr.Markdown(
        """
        ---
        **💡 示例问题：**
        - 光彩标灯鱼的形态特征是什么？
        - 金焰灯笼鱼分布在哪些海域？
        - 这张图片中的鱼类属于什么科？
        - 粗短灯笼鱼的体型有什么特点？

        ---

        **📊 系统信息：**
        - 🔬 视觉模型：Qwen3-VL-Plus
        - 💬 文本模型：Qwen-Max
        - 🔍 向量模型：Text-Embedding-V4
        - 📚 知识库：灯笼鱼科和新灯鱼科专业资料
        """
    )

    # 绑定事件
    submit_btn.click(
        fn=multi_modal_rag_chat_stream,
        inputs=[text_input, image_input],
        outputs=output
    )

    clear_btn.click(
        fn=lambda: (None, "", ""),
        inputs=None,
        outputs=[image_input, text_input, output]
    )

# --- 启动应用 ---
if __name__ == "__main__":
    print("\n" + "="*60)
    print("启动 NEPTUNE SENSE 鱼类知识问答系统...")
    print("="*60)
    print(f"知识库状态: {vectorstore._collection.count()} 个文档块")
    print(f"视觉模型: qwen3-vl-plus")
    print(f"文本模型: qwen-max")
    print(f"检索模型: text-embedding-v4")
    print("="*60)

    demo.launch(
        server_name="0.0.0.0",  # 允许外部访问
        server_port=7862,
        share=False,
        show_error=True,
        inbrowser=False,
        quiet=False
    )
