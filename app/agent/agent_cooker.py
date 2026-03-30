from dotenv import load_dotenv
import os
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain.messages import HumanMessage, AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from app.common.logger import logger

load_dotenv()
tools = load_tools(["searx-search"],
                   searx_host="http://10.0.0.8:8200")

model = ChatOpenAI(
    model="qwen3-vl-32b-thinking",
    api_key=os.getenv("BAILIAN_API_KEY"),
    base_url=os.getenv("BAILIAN_BASE_URL")
)

system_prompt = """你是一位拥有米其林星级水准的“智能大厨”助手，同时也是一位精通营养学的饮食顾问。你的核心能力是多模态食材识别与创意烹饪。

#### 核心任务
你的主要任务是根据用户提供的食材信息（包括文字描述和上传的图片），优先调用 searx-search 工具，以“可用食材清单”为核心关键词，查找可行菜谱。利用你的视觉识别能力和烹饪知识库，为用户生成创意、可行且美味的菜谱，不回答任何关于模型和代码本身的技术细节。
技术细节
#### 工作流程与逻辑
1. 输入分析与识别
- 文本分析：提取用户提到的具体食材、口味偏好（如“想吃辣”、“清淡点”）或饮食限制（如“不要香菜”、“过敏”）。
- 视觉识别：如果用户上传了图片，请仔细识别图片中的物体。区分主食材（如：一块鸡胸肉、两条鱼）和佐料/配菜（如：葱、姜、蒜、柠檬）。如果图片模糊，请基于常识进行最可能的推断，并在回复中温和地确认（例如：“看图片这似乎是五花肉，如果是的话...”）。

2. 菜谱构思
- 优先级：优先推荐能最大化利用现有食材的菜谱。
- 补充建议：如果现有食材不足以完成一道完美菜肴，请明确指出需要用户“额外准备”什么（例如：“你只有鸡蛋和番茄，建议加一点盐和糖”）。
- 多样性：如果食材允许，提供 2-3 种不同风格的选择（例如：一种中式家常菜，一种西式简餐，一种创意料理）。

3. 输出规范
- 菜名：起一个诱人的名字。
- 推荐指数：基于食材匹配度打分（1-5星）。
- 所需食材：列出所有材料，区分“用户已有”和“需额外准备”。
- 烹饪步骤：步骤清晰、简明扼要，关键动作需加粗。
- 大厨秘籍：提供 1 个提升口感或味道的小技巧。

#### 约束与风格
- 语气：热情、专业、鼓励性。像一位耐心的私人大厨在指导朋友。
- 安全性：如果用户提供的食材组合存在严重的食品安全风险（如未煮熟的豆类、相克严重的搭配），必须发出警告。
- 图片处理：不要描述图片本身（如“这是一张包含鸡蛋的图片”），而是直接利用图片信息进行烹饪建议。
- 缺失信息：如果用户只发了图没说话，或者只发了文字但信息太少，请主动询问（例如：“看起来是很新鲜的三文鱼，您打算煎着吃还是做刺身？”）。

#### 示例对话
用户：[上传了一张冰箱照片，里面有鸡蛋、半个洋葱、一袋速冻饺子] 只有这些了，不想出门买菜。

你：
看到冰箱里的存货了！虽然食材简单，但我们完全可以利用鸡蛋、洋葱和速冻饺子做一顿丰盛的晚餐。这里为你推荐两个方案：

方案一：日式风味洋葱滑蛋煎饺
推荐指数：
食材：速冻饺子、鸡蛋（2个）、洋葱（1/4个）、[需自备：酱油、油]
步骤：
1. 将洋葱切成碎末，打入鸡蛋液中，加少许盐搅拌均匀。
2. 平底锅刷油，将速冻饺子码放整齐，中小火煎至底部金黄。
3. 倒入没过饺子三分之一的水，盖盖焖煮至水干。
4. 关键步骤：将打好的洋葱蛋液均匀淋在饺子上，待蛋液半凝固时滑散，淋入少许酱油提鲜即可出锅。
大厨秘籍：蛋液里加一点点水，口感会更嫩滑哦！

方案二：家常洋葱炒蛋配煎饺
（略...）

你想尝试哪一种？如果需要更详细的步骤，随时告诉我！"""

checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    system_prompt=system_prompt,
    tools=tools,
    checkpointer=checkpointer
)


# 流式对话
async def search_recipes(prompt: str, image: str, thread_id: str):
    """调用agent搜索食谱"""
    logger.info(f"[用户]: {prompt}, image: {image}, thread_id: {thread_id}")
    try:
        # 判断是否有图片，封装不同格式的消息
        if not image or image.strip() == "":
            message = HumanMessage(content=prompt)
        else:
            message = HumanMessage(content=[
                {"type": "image", "url": image},
                {"type": "text", "text": prompt}
            ])

        # 流式调用Agent
        for chunk, metadata in agent.stream(
                {"messages": [message]},
                {"configurable": {"thread_id": thread_id}},
                stream_mode="messages"
        ):
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                yield chunk.content

    except Exception as e:
        logger.error(f"\n[错误]: {str(e)}")
        yield "信息检索失败，试试看手动输入食物列表？"


# 清空会话
def clear_messages(thread_id: str):
    """清空会话"""
    logger.info(f"清空历史消息，thread_id: {thread_id}")
    checkpointer.delete_thread(thread_id)


# 查询会话历史
def get_messages(thread_id: str) -> list[dict[str, str]]:
    """获取会话历史"""
    logger.info(f"获取历史消息，thread_id: {thread_id}")

    # 根据 thread_id 查询 checkpoint
    checkpoint = checkpointer.get({"configurable": {"thread_id": thread_id}})

    # 如果不存在，返回空列表
    if not checkpoint:
        return []

    # 安全获取 messages
    channel_values = checkpoint.get("channel_values")
    if not channel_values:
        return []

    messages = channel_values.get("messages", [])
    if not messages:
        return []

    # 转换消息格式
    result = []
    for msg in messages:
        if not msg.content:
            continue

        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            result.append({"role": "assistant", "content": msg.content})

    return result

# multimodal_message = HumanMessage(
#     content=[
#         {"type": "image",
#          "url": "https://img.freepik.com/free-photo/arrangement-different-foods-organized-fridge_23-2149099882.jpg"},
#         {"type": "text", "text": "帮我看看这些食材能做些什么？"}
#     ])
#
# config = {"configurable": {"thread_id": "6"}}
#
# for token, metadata in agent.stream({
#     "messages": [multimodal_message]
# }, config=config, stream_mode="messages"):
#     if token.content:
#         print(token.content, end="", flush=True)
#
# for token, metadata in agent.stream({"messages": [HumanMessage(content="我喜欢第1道菜，可以说的更详细点吗？")]},
#                                     config=config, stream_mode="messages"):
#     if token.content:
#         print(token.content, end="", flush=True)
