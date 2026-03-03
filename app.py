import streamlit as st
import os
import requests
import random
import time
import base64
import json
from duckduckgo_search import DDGS

# ==========================================
# 核心配置
# ==========================================

# 图像生成 (Text-to-Image / Image-to-Image)
ARK_API_URL = "https://ark-cn-beijing.bytedance.net/api/v3/images/generations"
ARK_IMAGE_MODEL = "ep-20260301145452-v2dpg"

# 文本分析 (LLM - Vision)
ARK_CHAT_URL = "https://ark-cn-beijing.bytedance.net/api/v3/chat/completions"
# 用户提供的 Endpoint ID
ARK_LLM_MODEL = "ep-20260228150900-9b26x" 

# 获取 API Key
def get_api_key():
    if "api_key" in st.session_state and st.session_state["api_key"]:
        return st.session_state["api_key"]
    if "ARK_API_KEY" in st.secrets:
        return st.secrets["ARK_API_KEY"]
    env_key = os.environ.get("ARK_API_KEY", "")
    if env_key:
        return env_key
    # Fallback to the key user provided earlier
    return "7aa8121d-6e06-43b1-94a5-e31af65e6413"

# ==========================================
# 工具函数
# ==========================================

def download_image_to_bytes(url):
    """下载图片并返回二进制数据"""
    if not url:
        return None
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.content
    except Exception as e:
        st.error(f"图片下载失败: {e}")
        return None

def encode_image_to_base64(image_bytes):
    """将图片字节流转换为 Base64 字符串"""
    return base64.b64encode(image_bytes).decode('utf-8')

def upload_image_to_tmp(image_bytes):
    """上传内存中的图片到 tmpfiles.org 获取 URL"""
    url = "https://tmpfiles.org/api/v1/upload"
    try:
        files = {'file': ('uploaded.jpg', image_bytes, 'image/jpeg')}
        response = requests.post(url, files=files, timeout=15)
        
        if response.status_code == 200:
            data = response.json()
            if data['status'] == 'success':
                page_url = data['data']['url']
                if "/dl/" not in page_url:
                     raw_url = page_url.replace("tmpfiles.org/", "tmpfiles.org/dl/")
                else:
                     raw_url = page_url
                return raw_url
    except Exception as e:
        st.error(f"上传过程出错: {e}")
    return None

# ==========================================
# AI 核心功能
# ==========================================

def analyze_face_with_ark(api_key, image_bytes):
    """使用 Ark LLM (Vision) 分析脸型"""
    if not api_key:
        return None

    # 转 Base64
    base64_image = encode_image_to_base64(image_bytes)
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    # 构造 Prompt，要求返回 JSON
    prompt = """
    你是一位资深发型设计师。请分析这张照片中人物的脸型特征。
    请务必返回纯 JSON 格式，不要包含 markdown 标记或其他文字。
    JSON 格式如下：
    {
        "type": "脸型名称 (如圆脸、方脸、长脸、鹅蛋脸等)",
        "advice": "针对该脸型的发型设计建议 (50字以内)",
        "color": "推荐的发色建议",
        "search_keywords": ["搜索关键词1", "搜索关键词2"] 
    }
    搜索关键词请提供 2-3 个用于在搜索引擎找发型图的关键词 (例如 '圆脸适合的日系短发', 'round face hairstyle')。
    """

    payload = {
        "model": ARK_LLM_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 1000
    }

    try:
        # 重试机制
        for attempt in range(3):
            try:
                response = requests.post(ARK_CHAT_URL, headers=headers, json=payload, timeout=30)
                response.raise_for_status()
                result = response.json()
                content = result['choices'][0]['message']['content']
                
                # 清理可能的 markdown 标记
                content = content.replace("```json", "").replace("```", "").strip()
                return json.loads(content)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                if attempt == 2: raise
                time.sleep(1)
                
    except Exception as e:
        st.error(f"脸型分析失败: {e}")
        # 降级方案
        return {
            "type": "分析超时",
            "advice": "网络连接不稳定，建议您检查网络或重试。系统已自动为您推荐通用发型。",
            "color": "自然棕色",
            "search_keywords": ["修饰脸型发型 女", "显瘦发型"]
        }

def search_hairstyles_duckduckgo(keywords):
    """使用 DuckDuckGo 搜索真实发型图片"""
    results = []
    try:
        with DDGS() as ddgs:
            # 合并关键词进行搜索
            query = " ".join(keywords[:2]) + " 发型 真实照片"
            # 搜索图片
            ddgs_images = ddgs.images(query, max_results=3)
            
            for i, img in enumerate(ddgs_images):
                results.append({
                    "id": i + 1,
                    "desc": f"推荐发型 {i+1} (来自网络)",
                    "url": img['image'],
                    "prompt": img['title'] # 用标题作为 prompt 的一部分
                })
    except Exception as e:
        st.warning(f"搜索图片失败 ({e})，将切换为 AI 生成模式。")
        return []
        
    return results

def call_ark_image_gen(api_key, prompt):
    """调用 Ark API 生成图片 (作为搜索失败的备选)"""
    if not api_key: return None
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    payload = {
        "model": ARK_IMAGE_MODEL,
        "prompt": prompt,
        "sequential_image_generation": "disabled",
        "response_format": "url",
        "size": "2K",
        "stream": False,
        "watermark": True
    }
    
    try:
        response = requests.post(ARK_API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        if 'data' in result and len(result['data']) > 0:
            return result['data'][0]['url']
    except Exception:
        return None
    return None

def call_ark_img2img_api(api_key, prompt, image_bytes):
    """调用 Ark API 图生图 (Image-to-Image)"""
    if not api_key: return None

    # 上传图片获取 URL
    with st.spinner("正在上传图片到临时服务器..."):
        image_url = upload_image_to_tmp(image_bytes)
    
    if not image_url:
        st.error("无法获取图片 URL，跳过生成。")
        return None

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    payload = {
        "model": ARK_IMAGE_MODEL,
        "prompt": prompt,
        "image": image_url, 
        "sequential_image_generation": "disabled",
        "response_format": "url",
        "size": "2K",
        "stream": False,
        "watermark": True
    }
    
    try:
        # 增加超时时间到 60秒
        response = requests.post(ARK_API_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        
        result = response.json()
        if 'data' in result and len(result['data']) > 0:
            return result['data'][0]['url']
        else:
            st.error(f"API 响应异常: {result}")
            return None
    except Exception as e:
        st.error(f"Image-to-Image 调用失败: {e}")
        return None

# ==========================================
# Streamlit UI
# ==========================================

st.set_page_config(page_title="理发前必测挑战 v2.0", page_icon="💇‍♀️")

st.title("💇‍♀️ 理发前必测挑战 (AI Haircut)")
st.markdown("上传你的照片，AI **真正看懂**你的脸型，并搜索真实发型为你试戴！")

# 侧边栏：API Key 设置
with st.sidebar:
    st.header("⚙️ 设置")
    api_key_input = st.text_input("Ark API Key", type="password", value=get_api_key())
    if api_key_input:
        st.session_state["api_key"] = api_key_input
    
    st.info(f"当前使用的 LLM 模型: `{ARK_LLM_MODEL}`")

# 1. 上传图片
uploaded_file = st.file_uploader("📸 请上传一张正脸照片", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="您的照片", width=300)
    
    # 状态管理
    if "analysis_done" not in st.session_state:
        st.session_state.analysis_done = False
        st.session_state.face_result = None
        st.session_state.references = []
    
    # 2. 分析脸型按钮
    if st.button("🔍 开始智能分析"):
        api_key = get_api_key()
        
        # 读取图片数据
        uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
        
        with st.spinner("AI 正在仔细观察您的五官特征..."):
            # 调用真实 LLM 分析
            result = analyze_face_with_ark(api_key, file_bytes)
            
            if result:
                st.session_state.face_result = result
                st.session_state.analysis_done = True
                
                # 3. 搜索参考图
                with st.spinner(f"正在为您全网搜索适合【{result.get('type', '该脸型')}】的发型..."):
                    # 优先尝试 DuckDuckGo 搜索真实图片
                    keywords = result.get('search_keywords', [f"{result.get('type', '')} hairstyle"])
                    refs = search_hairstyles_duckduckgo(keywords)
                    
                    # 如果搜索失败或结果不够，用 AI 生成补齐
                    if len(refs) < 3:
                        param_advice = result.get('advice', 'trendy hairstyle')
                        prompts = [
                            f"A photorealistic portrait of a woman, hairstyle: {param_advice}, high quality, fashion photography, front view",
                            f"A photorealistic portrait, hairstyle: {keywords[0]}, elegant, 8k",
                            f"A photorealistic portrait, hairstyle: short bob or long waves suitable for {result.get('type', 'face')}, studio lighting"
                        ]
                        for i in range(len(refs), 3):
                            img_url = call_ark_image_gen(api_key, prompts[i])
                            if img_url:
                                refs.append({"id": i+1, "desc": f"AI 推荐发型 {i+1}", "url": img_url, "prompt": prompts[i]})
                    
                    st.session_state.references = refs
            else:
                st.error("分析失败，请检查 API Key 或网络连接。")

    # 3. 显示结果与交互
    if st.session_state.analysis_done and st.session_state.face_result:
        res = st.session_state.face_result
        
        # 结果展示卡片
        with st.container():
            st.success(f"**诊断结果：{res.get('type', '未知脸型')}**")
            st.info(f"💡 **专家建议**：{res.get('advice', '暂无建议')}")
            st.caption(f"🎨 推荐发色：{res.get('color', '自然色')}")
        
        st.divider()
        st.subheader("💇‍♀️ 为您精选的参考发型")
        
        if not st.session_state.references:
            st.warning("抱歉，未能找到合适的参考图，请重试。")
        else:
            cols = st.columns(3)
            ref_options = [f"发型 {r['id']}" for r in st.session_state.references]
            selected_option = st.radio("请选择您想尝试的发型：", ref_options, horizontal=True)
            
            # 找到选中的发型
            selected_index = ref_options.index(selected_option)
            selected_ref = st.session_state.references[selected_index]

            # 展示图片
            for i, ref in enumerate(st.session_state.references):
                with cols[i]:
                    st.image(ref['url'], caption=ref['desc'], use_container_width=True)
            
            # 4. 生成最终效果
            st.divider()
            if st.button("✨ 生成我的试发效果图"):
                api_key = get_api_key()
                if not api_key:
                    st.error("请配置 API Key。")
                else:
                    with st.spinner("正在进行发型融合... (这可能需要 30 秒)"):
                        uploaded_file.seek(0)
                        file_bytes = uploaded_file.read()
                        
                        # 构建 Prompt
                        final_prompt = f"A high-quality portrait, merging the user's face with the hairstyle shown in the reference image. Hairstyle description: {selected_ref.get('prompt', 'trendy hairstyle')}. Photorealistic, 8k resolution, cinematic lighting."
                        
                        result_url = call_ark_img2img_api(api_key, final_prompt, file_bytes)
                        
                        if result_url:
                            st.balloons()
                            st.image(result_url, caption="✨ 您的专属试发效果", width=500)
                            st.success("生成成功！长按或右键可保存图片。")
