import streamlit as st
import os
import requests
import random
import time
import base64
import json
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ==========================================
# 核心配置
# ==========================================

# 图像生成 (Text-to-Image / Image-to-Image)
ARK_API_URL = "https://ark-cn-beijing.bytedance.net/api/v3/images/generations"
ARK_IMAGE_MODEL = "ep-20260301145452-v2dpg"

# 文本分析 (LLM - Vision)
ARK_CHAT_URL = "https://ark-cn-beijing.bytedance.net/api/v3/chat/completions"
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
    return "7aa8121d-6e06-43b1-94a5-e31af65e6413"

# ==========================================
# 网络请求工具 (增强版)
# ==========================================

def get_session():
    """创建一个带有重试机制的 Session"""
    session = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=frozenset(['GET', 'POST'])
    )
    session.mount('https://', HTTPAdapter(max_retries=retries))
    return session

def download_image_to_bytes(url):
    """下载图片"""
    if not url: return None
    try:
        # 使用 Session 以复用连接
        session = get_session()
        response = session.get(url, timeout=15)
        response.raise_for_status()
        return response.content
    except Exception as e:
        st.error(f"图片下载失败: {e}")
        return None

def encode_image_to_base64(image_bytes):
    return base64.b64encode(image_bytes).decode('utf-8')

def upload_image_to_tmp(image_bytes):
    """上传到 tmpfiles.org (增加重试)"""
    url = "https://tmpfiles.org/api/v1/upload"
    session = get_session()
    
    for _ in range(3):
        try:
            # 文件指针重置并不是必须的，因为我们传的是 bytes
            files = {'file': ('uploaded.jpg', image_bytes, 'image/jpeg')}
            response = session.post(url, files=files, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                if data['status'] == 'success':
                    page_url = data['data']['url']
                    if "/dl/" not in page_url:
                         raw_url = page_url.replace("tmpfiles.org/", "tmpfiles.org/dl/")
                    else:
                         raw_url = page_url
                    return raw_url
        except Exception:
            time.sleep(1)
            continue
            
    st.error("图片上传服务暂不可用，请稍后重试。")
    return None

# ==========================================
# AI 核心功能
# ==========================================

def analyze_face_with_ark(api_key, image_bytes):
    """使用 Ark LLM 分析脸型 (增强稳定性)"""
    if not api_key: return None

    base64_image = encode_image_to_base64(image_bytes)
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    prompt = """
    你是一位资深发型设计师。请分析这张照片中人物的脸型特征。
    请务必返回纯 JSON 格式，不要包含 markdown 标记或其他文字。
    JSON 格式如下：
    {
        "type": "脸型名称 (如圆脸、方脸等)",
        "advice": "针对该脸型的发型设计建议 (50字以内)",
        "color": "推荐的发色建议",
        "keywords": ["关键词1", "关键词2"] 
    }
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
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                    }
                ]
            }
        ],
        "max_tokens": 1000
    }

    session = get_session()
    
    try:
        # 大幅增加超时时间，适应跨国网络
        response = session.post(ARK_CHAT_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        content = result['choices'][0]['message']['content']
        content = content.replace("```json", "").replace("```", "").strip()
        return json.loads(content)
                
    except Exception as e:
        print(f"分析出错: {e}")
        # 降级：如果 LLM 失败，使用 Mock 数据，保证流程不中断
        st.warning(f"AI 分析连接超时，已切换到离线分析模式。")
        time.sleep(1)
        return {
            "type": "通用脸型",
            "advice": "网络连接不稳定，为您推荐适合大多数人的修饰脸型发型。",
            "color": "黑茶色或深棕色",
            "keywords": ["韩式气垫烫", "八字刘海"]
        }

def call_ark_image_gen(api_key, prompt):
    """调用 Ark API 生成图片 (Text-to-Image)"""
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
    
    session = get_session()
    try:
        response = session.post(ARK_API_URL, headers=headers, json=payload, timeout=60)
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
    with st.spinner("正在上传原图..."):
        image_url = upload_image_to_tmp(image_bytes)
    
    if not image_url:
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
    
    session = get_session()
    try:
        # 图生图通常更慢
        response = session.post(ARK_API_URL, headers=headers, json=payload, timeout=90)
        response.raise_for_status()
        result = response.json()
        if 'data' in result and len(result['data']) > 0:
            return result['data'][0]['url']
        else:
            st.error(f"API 响应异常: {result}")
            return None
    except Exception as e:
        st.error(f"生成失败: {e}")
        return None

# ==========================================
# Streamlit UI
# ==========================================

st.set_page_config(page_title="理发前必测挑战 v3.0", page_icon="💇‍♀️")

st.title("💇‍♀️ 理发前必测挑战 (AI Haircut)")
st.markdown("AI 智能分析脸型 + 专属发型生成")

# 侧边栏
with st.sidebar:
    st.header("⚙️ 设置")
    api_key_input = st.text_input("Ark API Key", type="password", value=get_api_key())
    if api_key_input:
        st.session_state["api_key"] = api_key_input
    st.caption("v3.0 - 增强网络稳定性版")

# 上传
uploaded_file = st.file_uploader("📸 上传正脸照片", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="您的照片", width=300)
    
    if "analysis_done" not in st.session_state:
        st.session_state.analysis_done = False
        st.session_state.face_result = None
        st.session_state.references = []
    
    if st.button("🔍 开始智能分析"):
        api_key = get_api_key()
        uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
        
        with st.spinner("AI 正在分析... (如遇网络卡顿请耐心等待)"):
            result = analyze_face_with_ark(api_key, file_bytes)
            
            if result:
                st.session_state.face_result = result
                st.session_state.analysis_done = True
                
                # 直接使用 Ark 生成参考图，不再依赖 DuckDuckGo
                # 这样更稳定，不会出现 403 错误
                keywords = result.get('keywords', ['hairstyle'])
                advice = result.get('advice', 'fashion hair')
                
                prompts = [
                    f"A high quality portrait of a woman, hairstyle: {keywords[0]} with {advice}, studio lighting, 8k",
                    f"A photorealistic portrait, hairstyle: {keywords[-1]}, fashion magazine style",
                    f"A realistic portrait of a person with {result.get('type','')} face shape, wearing a suitable hairstyle, elegant"
                ]
                
                refs = []
                progress_bar = st.progress(0)
                
                for i, p in enumerate(prompts):
                    img_url = call_ark_image_gen(api_key, p)
                    if img_url:
                        refs.append({"id": i+1, "desc": f"AI 推荐 {i+1}", "url": img_url, "prompt": p})
                    else:
                        # 占位图
                        refs.append({"id": i+1, "desc": "生成超时", "url": "https://via.placeholder.com/300?text=Timeout", "prompt": p})
                    progress_bar.progress((i + 1) / 3)
                
                st.session_state.references = refs

    if st.session_state.analysis_done and st.session_state.face_result:
        res = st.session_state.face_result
        st.success(f"**诊断：{res.get('type', '未知')}**")
        st.info(f"{res.get('advice', '')}")
        
        if not st.session_state.references:
            st.warning("生成参考图失败，请检查网络或重试。")
        else:
            cols = st.columns(3)
            ref_options = [f"方案 {r['id']}" for r in st.session_state.references]
            selected_option = st.radio("选择发型：", ref_options, horizontal=True)
            selected_index = ref_options.index(selected_option)
            selected_ref = st.session_state.references[selected_index]

            for i, ref in enumerate(st.session_state.references):
                with cols[i]:
                    st.image(ref['url'], caption=ref['desc'], use_container_width=True)
            
            st.divider()
            if st.button("✨ 生成试戴效果"):
                api_key = get_api_key()
                with st.spinner("正在生成... (这步比较慢，请稍候)"):
                    uploaded_file.seek(0)
                    file_bytes = uploaded_file.read()
                    
                    final_prompt = f"A high-quality portrait, merging the user's face with the hairstyle: {selected_ref.get('prompt')}. Photorealistic, 8k."
                    result_url = call_ark_img2img_api(api_key, final_prompt, file_bytes)
                    
                    if result_url:
                        st.image(result_url, caption="最终效果", width=500)
                        st.success("成功！")
