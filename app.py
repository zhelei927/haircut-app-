import streamlit as st
import os
import requests
import random
import time
import base64
import json
from PIL import Image
from io import BytesIO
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
# 网络请求工具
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
    if not url: return None
    try:
        session = get_session()
        response = session.get(url, timeout=10)
        response.raise_for_status()
        return response.content
    except Exception:
        return None

def compress_image(image_bytes, max_size=1024):
    """压缩图片，加快上传和分析速度"""
    try:
        img = Image.open(BytesIO(image_bytes))
        # 如果是 RGBA (png), 转 RGB
        if img.mode == 'RGBA':
            img = img.convert('RGB')
            
        # 计算缩放比例
        width, height = img.size
        if max(width, height) > max_size:
            ratio = max_size / max(width, height)
            new_width = int(width * ratio)
            new_height = int(height * ratio)
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # 转回 bytes
        buffer = BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()
    except Exception as e:
        print(f"压缩失败: {e}")
        return image_bytes # 失败则返回原图

def encode_image_to_base64(image_bytes):
    return base64.b64encode(image_bytes).decode('utf-8')

def upload_image_to_tmp(image_bytes):
    """上传到 tmpfiles.org"""
    url = "https://tmpfiles.org/api/v1/upload"
    session = get_session()
    
    # 再次尝试压缩以确保上传成功率
    compressed_bytes = compress_image(image_bytes, max_size=800)
    
    for _ in range(3):
        try:
            files = {'file': ('uploaded.jpg', compressed_bytes, 'image/jpeg')}
            response = session.post(url, files=files, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                if data['status'] == 'success':
                    page_url = data['data']['url']
                    if "/dl/" not in page_url:
                         return page_url.replace("tmpfiles.org/", "tmpfiles.org/dl/")
                    return page_url
        except Exception:
            time.sleep(1)
            continue
    return None

# ==========================================
# AI 核心功能
# ==========================================

def analyze_face_with_ark(api_key, image_bytes, status_container):
    """使用 Ark LLM 分析脸型"""
    if not api_key: return None

    # 1. 压缩图片
    status_container.update(label="正在优化图片大小...", state="running")
    compressed_bytes = compress_image(image_bytes)
    base64_image = encode_image_to_base64(compressed_bytes)
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    # 2. 构造 Prompt (精简版)
    prompt = """
    分析这张人像的脸型。返回JSON格式：
    {
        "type": "脸型(如圆脸、方脸、长脸、鹅蛋脸)",
        "advice": "发型建议(30字内)",
        "color": "推荐发色",
        "keywords": ["发型关键词1", "发型关键词2"] 
    }
    只返回JSON。
    """

    payload = {
        "model": ARK_LLM_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]
            }
        ],
        "max_tokens": 500 # 减少 token 数以加快速度
    }

    session = get_session()
    
    # 3. 调用 API
    status_container.update(label="AI 正在思考 (可能需要10秒)...", state="running")
    try:
        response = session.post(ARK_CHAT_URL, headers=headers, json=payload, timeout=45)
        response.raise_for_status()
        result = response.json()
        content = result['choices'][0]['message']['content']
        content = content.replace("```json", "").replace("```", "").strip()
        return json.loads(content)
                
    except Exception as e:
        print(f"分析出错: {e}")
        # 降级
        return {
            "type": "通用脸型",
            "advice": "AI 连接超时，为您推荐通用百搭发型。",
            "color": "深棕色",
            "keywords": ["修饰脸型", "气质卷发"]
        }

def call_ark_image_gen(api_key, prompt):
    """调用 Ark API 生成图片"""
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
        "size": "1024*1024", # 使用标准比例
        "stream": False,
        "watermark": False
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
    """调用 Ark API 图生图"""
    if not api_key: return None

    # 上传图片获取 URL
    with st.spinner("正在上传原图..."):
        image_url = upload_image_to_tmp(image_bytes)
    
    if not image_url:
        st.error("图片上传失败，无法生成试戴图。")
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
        "size": "1024*1024",
        "stream": False,
        "watermark": False
    }
    
    session = get_session()
    try:
        response = session.post(ARK_API_URL, headers=headers, json=payload, timeout=90)
        response.raise_for_status()
        result = response.json()
        if 'data' in result and len(result['data']) > 0:
            return result['data'][0]['url']
        else:
            st.error(f"生成失败: {result}")
            return None
    except Exception as e:
        st.error(f"请求超时: {e}")
        return None

# ==========================================
# Streamlit UI
# ==========================================

st.set_page_config(page_title="理发前必测挑战 v3.1", page_icon="💇‍♀️")

st.title("💇‍♀️ 理发前必测挑战 (AI Haircut)")
st.caption("v3.1 极速版 - 自动压缩图片，优化响应速度")

# 侧边栏
with st.sidebar:
    st.header("⚙️ 设置")
    api_key_input = st.text_input("Ark API Key", type="password", value=get_api_key())
    if api_key_input:
        st.session_state["api_key"] = api_key_input

# 上传
uploaded_file = st.file_uploader("📸 上传正脸照片 (支持大图自动压缩)", type=["jpg", "jpeg", "png"])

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
        
        # 使用 status 显示多步进度
        with st.status("AI 正在工作中...", expanded=True) as status:
            
            # 1. 分析脸型
            result = analyze_face_with_ark(api_key, file_bytes, status)
            
            if result:
                st.session_state.face_result = result
                st.session_state.analysis_done = True
                status.write(f"✅ 脸型分析完成: {result.get('type')}")
                
                # 2. 生成参考图
                status.update(label="正在为您设计专属发型 (生成参考图)...", state="running")
                
                keywords = result.get('keywords', ['hairstyle'])
                advice = result.get('advice', 'fashion hair')
                
                prompts = [
                    f"A high quality portrait of a woman, hairstyle: {keywords[0]}, {advice}, soft lighting, 8k",
                    f"A photorealistic portrait, hairstyle: {keywords[-1]}, fashion style",
                    f"A realistic portrait, hairstyle suitable for {result.get('type','')} face"
                ]
                
                refs = []
                # 并行生成太慢，改为串行显示进度
                for i, p in enumerate(prompts):
                    status.write(f"正在生成第 {i+1}/3 款发型推荐...")
                    img_url = call_ark_image_gen(api_key, p)
                    if img_url:
                        refs.append({"id": i+1, "desc": f"AI 推荐 {i+1}", "url": img_url, "prompt": p})
                    else:
                        refs.append({"id": i+1, "desc": "生成超时", "url": "https://via.placeholder.com/300?text=Timeout", "prompt": p})
                
                st.session_state.references = refs
                status.update(label="✅ 全部完成！", state="complete", expanded=False)
            else:
                status.update(label="❌ 分析失败", state="error")
                st.error("分析失败，请检查 API Key 或重试。")

    if st.session_state.analysis_done and st.session_state.face_result:
        res = st.session_state.face_result
        st.success(f"**诊断：{res.get('type', '未知')}**")
        st.info(f"{res.get('advice', '')}")
        
        if st.session_state.references:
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
                    # 同样先压缩再图生图
                    compressed_bytes = compress_image(file_bytes, max_size=1024)
                    
                    final_prompt = f"A high-quality portrait, merging the user's face with the hairstyle: {selected_ref.get('prompt')}. Photorealistic, 8k."
                    result_url = call_ark_img2img_api(api_key, final_prompt, compressed_bytes)
                    
                    if result_url:
                        st.image(result_url, caption="最终效果", width=500)
                        st.success("成功！")
