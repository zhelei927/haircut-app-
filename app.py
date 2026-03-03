import streamlit as st
import os
import requests
import random
import time
import base64

# ==========================================
# 核心逻辑 (复用自 haircut_challenge.py)
# ==========================================

ARK_API_URL = "https://ark-cn-beijing.bytedance.net/api/v3/images/generations"
ARK_MODEL = "ep-20260301145452-v2dpg"

# 从环境变量或 Streamlit Secrets 获取 API Key
# 优先使用 Session State 中的 Key，其次是 Streamlit Secrets，最后是环境变量
def get_api_key():
    if "api_key" in st.session_state and st.session_state["api_key"]:
        return st.session_state["api_key"]
    # 检查 Streamlit Cloud 的 Secrets 配置
    if "ARK_API_KEY" in st.secrets:
        return st.secrets["ARK_API_KEY"]
    return os.environ.get("ARK_API_KEY", "")

def download_image_to_bytes(url):
    """下载图片并返回二进制数据"""
    if not url:
        return None
    try:
        response = requests.get(url)
        response.raise_for_status()
        return response.content
    except Exception as e:
        st.error(f"图片下载失败: {e}")
        return None

def call_ark_api(api_key, prompt):
    """调用 Ark API 生成图片 (Text-to-Image)"""
    if not api_key:
        st.warning("⚠️ 未检测到 API Key，正在使用模拟模式...")
        time.sleep(1)
        return None

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    payload = {
        "model": ARK_MODEL,
        "prompt": prompt,
        "sequential_image_generation": "disabled",
        "response_format": "url",
        "size": "2K",
        "stream": False,
        "watermark": True
    }
    
    try:
        response = requests.post(ARK_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        
        result = response.json()
        if 'data' in result and len(result['data']) > 0:
            return result['data'][0]['url']
        else:
            st.error(f"API 响应异常: {result}")
            return None
    except Exception as e:
        st.error(f"API 请求失败: {e}")
        return None

def upload_image_to_tmp(image_bytes):
    """上传内存中的图片到 tmpfiles.org 获取 URL"""
    url = "https://tmpfiles.org/api/v1/upload"
    try:
        files = {'file': ('uploaded.jpg', image_bytes, 'image/jpeg')}
        response = requests.post(url, files=files)
        
        if response.status_code == 200:
            data = response.json()
            if data['status'] == 'success':
                page_url = data['data']['url']
                # 转换 raw url
                if "/dl/" not in page_url:
                     raw_url = page_url.replace("tmpfiles.org/", "tmpfiles.org/dl/")
                else:
                     raw_url = page_url
                return raw_url
    except Exception as e:
        st.error(f"上传过程出错: {e}")
    return None

def call_ark_img2img_api(api_key, prompt, image_bytes):
    """调用 Ark API 图生图 (Image-to-Image)"""
    if not api_key:
        return None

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
        "model": ARK_MODEL,
        "prompt": prompt,
        "image": image_url, 
        "sequential_image_generation": "disabled",
        "response_format": "url",
        "size": "2K",
        "stream": False,
        "watermark": True
    }
    
    try:
        response = requests.post(ARK_API_URL, headers=headers, json=payload)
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

def analyze_face_mock():
    """模拟脸型分析"""
    time.sleep(1)
    face_types = [
        {"type": "圆脸", "advice": "建议选择增加头顶高度的发型，避免过于厚重的齐刘海。", "color": "冷棕色或黑茶色"},
        {"type": "方脸", "advice": "建议选择柔和的卷发或侧分，修饰下颌线条。", "color": "暖棕色或红棕色"},
        {"type": "长脸", "advice": "建议选择带有刘海的发型，增加脸部宽度感。", "color": "浅金棕色或亚麻色"},
        {"type": "鹅蛋脸", "advice": "您拥有完美的脸型，几乎适合所有发型！尝试大胆的短发吧。", "color": "任何颜色"}
    ]
    return random.choice(face_types)

# ==========================================
# Streamlit UI
# ==========================================

st.set_page_config(page_title="理发前必测挑战", page_icon="💇‍♀️")

st.title("💇‍♀️ 理发前必测挑战 (AI Haircut)")
st.markdown("上传你的照片，AI 帮你分析脸型，并生成超真实的发型试戴效果！")

# 侧边栏：API Key 设置
with st.sidebar:
    st.header("⚙️ 设置")
    api_key_input = st.text_input("Ark API Key", type="password", value=os.environ.get("ARK_API_KEY", ""))
    if api_key_input:
        st.session_state["api_key"] = api_key_input
    
    st.info("提示：您可以将 API Key 设置为环境变量 `ARK_API_KEY` 以免每次输入。")

# 1. 上传图片
uploaded_file = st.file_uploader("📸 请上传一张正脸照片", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 显示上传的图片
    st.image(uploaded_file, caption="您的照片", width=300)
    
    # 状态管理：初始化
    if "analysis_done" not in st.session_state:
        st.session_state.analysis_done = False
        st.session_state.face_result = None
        st.session_state.references = []
    
    # 2. 分析脸型按钮
    if st.button("🔍 开始分析脸型"):
        with st.spinner("AI 正在扫描您的面部特征..."):
            result = analyze_face_mock()
            st.session_state.face_result = result
            st.session_state.analysis_done = True
            
            # 生成参考图 Prompt
            prompts = [
                f"A photorealistic portrait of a woman with a {result['type']} shape, hairstyle: Air bangs with long wavy hair, {result['advice']}, high quality, studio lighting, fashion photography",
                f"A photorealistic portrait of a woman with a {result['type']} shape, hairstyle: Short bob cut, layered, {result['advice']}, elegant, trendy, high resolution",
                f"A photorealistic portrait of a woman with a {result['type']} shape, hairstyle: French lazy curls, romantic style, {result['advice']}, cinematic lighting, 8k"
            ]
            
            # 预生成参考图链接 (Mock 或 真实调用)
            refs = []
            api_key = get_api_key()
            
            progress_bar = st.progress(0)
            for i, p in enumerate(prompts):
                ref_id = i + 1
                if api_key:
                    img_url = call_ark_api(api_key, p)
                    if img_url:
                        refs.append({"id": ref_id, "desc": f"推荐发型 {ref_id}", "url": img_url, "prompt": p})
                    else:
                        refs.append({"id": ref_id, "desc": f"推荐发型 {ref_id} (生成失败)", "url": "https://via.placeholder.com/300?text=Error", "prompt": p})
                else:
                    # 模拟模式占位图
                    refs.append({"id": ref_id, "desc": f"推荐发型 {ref_id} (模拟)", "url": f"https://via.placeholder.com/300/FFB6C1/000000?text=Style+{ref_id}", "prompt": p})
                progress_bar.progress((i + 1) / 3)
            
            st.session_state.references = refs

    # 3. 显示结果与交互
    if st.session_state.analysis_done and st.session_state.face_result:
        res = st.session_state.face_result
        st.success(f"诊断完成！您的脸型是：**{res['type']}**")
        st.info(f"💡 **发型建议**：{res['advice']}")
        st.markdown(f"🎨 **推荐发色**：{res['color']}")
        
        st.divider()
        st.subheader("💇‍♀️ 为您精选的 3 款发型")
        
        cols = st.columns(3)
        selected_ref_id = None
        
        # 使用 Radio 选择发型
        ref_options = [f"发型 {r['id']}" for r in st.session_state.references]
        selected_option = st.radio("请选择您想尝试的发型：", ref_options, horizontal=True)
        
        # 找到选中的发型对象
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
                st.error("请先配置 API Key 才能使用真实换发功能！")
            else:
                with st.spinner("正在施展魔法... (上传图片 -> AI 融合 -> 生成)"):
                    # 读取上传文件的字节流
                    uploaded_file.seek(0)
                    file_bytes = uploaded_file.read()
                    
                    # 构建 Prompt
                    final_prompt = f"A high-quality portrait, merging the user's face with the hairstyle: {selected_ref['desc']}. Photorealistic, 8k resolution, cinematic lighting. Based on {selected_ref['prompt']}"
                    
                    result_url = call_ark_img2img_api(api_key, final_prompt, file_bytes)
                    
                    if result_url:
                        st.balloons()
                        st.image(result_url, caption="✨ 您的最终效果图", width=500)
                        st.success("生成成功！建议保存图片并咨询您的理发师。")
                    else:
                        st.error("生成失败，请重试。")

