"""Small local UI for the climbing trajectory demo."""

from pathlib import Path
import tempfile

import streamlit as st

from demo import SAMPLE, analyze


st.set_page_config(page_title="攀岩轨迹 Demo", layout="wide")
st.title("攀岩轨迹 Demo")
st.caption("固定机位视频 → 四肢/躯干姿态追踪 → 彩色动态轨迹与线路图")

uploaded = st.file_uploader("上传攀岩视频", type=["mp4", "mov", "m4v"])
use_sample = st.checkbox("使用项目内的公开样例视频", value=True, disabled=uploaded is not None)
fps = st.slider("分析帧率", min_value=5, max_value=20, value=12)
limit = st.slider("最多分析多少秒", min_value=5, max_value=120, value=30)
right_edge = st.slider("姿态识别区域的右边界（画面宽度 %）", min_value=40, max_value=100, value=80 if uploaded is None else 100, help="画面右侧有旁观者时，缩小识别区域可减少串人。原视频仍完整显示。")

if st.button("生成线路图", type="primary"):
    source = None
    if uploaded is not None:
        folder = Path(tempfile.mkdtemp(prefix="climb_upload_"))
        source = folder / uploaded.name
        source.write_bytes(uploaded.getbuffer())
    elif use_sample and SAMPLE.exists():
        source = SAMPLE
    if source is None:
        st.error("请上传视频，或下载并选择项目样例视频。")
    else:
        bar = st.progress(0, text="正在识别姿态并绘制轨迹")
        try:
            output = Path(tempfile.mkdtemp(prefix="climb_result_"))
            result = analyze(source, output, target_fps=fps, max_seconds=limit, roi_right=right_edge / 100, progress=lambda x: bar.progress(x, text="正在识别姿态并绘制轨迹"))
            bar.progress(1.0, text="完成")
            st.session_state["result"] = {key: str(value) for key, value in result.items()}
        except Exception as exc:
            st.exception(exc)

if "result" in st.session_state:
    result = st.session_state["result"]
    st.info(f"识别到姿态的帧数：{result['frames_with_pose']} / {result['frames']}")
    left, right = st.columns(2)
    with left:
        st.subheader("动态轨迹")
        st.video(result["video"])
        st.download_button("下载轨迹视频", Path(result["video"]).read_bytes(), file_name="trajectory.mp4", mime="video/mp4")
    with right:
        st.subheader("完整线路图")
        st.image(result["route_map"], width="stretch")
        st.download_button("下载线路图", Path(result["route_map"]).read_bytes(), file_name="route_map.png", mime="image/png")
    st.download_button("下载逐帧关键点 JSON", Path(result["landmarks"]).read_bytes(), file_name="landmarks.json", mime="application/json")

st.caption("当前颜色表示身体部位；线条是身体关键点在画面中的轨迹，不是岩点连接或能量效率。")
