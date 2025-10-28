# 文件：tongue_analysis_app.py
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import io
import matplotlib.pyplot as plt
import cv2
import base64

# 设置页面
st.set_page_config(
    page_title="舌苔分析中医体质识别系统",
    page_icon="👅",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 应用标题和介绍
st.title("👅 舌苔分析中医体质识别系统")
st.markdown("""
欢迎使用基于深度学习的舌苔分析系统！本系统通过分析您的舌苔照片，结合中医理论，
识别您的体质类型并提供个性化的养生建议。
""")

# 侧边栏
st.sidebar.title("使用说明")
st.sidebar.markdown("""
1. 上传一张清晰的舌苔照片
2. 点击"分析舌苔"按钮
3. 查看体质分析和养生建议
4. 获取个性化饮食和生活建议

**注意事项：**
- 请确保照片光线充足
- 舌苔部分清晰可见
- 避免过饱或过饿时拍照
- 拍照前2小时避免食用染色食物
""")

# 体质类型和特征描述
constitution_data = {
    "平和质": {
        "description": "阴阳气血调和，体态适中，面色红润，精力充沛",
        "tongue_features": "舌淡红，苔薄白",
        "symptoms": "精力充沛，睡眠良好，适应能力强",
        "recommendations": "保持均衡饮食，适度运动，规律作息"
    },
    "气虚质": {
        "description": "元气不足，疲乏、气短、自汗",
        "tongue_features": "舌淡红，舌体胖大，边有齿痕",
        "symptoms": "容易疲乏，气短，自汗，易感冒",
        "recommendations": "多吃益气健脾食物，如黄豆、白扁豆、鸡肉"
    },
    "阳虚质": {
        "description": "阳气不足，畏寒怕冷，手足不温",
        "tongue_features": "舌质淡，舌体胖嫩，边有齿痕，苔白滑",
        "symptoms": "畏寒怕冷，手足不温，喜热饮食",
        "recommendations": "多吃温阳食物，如羊肉、韭菜、生姜"
    },
    "阴虚质": {
        "description": "阴液亏少，口燥咽干，手足心热",
        "tongue_features": "舌红少津，苔少或无苔",
        "symptoms": "手足心热，口燥咽干，大便干燥",
        "recommendations": "多吃滋阴食物，如银耳、百合、芝麻"
    },
    "痰湿质": {
        "description": "痰湿凝聚，形体肥胖，腹部肥满，口黏苔腻",
        "tongue_features": "舌体胖大，舌苔白腻",
        "symptoms": "形体肥胖，腹部肥满，口黏苔腻",
        "recommendations": "饮食清淡，多吃健脾利湿食物，如薏米、赤小豆"
    },
    "湿热质": {
        "description": "湿热内蕴，面垢油光，口苦苔黄腻",
        "tongue_features": "舌质偏红，苔黄腻",
        "symptoms": "面垢油光，易生痤疮，口苦口干",
        "recommendations": "饮食清淡，多吃清热利湿食物，如绿豆、冬瓜"
    },
    "血瘀质": {
        "description": "血行不畅，肤色晦暗，色素沉着",
        "tongue_features": "舌质暗或有瘀点，舌下络脉紫暗",
        "symptoms": "肤色晦暗，色素沉着，易出现瘀斑",
        "recommendations": "多吃活血食物，如山楂、黑豆、玫瑰花茶"
    },
    "气郁质": {
        "description": "气机郁滞，神情抑郁，忧虑脆弱",
        "tongue_features": "舌淡红，苔薄白",
        "symptoms": "神情抑郁，情感脆弱，烦闷不乐",
        "recommendations": "多吃行气解郁食物，如佛手、橙子、玫瑰花"
    },
    "特禀质": {
        "description": "先天失常，生理缺陷，过敏反应",
        "tongue_features": "舌象多样",
        "symptoms": "易过敏，易患哮喘、荨麻疹",
        "recommendations": "饮食清淡均衡，避免过敏原"
    }
}


# 模拟深度学习模型分析舌苔
def analyze_tongue(image):
    """
    模拟深度学习模型分析舌苔
    在实际应用中，这里应该调用训练好的深度学习模型
    """
    # 将图像转换为OpenCV格式
    img_array = np.array(image)

    # 模拟图像分析过程
    # 在实际应用中，这里应该包括预处理、特征提取和模型预测

    # 随机生成一个体质分析结果（模拟）
    # 在实际应用中，这里应该是模型预测的结果
    np.random.seed(hash(image.tobytes()) % 1000)
    constitution_types = list(constitution_data.keys())
    primary_constitution = np.random.choice(constitution_types, p=[0.2, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05])

    # 生成多个可能的体质（模拟混合体质）
    secondary_constitutions = np.random.choice(
        [c for c in constitution_types if c != primary_constitution],
        size=2,
        replace=False
    )

    # 生成舌苔特征分析
    tongue_color = np.random.choice(["淡红", "淡白", "红", "暗红", "紫暗"])
    tongue_coating = np.random.choice(["薄白", "白腻", "黄腻", "少苔", "无苔"])
    tongue_body = np.random.choice(["正常", "胖大", "瘦小", "有齿痕"])

    analysis_result = {
        "primary_constitution": primary_constitution,
        "secondary_constitutions": list(secondary_constitutions),
        "tongue_color": tongue_color,
        "tongue_coating": tongue_coating,
        "tongue_body": tongue_body,
        "confidence": np.random.uniform(0.7, 0.95)
    }

    return analysis_result


# 生成养生建议
def generate_recommendations(constitution_type, analysis_result):
    """根据体质类型生成养生建议"""
    primary_info = constitution_data[constitution_type]

    # 饮食建议
    food_recommendations = {
        "平和质": ["均衡饮食", "多样化食物", "适量摄入各类营养素"],
        "气虚质": ["黄芪", "山药", "大枣", "鸡肉", "糯米"],
        "阳虚质": ["羊肉", "韭菜", "生姜", "核桃", "桂圆"],
        "阴虚质": ["银耳", "百合", "芝麻", "蜂蜜", "豆浆"],
        "痰湿质": ["薏米", "赤小豆", "冬瓜", "白萝卜", "海带"],
        "湿热质": ["绿豆", "黄瓜", "苦瓜", "芹菜", "西瓜皮"],
        "血瘀质": ["山楂", "黑豆", "玫瑰花", "桃仁", "红糖"],
        "气郁质": ["佛手", "橙子", "玫瑰花", "茉莉花", "薄荷"],
        "特禀质": ["清淡饮食", "避免过敏原", "增强免疫力食物"]
    }

    # 生活方式建议
    lifestyle_recommendations = {
        "平和质": ["保持规律作息", "适度运动", "心态平和"],
        "气虚质": ["避免过度劳累", "适度有氧运动", "保证充足睡眠"],
        "阳虚质": ["注意保暖", "多晒太阳", "适度运动增强阳气"],
        "阴虚质": ["避免熬夜", "适度运动不宜过汗", "保持情绪稳定"],
        "痰湿质": ["加强运动", "避免潮湿环境", "控制饮食量"],
        "湿热质": ["保持环境干燥通风", "适度出汗排湿", "避免油腻辛辣"],
        "血瘀质": ["坚持适量运动", "保持心情舒畅", "避免寒冷刺激"],
        "气郁质": ["多参加社交活动", "培养兴趣爱好", "学习放松技巧"],
        "特禀质": ["避免过敏原", "保持环境清洁", "增强免疫力"]
    }

    return {
        "primary_constitution": constitution_type,
        "description": primary_info["description"],
        "tongue_features": primary_info["tongue_features"],
        "symptoms": primary_info["symptoms"],
        "general_recommendations": primary_info["recommendations"],
        "food_recommendations": food_recommendations[constitution_type],
        "lifestyle_recommendations": lifestyle_recommendations[constitution_type]
    }


# 主应用界面
def main():
    # 文件上传区域
    st.header("📤 上传舌苔照片")
    uploaded_file = st.file_uploader(
        "请上传您的舌苔照片",
        type=['jpg', 'jpeg', 'png'],
        help="请确保照片清晰，舌苔部分完整可见"
    )

    if uploaded_file is not None:
        # 显示上传的图片
        image = Image.open(uploaded_file)
        st.image(image, caption="上传的舌苔照片", use_column_width=True)

        # 分析按钮
        if st.button("🔍 分析舌苔"):
            with st.spinner("正在分析舌苔，请稍候..."):
                # 分析舌苔
                analysis_result = analyze_tongue(image)

                # 显示分析结果
                st.header("📊 分析结果")

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("主要体质类型")
                    constitution_type = analysis_result["primary_constitution"]
                    st.metric(
                        label="体质类型",
                        value=constitution_type,
                        delta=f"置信度: {analysis_result['confidence']:.1%}"
                    )

                    st.subheader("舌象特征")
                    st.write(f"舌质颜色: {analysis_result['tongue_color']}")
                    st.write(f"舌苔: {analysis_result['tongue_coating']}")
                    st.write(f"舌体: {analysis_result['tongue_body']}")

                with col2:
                    st.subheader("可能的次要体质")
                    for i, constitution in enumerate(analysis_result["secondary_constitutions"]):
                        st.write(f"{i + 1}. {constitution}")

                # 生成并显示养生建议
                recommendations = generate_recommendations(constitution_type, analysis_result)

                st.header("💡 养生建议")

                st.subheader("体质描述")
                st.info(recommendations["description"])

                st.subheader("典型症状")
                st.warning(recommendations["symptoms"])

                col3, col4 = st.columns(2)

                with col3:
                    st.subheader("饮食建议")
                    for food in recommendations["food_recommendations"]:
                        st.write(f"• {food}")

                with col4:
                    st.subheader("生活方式建议")
                    for lifestyle in recommendations["lifestyle_recommendations"]:
                        st.write(f"• {lifestyle}")

                st.subheader("总体建议")
                st.success(recommendations["general_recommendations"])

                # 显示舌象特征对应的中医解释
                st.header("📚 中医舌诊知识")
                st.markdown("""
                **舌质颜色解释：**
                - 淡红：正常舌色，气血调和
                - 淡白：主虚证、寒证，多为阳气不足或气血两虚
                - 红：主热证，多为体内有热
                - 暗红/紫暗：主瘀血，多为气血运行不畅

                **舌苔解释：**
                - 薄白：正常舌苔，胃气充足
                - 白腻：主湿浊、痰饮、寒湿
                - 黄腻：主湿热、痰热、食积化热
                - 少苔/无苔：主阴虚、气阴两虚

                **舌体解释：**
                - 正常：气血充足
                - 胖大：主气虚、阳虚、水湿内停
                - 瘦小：主阴血亏虚
                - 有齿痕：主脾虚、湿盛
                """)

    # 如果没有上传文件，显示示例图片和说明
    else:
        st.info("👆 请上传您的舌苔照片以开始分析")

        # 显示示例图片
        st.subheader("示例图片")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.image("https://via.placeholder.com/300x200?text=正常舌苔", caption="正常舌苔示例")
        with col2:
            st.image("https://via.placeholder.com/300x200?text=舌苔白腻", caption="舌苔白腻示例")
        with col3:
            st.image("https://via.placeholder.com/300x200?text=舌苔黄腻", caption="舌苔黄腻示例")


# 运行应用
if __name__ == "__main__":
    main()