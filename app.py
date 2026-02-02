"""
Skin Cancer Detection Using Transfer Learning - MobileNetV2
A comprehensive Streamlit application for detecting skin cancer types:
- Basal Cell Carcinoma (BCC)
- Melanoma
- Nevus (Benign)
"""

import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
from tensorflow.keras import layers
from tensorflow.keras.preprocessing import image
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO
import os

# Page configuration
st.set_page_config(
    page_title="Skin Cancer Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Dark Theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    /* Global font */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main container - Dark background */
    .main {
        background: #0f0f23;
    }
    
    /* App background - Dark with subtle gradient */
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    /* Headers - Vibrant gradient text */
    h1 {
        color: #e2e8f0;
        font-weight: 700;
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #9f7aea 0%, #00d4ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-shadow: 0 0 30px rgba(159, 122, 234, 0.3);
    }
    
    h2, h3 {
        color: #cbd5e0;
        font-weight: 600;
    }
    
    /* Metric boxes - Dark cards */
    .metric-box {
        background: rgba(26, 26, 46, 0.8);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.4);
        border: 1px solid rgba(159, 122, 234, 0.2);
        margin: 10px 0;
    }
    
    /* Info boxes - Purple gradient */
    .info-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        margin: 15px 0;
        font-weight: 500;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Success box - Teal gradient */
    .success-box {
        background: linear-gradient(135deg, #0ea5e9 0%, #10b981 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        margin: 15px 0;
        font-weight: 500;
        box-shadow: 0 8px 20px rgba(16, 185, 129, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Warning box - Orange/Red gradient */
    .warning-box {
        background: linear-gradient(135deg, #f59e0b 0%, #ef4444 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        margin: 15px 0;
        font-weight: 500;
        box-shadow: 0 8px 20px rgba(239, 68, 68, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Sidebar - Dark with purple accent */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(159, 122, 234, 0.2);
    }
    
    /* Buttons - Glowing purple */
    .stButton>button {
        background: linear-gradient(135deg, #9f7aea 0%, #667eea 100%);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 12px 28px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(159, 122, 234, 0.4);
        font-size: 16px;
    }
    
    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(159, 122, 234, 0.6);
        background: linear-gradient(135deg, #b794f4 0%, #7c3aed 100%);
    }
    
    /* File uploader - Neon border */
    .uploadedFile {
        border: 2px dashed #9f7aea;
        border-radius: 15px;
        padding: 20px;
        background: rgba(26, 26, 46, 0.6);
    }
    
    /* Progress bar - Purple gradient */
    .stProgress > div > div {
        background: linear-gradient(90deg, #9f7aea 0%, #00d4ff 100%);
    }
    
    /* Tabs - Dark styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(26, 26, 46, 0.6);
        padding: 10px;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #cbd5e0;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #9f7aea 0%, #667eea 100%);
        color: white;
    }
    
    /* Dataframe - Dark theme */
    .stDataFrame {
        background: rgba(26, 26, 46, 0.8);
        border-radius: 10px;
        border: 1px solid rgba(159, 122, 234, 0.2);
    }
    
    /* Metrics - Enhanced glow */
    [data-testid="stMetricValue"] {
        color: #9f7aea;
        font-size: 28px;
        font-weight: 700;
    }
    
    /* Info/Warning/Success boxes from Streamlit */
    .stAlert {
        background: rgba(26, 26, 46, 0.8);
        border-left: 4px solid #9f7aea;
        border-radius: 10px;
    }
    
    /* Image containers */
    .stImage {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.4);
    }
    
    /* Text inputs */
    .stTextInput > div > div > input {
        background: rgba(26, 26, 46, 0.8);
        color: #e2e8f0;
        border: 1px solid rgba(159, 122, 234, 0.3);
        border-radius: 8px;
    }
    
    /* Radio buttons */
    .stRadio > div {
        background: rgba(26, 26, 46, 0.6);
        padding: 10px;
        border-radius: 10px;
    }
    
    /* Checkboxes */
    .stCheckbox {
        color: #cbd5e0;
    }
    
    /* Download button */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #0ea5e9 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.4);
    }
    
    .stDownloadButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(0, 212, 255, 0.6);
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #9f7aea;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #1a1a2e;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #9f7aea 0%, #667eea 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #b794f4 0%, #7c3aed 100%);
    }
</style>
""", unsafe_allow_html=True)

# Class definitions
CLASS_NAMES = ["Basal Cell Carcinoma", "Melanoma", "Nevus"]
CLASS_DICT = {
    "Basal Cell Carcinoma": 0,
    "Melanoma": 1,
    "Nevus": 2
}

# Class descriptions
CLASS_INFO = {
    "Basal Cell Carcinoma": {
        "description": "The most common type of skin cancer. It rarely spreads but can be locally invasive.",
        "characteristics": "Pearly or waxy bump, flat flesh-colored or brown scar-like lesion",
        "risk": "Low metastasis risk, but requires treatment"
    },
    "Melanoma": {
        "description": "The most serious type of skin cancer. Can spread to other parts of the body.",
        "characteristics": "Large brownish spot with darker speckles, mole that changes in color/size/feel",
        "risk": "High metastasis risk, requires immediate attention"
    },
    "Nevus": {
        "description": "Common benign skin lesion (mole). Generally harmless.",
        "characteristics": "Small dark brown spots, uniform color, regular borders",
        "risk": "Benign - No immediate medical concern"
    }
}

@st.cache_resource
def create_model():
    """Create MobileNetV2 model architecture"""
    conv_base = MobileNetV2(
        include_top=False,
        input_shape=(224, 224, 3),
        weights='imagenet'
    )
    
    for layer in conv_base.layers:
        layer.trainable = True
    
    x = conv_base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.1)(x)
    predictions = layers.Dense(3, activation='softmax')(x)
    
    model = Model(conv_base.input, predictions)
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    return model

@st.cache_resource
def load_trained_model(model_path):
    """Load pre-trained model"""
    if os.path.exists(model_path):
        return load_model(model_path)
    return None

def preprocess_image(img):
    """Preprocess image for model prediction"""
    # Resize to 224x224
    img_resized = img.resize((224, 224))
    
    # Convert to array
    img_array = image.img_to_array(img_resized)
    
    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)
    
    # Normalize
    img_array = img_array.astype('float32') / 255.0
    
    return img_array

def predict_image(model, img_array):
    """Make prediction on preprocessed image"""
    predictions = model.predict(img_array)
    pred_class_idx = np.argmax(predictions[0])
    pred_class = CLASS_NAMES[pred_class_idx]
    confidence = predictions[0][pred_class_idx] * 100
    
    return pred_class, confidence, predictions[0]

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="block_16_depthwise", pred_index=None):
    """Generate Grad-CAM heatmap"""
    # Create a model that maps the input image to the activations
    grad_model = tf.keras.models.Model(
        [model.inputs], 
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    # Compute gradient
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    # Gradient of the output neuron with regard to the output feature map
    grads = tape.gradient(class_channel, last_conv_layer_output)
    
    # Vector where each entry is the mean intensity of the gradient over a feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Multiply each channel by "how important this channel is"
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize the heatmap
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def create_gradcam_overlay(img, heatmap, alpha=0.4):
    """Create Grad-CAM overlay on original image"""
    # Rescale heatmap to 0-255
    heatmap = np.uint8(255 * heatmap)
    
    # Apply colormap
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    
    # Create RGB heatmap
    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.size[0], img.size[1]))
    jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)
    
    # Convert original image to array
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    
    # Superimpose
    superimposed_img = jet_heatmap * alpha + img_array
    superimposed_img = tf.keras.preprocessing.image.array_to_img(superimposed_img)
    
    return superimposed_img

def plot_probability_chart(probabilities):
    """Create interactive probability chart using Plotly"""
    fig = go.Figure(data=[
        go.Bar(
            x=CLASS_NAMES,
            y=probabilities * 100,
            marker=dict(
                color=['#667eea', '#764ba2', '#f093fb'],
                line=dict(color='#2d3748', width=2)
            ),
            text=[f'{p*100:.2f}%' for p in probabilities],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Prediction Probabilities",
        xaxis_title="Class",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 100]),
        template="plotly_white",
        height=400,
        font=dict(family="Arial, sans-serif", size=12, color="#2d3748")
    )
    
    return fig

def main():
    # Header
    st.title("🔬 Skin Cancer Detection System")
    st.markdown("### Using Transfer Learning with MobileNetV2")
    
    # Sidebar
    with st.sidebar:
        st.image("https://i.ibb.co/MfmmrfJ/thumbnail.png", use_container_width=True)
        st.markdown("---")
        
        st.markdown("### 📊 Model Information")
        st.info("""
        **Architecture:** MobileNetV2
        
        **Classes:**
        - Basal Cell Carcinoma
        - Melanoma
        - Nevus (Benign)
        
        **Input Size:** 224×224 pixels
        
        **Performance:**
        - Accuracy: 97.47%
        - AUC: 0.99
        """)
        
        st.markdown("---")
        
        # Model loading option
        st.markdown("### ⚙️ Configuration")
        model_option = st.radio(
            "Select Model Source:",
            ["Create New Model", "Load Trained Model"]
        )
        
        model_path = None
        if model_option == "Load Trained Model":
            model_path = st.text_input(
                "Model Path (.h5 file):",
                value="model_v1.h5"
            )
        
        st.markdown("---")
        
        # Advanced options
        show_gradcam = st.checkbox("Show Grad-CAM Visualization", value=True)
        show_details = st.checkbox("Show Detailed Analysis", value=True)
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["📤 Single Prediction", "📊 Batch Analysis", "ℹ️ About"])
    
    with tab1:
        st.markdown("## Upload Image for Analysis")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a skin lesion image...",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear image of the skin lesion"
        )
        
        if uploaded_file is not None:
            # Display original image
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("### 📸 Original Image")
                img = Image.open(uploaded_file).convert('RGB')
                st.image(img, use_container_width=True)
            
            # Load/create model
            with st.spinner("Loading model..."):
                if model_option == "Load Trained Model" and model_path and os.path.exists(model_path):
                    model = load_trained_model(model_path)
                    st.success(f"✅ Loaded trained model from {model_path}")
                else:
                    model = create_model()
                    st.info("ℹ️ Using newly created model (not trained)")
            
            # Make prediction
            if st.button("🔍 Analyze Image", use_container_width=True):
                with st.spinner("Analyzing image..."):
                    # Preprocess
                    img_array = preprocess_image(img)
                    
                    # Predict
                    pred_class, confidence, probabilities = predict_image(model, img_array)
                    
                    with col2:
                        st.markdown("### 🎯 Prediction Results")
                        
                        # Result box
                        if pred_class == "Melanoma":
                            st.markdown(f"""
                            <div class="warning-box">
                                <h3>⚠️ {pred_class}</h3>
                                <h2>{confidence:.2f}% Confidence</h2>
                            </div>
                            """, unsafe_allow_html=True)
                        elif pred_class == "Nevus":
                            st.markdown(f"""
                            <div class="success-box">
                                <h3>✅ {pred_class}</h3>
                                <h2>{confidence:.2f}% Confidence</h2>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="info-box">
                                <h3>🔍 {pred_class}</h3>
                                <h2>{confidence:.2f}% Confidence</h2>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Class information
                        if show_details:
                            st.markdown("#### 📋 Diagnosis Information")
                            info = CLASS_INFO[pred_class]
                            st.markdown(f"**Description:** {info['description']}")
                            st.markdown(f"**Characteristics:** {info['characteristics']}")
                            st.markdown(f"**Risk Level:** {info['risk']}")
                    
                    # Probability chart
                    st.markdown("### 📊 Probability Distribution")
                    fig = plot_probability_chart(probabilities)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed probabilities
                    if show_details:
                        st.markdown("### 📈 Detailed Probabilities")
                        prob_df = pd.DataFrame({
                            'Class': CLASS_NAMES,
                            'Probability (%)': [f'{p*100:.2f}%' for p in probabilities],
                            'Confidence': probabilities
                        })
                        st.dataframe(prob_df, use_container_width=True, hide_index=True)
                    
                    # Grad-CAM visualization
                    if show_gradcam:
                        st.markdown("### 🔥 Grad-CAM Visualization")
                        st.info("Grad-CAM highlights the regions of the image that were most important for the prediction.")
                        
                        with st.spinner("Generating Grad-CAM..."):
                            try:
                                heatmap = make_gradcam_heatmap(img_array, model)
                                gradcam_img = create_gradcam_overlay(img, heatmap)
                                
                                col3, col4 = st.columns(2)
                                with col3:
                                    st.markdown("#### Heatmap")
                                    fig_heat, ax = plt.subplots()
                                    ax.imshow(heatmap, cmap='jet')
                                    ax.axis('off')
                                    st.pyplot(fig_heat)
                                
                                with col4:
                                    st.markdown("#### Overlay")
                                    st.image(gradcam_img, use_container_width=True)
                            except Exception as e:
                                st.warning(f"Could not generate Grad-CAM: {str(e)}")
                    
                    # Medical disclaimer
                    st.markdown("---")
                    st.warning("""
                    **⚠️ Medical Disclaimer:**
                    This is an AI-based screening tool and should NOT be used as the sole basis for diagnosis. 
                    Always consult with a qualified dermatologist or healthcare professional for proper medical advice and diagnosis.
                    """)
    
    with tab2:
        st.markdown("## Batch Image Analysis")
        st.info("Upload multiple images for batch processing")
        
        uploaded_files = st.file_uploader(
            "Choose multiple images...",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            st.write(f"📁 {len(uploaded_files)} images uploaded")
            
            # Load model
            with st.spinner("Loading model..."):
                if model_option == "Load Trained Model" and model_path and os.path.exists(model_path):
                    model = load_trained_model(model_path)
                else:
                    model = create_model()
            
            if st.button("🔍 Analyze All Images", use_container_width=True):
                results = []
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, file in enumerate(uploaded_files):
                    status_text.text(f"Processing {idx+1}/{len(uploaded_files)}: {file.name}")
                    
                    img = Image.open(file).convert('RGB')
                    img_array = preprocess_image(img)
                    pred_class, confidence, probabilities = predict_image(model, img_array)
                    
                    results.append({
                        'Image': file.name,
                        'Prediction': pred_class,
                        'Confidence (%)': f'{confidence:.2f}',
                        'BCC Prob': f'{probabilities[0]*100:.2f}%',
                        'Melanoma Prob': f'{probabilities[1]*100:.2f}%',
                        'Nevus Prob': f'{probabilities[2]*100:.2f}%'
                    })
                    
                    progress_bar.progress((idx + 1) / len(uploaded_files))
                
                status_text.text("✅ Analysis complete!")
                
                # Display results
                st.markdown("### 📊 Batch Results")
                results_df = pd.DataFrame(results)
                st.dataframe(results_df, use_container_width=True, hide_index=True)
                
                # Summary statistics
                st.markdown("### 📈 Summary Statistics")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    bcc_count = sum(1 for r in results if r['Prediction'] == 'Basal Cell Carcinoma')
                    st.metric("Basal Cell Carcinoma", bcc_count)
                
                with col2:
                    melanoma_count = sum(1 for r in results if r['Prediction'] == 'Melanoma')
                    st.metric("Melanoma", melanoma_count)
                
                with col3:
                    nevus_count = sum(1 for r in results if r['Prediction'] == 'Nevus')
                    st.metric("Nevus (Benign)", nevus_count)
                
                # Distribution chart
                distribution_data = {
                    'Class': CLASS_NAMES,
                    'Count': [bcc_count, melanoma_count, nevus_count]
                }
                fig = px.pie(
                    distribution_data, 
                    values='Count', 
                    names='Class',
                    title='Prediction Distribution',
                    color_discrete_sequence=['#667eea', '#764ba2', '#f093fb']
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Download results
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results (CSV)",
                    data=csv,
                    file_name="batch_analysis_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
    
    with tab3:
        st.markdown("## About This Application")
        
        st.markdown("""
        ### 🎯 Project Overview
        
        This application uses **Transfer Learning** with the **MobileNetV2** architecture to detect three types of skin lesions:
        
        1. **Basal Cell Carcinoma (BCC)** - Most common type of skin cancer
        2. **Melanoma** - Most dangerous type of skin cancer
        3. **Nevus** - Benign moles
        
        ### 📊 Model Performance
        
        The model was trained on the ISIC Skin Cancer Challenge 2019 dataset with:
        - **12,295 training images**
        - **150 test images**
        - **3 classes** (BCC, Melanoma, Nevus)
        
        **Performance Metrics:**
        - Test Accuracy: **97.47%**
        - Precision: **97%**
        - F1-Score: **98%**
        - AUC: **0.99**
        
        **Class-specific Sensitivity:**
        - BCC: **100%**
        - Melanoma: **96%**
        - Nevus: **98%**
        
        ### 🏗️ Architecture
        
        The model uses **MobileNetV2** as the base architecture with custom classification layers:
        - Global Average Pooling
        - Dense layers (256, 64 neurons)
        - Dropout for regularization
        - Softmax output layer (3 classes)
        
        ### 🔬 Features
        
        - **Single Image Prediction**: Upload and analyze individual images
        - **Batch Processing**: Analyze multiple images at once
        - **Grad-CAM Visualization**: See what the model focuses on
        - **Probability Distribution**: View confidence scores for all classes
        - **Detailed Reports**: Export results for further analysis
        
        ### ⚠️ Important Notes
        
        - This tool is for **educational and research purposes** only
        - **NOT a replacement** for professional medical diagnosis
        - Always consult healthcare professionals for medical concerns
        - Early detection is crucial for skin cancer treatment
        
        ### 📚 Dataset
        
        **ISIC Skin Cancer Challenge 2019**
        - Source: [ISIC Archive](https://challenge.isic-archive.com/data/)
        - Total Images: 12,445 (555 MB)
        - Training/Testing split: 80/20
        
        ### 👨‍💻 Technology Stack
        
        - **Framework**: TensorFlow/Keras
        - **Model**: MobileNetV2 (Transfer Learning)
        - **UI**: Streamlit
        - **Visualization**: Plotly, Matplotlib, Seaborn
        - **Image Processing**: OpenCV, Pillow
        
        ### 📄 Citation
        
        If you use this work, please cite:
        ```
        Skin Cancer Detection Using Transfer Learning
        Model: MobileNetV2
        Dataset: ISIC 2019 Skin Cancer Challenge
        ```
        """)
        
        st.markdown("---")
        st.markdown("### 📞 Contact & Support")
        st.info("""
        For questions, issues, or contributions, please check the project repository.
        
        **Remember**: This tool is for screening purposes only. Always seek professional medical advice.
        """)

if __name__ == "__main__":
    main()
