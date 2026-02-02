# Skin Cancer Detection - Usage Guide

## 🚀 Quick Start

### 1. Installation

```bash
# Install required packages
pip install -r requirements.txt
```

### 2. Run the Application

```bash
# Launch the Streamlit app
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### 3. Using the Application

## 📋 Features

### Single Image Prediction

1. **Upload Image**: Click "Browse files" and select a skin lesion image (JPG, JPEG, or PNG)
2. **View Image**: The original image will be displayed
3. **Analyze**: Click the "Analyze Image" button
4. **Results**: View:
   - Predicted class (BCC, Melanoma, or Nevus)
   - Confidence percentage
   - Detailed diagnosis information
   - Probability distribution chart
   - Grad-CAM visualization (showing important regions)

### Batch Processing

1. Navigate to the "Batch Analysis" tab
2. Upload multiple images at once
3. Click "Analyze All Images"
4. View comprehensive results including:
   - Individual predictions for each image
   - Summary statistics
   - Distribution charts
   - Downloadable CSV report

### Configuration Options

**Sidebar Settings:**

- **Model Source**:
  - Create New Model: Uses untrained MobileNetV2 architecture
  - Load Trained Model: Load a pre-trained model (.h5 file)
- **Show Grad-CAM Visualization**: Toggle heatmap visualization
- **Show Detailed Analysis**: Toggle detailed medical information

## 🎯 Model Information

### Architecture

- **Base Model**: MobileNetV2 (Transfer Learning)
- **Input Size**: 224×224 pixels
- **Output Classes**: 3 (BCC, Melanoma, Nevus)

### Custom Layers

```
MobileNetV2 (ImageNet weights)
    ↓
Global Average Pooling
    ↓
Dense(256, ReLU) → Dropout(0.2)
    ↓
Dense(64, ReLU) → Dropout(0.1)
    ↓
Dense(3, Softmax)
```

### Performance Metrics

- **Test Accuracy**: 97.47%
- **Precision**: 97%
- **F1-Score**: 98%
- **AUC**: 0.99

### Class-Specific Sensitivity

- **Basal Cell Carcinoma (BCC)**: 100%
- **Melanoma**: 96%
- **Nevus**: 98%

## 📊 Dataset

**ISIC Skin Cancer Challenge 2019**

- Total Images: 12,445
- Training Images: 12,295
- Testing Images: 150
- Classes: 3 (BCC, Melanoma, Nevus)
- Source: https://challenge.isic-archive.com/data/

### Class Distribution

- Basal Cell Carcinoma: 3,273 images
- Melanoma: 4,472 images
- Nevus (Benign): 4,550 images

## 🔬 Technical Details

### Image Preprocessing

1. Resize to 224×224 pixels
2. Convert to RGB numpy array
3. Normalize pixel values (0-1 range)
4. Expand dimensions for batch processing

### Grad-CAM Visualization

- **Purpose**: Highlights image regions important for prediction
- **Layer**: block_16_depthwise (last convolutional layer)
- **Method**: Gradient-weighted Class Activation Mapping
- **Output**: Heatmap overlay on original image

## 📁 Project Structure

```
Skin_Cancer_Detection_Transfer_Learning/
├── app.py                                  # Main Streamlit application
├── requirements.txt                        # Python dependencies
├── README.md                              # Project overview
├── Skin_Cancer_Model_MobileNetV2.ipynb   # Training notebook
├── Skin Cancer data preparation.ipynb     # Data preprocessing
├── ISIC_2019_Training_GroundTruth.csv    # Dataset labels
├── roc.png                                # ROC curve visualization
└── thumbnail.png                          # Sample images
```

## ⚙️ Technical Requirements

- Python 3.8+
- TensorFlow 2.10+
- Streamlit 1.20+
- 4GB+ RAM recommended
- GPU optional (but recommended for training)

## 🎨 UI Features

### Modern Design

- Gradient backgrounds
- Interactive charts (Plotly)
- Responsive layout
- Color-coded results (Red for Melanoma, Green for Nevus, Blue for BCC)
- Professional medical styling

### Interactive Components

- File upload with drag-and-drop
- Real-time prediction
- Downloadable results
- Progress indicators
- Tooltips and help text

## 🔍 Understanding the Results

### Prediction Classes

**1. Basal Cell Carcinoma (BCC)**

- Most common skin cancer type
- Rarely metastasizes but locally invasive
- Characteristics: Pearly/waxy bumps, flat flesh-colored lesions
- Risk: Low metastasis, requires treatment

**2. Melanoma**

- Most serious skin cancer type
- Can spread to other body parts
- Characteristics: Large brownish spots, changing moles
- Risk: High metastasis, requires immediate attention

**3. Nevus (Benign)**

- Common benign mole
- Generally harmless
- Characteristics: Small dark spots, uniform color
- Risk: Benign, no immediate concern

### Confidence Scores

- **>90%**: High confidence prediction
- **70-90%**: Moderate confidence
- **<70%**: Low confidence (review recommended)

### Grad-CAM Interpretation

- **Red/Yellow regions**: High importance for prediction
- **Blue/Green regions**: Low importance
- Focus on lesion-specific features (borders, color, texture)

## ⚠️ Important Warnings

### Medical Disclaimer

> **This tool is for educational and research purposes ONLY.**
>
> - NOT a replacement for professional medical diagnosis
> - Always consult qualified dermatologists
> - Early detection is crucial for treatment
> - Do not make medical decisions based solely on this tool

### Limitations

- Model trained on specific dataset (ISIC 2019)
- May not generalize to all skin types
- Image quality affects accuracy
- Lighting conditions matter
- Requires clear, focused images

## 🛠️ Troubleshooting

### Common Issues

**1. Model Not Loading**

- Ensure .h5 file path is correct
- Check file permissions
- Verify TensorFlow installation

**2. Image Upload Fails**

- Use supported formats (JPG, JPEG, PNG)
- Check file size (<200MB)
- Ensure image is not corrupted

**3. Grad-CAM Not Showing**

- Disable and re-enable the option
- Check TensorFlow version compatibility
- Some model architectures may not support Grad-CAM

**4. Slow Performance**

- Close other applications
- Use smaller images
- Consider GPU acceleration
- Reduce batch size

## 📈 Future Enhancements

Potential improvements:

- [ ] Support for additional cancer types
- [ ] Model retraining capability
- [ ] Multi-model ensemble predictions
- [ ] Integration with medical databases
- [ ] Mobile app version
- [ ] Real-time camera feed analysis
- [ ] Export detailed PDF reports
- [ ] User authentication and history

## 📝 How to Use Pre-trained Model

If you have a trained model file:

1. Place the `.h5` model file in the project directory
2. Launch the app: `streamlit run app.py`
3. In the sidebar, select "Load Trained Model"
4. Enter the model filename (e.g., `model_v1.h5`)
5. Upload and analyze images

## 🧪 Testing the Application

### Test Cases

1. **Single Prediction**

   - Upload clear lesion image
   - Verify prediction accuracy
   - Check Grad-CAM visualization

2. **Batch Processing**

   - Upload 5-10 images
   - Verify all predictions complete
   - Download and check CSV results

3. **Edge Cases**
   - Very dark images
   - Very light images
   - Blurry images
   - Non-lesion images

## 📊 Expected Workflow

```mermaid
graph TD
    A[Upload Image] --> B[Preprocess]
    B --> C[Model Prediction]
    C --> D[Display Results]
    D --> E{Show Grad-CAM?}
    E -->|Yes| F[Generate Heatmap]
    E -->|No| G[Show Probabilities]
    F --> G
    G --> H[Medical Disclaimer]
```

## 🎓 Educational Use

This project is ideal for:

- Medical imaging students
- ML/AI enthusiasts
- Computer vision researchers
- Healthcare professionals learning AI
- Academic coursework

## 📚 References

1. ISIC Skin Cancer Challenge: https://challenge.isic-archive.com/
2. MobileNetV2 Paper: https://arxiv.org/abs/1801.04381
3. Grad-CAM: https://arxiv.org/abs/1610.02391
4. Transfer Learning Guide: https://www.tensorflow.org/guide/keras/transfer_learning

## 📄 License

Please check the project repository for license information.

## 🙏 Acknowledgments

- ISIC Archive for the dataset
- TensorFlow/Keras teams
- Streamlit developers
- Medical imaging community

---

**Remember**: This is a screening tool. Always consult healthcare professionals for medical concerns.
