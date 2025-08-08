# YOLOv12 with Attention & Occlusion Modules for VisDrone2019

## 🚁 Overview

This is an advanced object detection pipeline implementing **YOLOv12** with custom attention mechanisms and occlusion handling, specifically designed for aerial drone imagery using the **VisDrone2019 dataset**.

## ✨ Key Features

- **🔍 CBAM Attention Module**: Combines channel and spatial attention for enhanced feature representation
- **🎯 Occlusion-Aware Module**: Handles occluded objects common in aerial imagery
- **🛡️ Robust Data Loading**: Multi-format support (VisDrone & YOLO formats) with extensive error handling
- **📊 Advanced Loss Function**: Multi-component YOLO loss with proper weighting and stability features
- **🚀 Modern Architecture**: SiLU activations, batch normalization, and gradient clipping
- **📈 Comprehensive Evaluation**: NMS post-processing, visualization, and metrics calculation
- **💾 Model Management**: Automatic checkpointing and resuming capabilities

## 🏗️ Model Architecture

```
Input (416×416×3)
    ↓
Backbone (5-layer CNN)
    ↓
CBAM Attention Module
    ↓
Occlusion-Aware Module
    ↓
Feature Pyramid Network
    ↓
Detection Head (3 anchors per grid cell)
```

## 📋 Requirements

### System Requirements
- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ RAM
- 10GB+ disk space

### Dependencies
```bash
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Installation
```bash
git clone <repository-url>
cd yolov12-visdrone
pip install -r requirements.txt
```

### 2. Data Preparation
```bash
# Download VisDrone2019 dataset
# Extract to /workspace/data/visdrone/
# Or modify Config.DATA_DIR in the script

# Expected structure:
/workspace/data/visdrone/
├── VisDrone2019-DET-train/
│   ├── images/
│   └── annotations/
├── VisDrone2019-DET-val/
│   ├── images/
│   └── annotations/
└── VisDrone2019-DET-test-dev/
    └── images/
```

### 3. Training
```bash
python yolov12_visdrone_fixed.py
```

### 4. Configuration
Modify the `Config` class in the script to adjust:
- Data paths
- Model parameters
- Training hyperparameters
- Device settings

## 📊 Configuration Options

```python
class Config:
    # Data
    DATA_DIR = "/workspace/data/visdrone"
    
    # Model
    IMG_SIZE = 416
    BATCH_SIZE = 8
    NUM_CLASSES = 10
    
    # Training
    EPOCHS = 20
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    
    # Detection
    CONF_THRESH = 0.5
    IOU_THRESH = 0.4
```

## 🎯 VisDrone Classes

The model detects 10 object classes:
1. Pedestrian
2. People
3. Bicycle
4. Car
5. Van
6. Truck
7. Tricycle
8. Awning-tricycle
9. Bus
10. Motor

## 📈 Training Features

- **Cosine Annealing**: Learning rate scheduling
- **Gradient Clipping**: Prevents exploding gradients
- **Mixed Precision**: Memory efficient training
- **Data Augmentation**: Color jittering and normalization
- **Loss Monitoring**: Real-time loss tracking
- **Checkpointing**: Automatic model saving

## 🔧 Advanced Features

### Attention Mechanism
- **Channel Attention**: Global average/max pooling with FC layers
- **Spatial Attention**: Spatial feature enhancement
- **Integration**: Multiplicative attention application

### Occlusion Handling
- **Residual Connections**: Preserves information flow
- **Dropout Regularization**: Prevents overfitting
- **Feature Enhancement**: Improves occluded object detection

### Loss Function
- **Coordinate Loss**: MSE for bounding box regression
- **Confidence Loss**: Binary cross-entropy for objectness
- **Classification Loss**: Cross-entropy for multi-class prediction
- **Balanced Weighting**: λ_coord=5.0, λ_obj=1.0, λ_noobj=0.5, λ_class=1.0

## 📊 Output Files

After training, the following files are generated:
- `best_model.pth`: Best performing model
- `checkpoint_epoch_*.pth`: Periodic checkpoints
- `training_curves.png`: Loss curves visualization
- `val_predictions.png`: Validation predictions
- `test_predictions.png`: Test predictions

## 🚨 Error Handling

The code includes comprehensive error handling for:
- Missing data files
- Corrupted images
- Invalid annotations
- Memory issues
- NaN/Inf losses
- GPU/CPU compatibility

## 🔬 Research Applications

This implementation is suitable for:
- **Autonomous Drones**: Real-time object detection
- **Traffic Monitoring**: Aerial traffic analysis
- **Urban Planning**: City infrastructure monitoring
- **Emergency Response**: Disaster assessment
- **Agricultural Monitoring**: Crop and livestock tracking

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📚 References

- [VisDrone Dataset](http://aiskyeye.com/)
- [YOLO: Real-Time Object Detection](https://pjreddie.com/darknet/yolo/)
- [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521)
- [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```python
   # Reduce batch size
   Config.BATCH_SIZE = 4
   ```

2. **No Ground Truth Data**
   - Check annotation file paths
   - Verify annotation format
   - Ensure proper class indexing

3. **Slow Training**
   ```python
   # Reduce image size
   Config.IMG_SIZE = 320
   # Reduce workers
   num_workers = 0
   ```

4. **NaN Loss**
   - Check data preprocessing
   - Verify anchor sizes
   - Adjust learning rate

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the code comments
3. Open an issue on GitHub
4. Contact the development team

---

**Built with ❤️ for the Computer Vision Community**
