# Queensland Longhorn Beetle Detection

A computer vision project for identifying potential Queensland Longhorn Beetle (QLB) infestations in trees using deep learning and image classification.

## Overview

The Queensland Longhorn Beetle (QLB) is an invasive wood-boring beetle that poses a threat to trees and surrounding ecosystems. Early identification of infestations can help support monitoring and management efforts.

This project explores the use of deep learning to classify tree images into two categories:

- **Healthy:** No visible indicators of infestation detected by the model.
- **Infested:** The model identifies characteristics associated with a potential infestation.

The project uses a vision transformer-based feature extraction pipeline and a binary classification head to generate predictions from uploaded images.

## Web Interface

A web interface was developed to make the QLB detection model accessible and easier to use. Users can interact with the application through a browser-based interface and submit tree images for classification.

**Try the application:** [QLB Tree Health Classifier](https://qlb-web-navy.vercel.app/)

The interface provides a user-friendly way to access the model's image classification capabilities without needing to run the backend locally.

## Model Architecture

The current implementation uses **DINOv2 (facebook/dinov2-small)** as its pretrained vision backbone.

The classification pipeline consists of:

1. **Image preprocessing:** Input images are converted to RGB and resized to 224 × 224 pixels.
2. **Feature extraction:** DINOv2 extracts visual representations from the input image.
3. **Feature aggregation:** The CLS token and mean patch-token representations are combined.
4. **Classification:** A neural network classification head with dropout and a sigmoid output predicts the likelihood of infestation.
5. **Prediction:** Images are classified as either `HEALTHY` or `INFESTED` using a 0.5 decision threshold.

## Technology Stack

- Python
- PyTorch
- TensorFlow / Keras
- Hugging Face Transformers
- DINOv2
- FastAPI
- NumPy
- Pillow

## Repository Structure

```text
qlb_detect/
│
├── app/
│   ├── api/
│   │   └── endpoints.py
│   │
│   ├── core/
│   │   └── config.py
│   │
│   ├── services/
│   │   └── model_loader.py
│   │
│   ├── __init__.py
│   └── main.py
│
├── models/
│   └── Weights.weights.h5
│
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ctao6/qlb_detect
cd qlb_detect
```

Create and activate a virtual environment:

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Start the FastAPI server using Uvicorn:

```bash
uvicorn app.main:app --reload
```

Once running, the API will be accessible at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

## API Usage

### `POST /predict`

Accepts an image upload and returns a binary classification prediction.

**Input:**
- An image file submitted as multipart form data.
- Parameter name: `file`

**Example response:**

```json
{
    "status": "success",
    "label": "INFESTED",
    "confidence": 94.52,
    "raw_score": 0.9452
}
```

The confidence score represents the model's confidence in its predicted class, based on the sigmoid output and the 0.5 classification threshold.

## Model Weights

The project uses trained classification-head weights stored in HDF5 format.

The application supports configuring the weights file path through the `WEIGHTS_PATH` environment variable.

## Limitations

- Predictions are based on image features and should not be treated as definitive confirmation of an infestation.
- Model performance depends on the quality and representativeness of the training data.
- Further validation is necessary before applying predictions to real-world pest monitoring.

## Future Work

Potential directions for further development include:

- Expanding and diversifying the training dataset.
- Evaluating model performance across different tree species and environmental conditions.
- Improving prediction reliability and confidence calibration.
- Exploring deployment options for practical field use.

## Acknowledgments

This project uses the pretrained DINOv2 vision model developed by Meta AI.

- [DINOv2](https://github.com/facebookresearch/dinov2)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [FastAPI](https://fastapi.tiangolo.com/)
