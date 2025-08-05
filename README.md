```markdown
# 🧠 Embodied Tactile Perception of Soft Object Properties

This repository supports the paper "Embodied Tactile Perception of Soft Object Properties" and provides:

- A representative subset (5 out of 32 objects) of the raw tactile dataset for both skin types 
- Preprocessed train/val/test splits for one interaction type (e.g., `precession`) for entire preprocessed dataset to evaluate train.py, test.py
- Pretrained models for predicting interpretable object properties from latent tactile representations
- Plotting scripts for UMAP, Distance and Multimodality

## 📦 Dataset Access

A representative subset of the dataset (≈2.3 GB) is available for public download:

🔗 **[Download Subset (14 GB)](https://drive.google.com/file/d/1kAkIVdUE4aZ14MwaYkYG_7kUjKIVOQVl/view?usp=sharing)**

This subset contains:
- FSR pressure maps (normalized)
- Accelerometer spectrograms
- Latent visuo-tactile parameters
- Ground-truth object properties (frequency, amplitude, stiffness, heterogeneity)

📁 Place the downloaded files in the `dataset/` directory to run experiments with the provided codebase.

---

### 🗃️ Full Dataset (≈200 GB)

The full dataset includes high-resolution multi-modal recordings across all objects, skin, and interaction types.

To request access to the complete dataset, please send an email to:

📬 **anirvan.dutta95@gmail.com**

Include:
- Your name and affiliation
- Intended use of the dataset
- Any relevant publications or projects

We aim to respond within 2–3 business days.


## 📁 Directory Structure

```Unpacked zip folder - 
EmbodiedTactilePerception/
├── dataset/
│   ├── raw/                         # Raw tactile data (h5 format)
│   └── processed/precession/[skin_type]       # Train/val/test splits
├── results/                         # Output of trained models and predictions
│   ├── acc/                         # Accelerometer-only
│   ├── fsr_t/                       # FSR top layer
│   ├── fsr_b/                       # FSR bottom layer
│   ├── fsr_tb/                      # FSR top + bottom
│   ├── multi_e/                     # Early fusion multimodal
│   └── multi_l/                     # Late fusion multimodal
├── preprocess_dataset.py           # Main preprocessing script
├── prepare_data.py                 # Data restructuring utilities
├── train.py                        # Model training script
├── test.py                         # Model evaluation script
├── plot_distance.py                # Latent distance plot
├── plot_umap.py                    # UMAP visualization
├── evaluate_regression.py          # Regression evaluation tool (must be run before plotting)
├── networks.py                     # Encoder-decoder architectures
├── latent_filter.py                # Proposed latent filter implementation (Results Section 2.3)
├── requirements.txt
└── README.md


---

## 🔧 Setup Instructions
Tested on Python == 3.8.10, Ubuntu 20.04

### 1. Install dependencies

pip install -r requirements.txt
````
---
## 🚀 Pipeline Execution Steps

Execute the following scripts in order:

```bash
# Step 1: Preprocess dataset (converts .h5 to pickle format)
python preprocess_dataset.py          # Validates Methods Section 4.2, also generates raw visualisation plot

# Step 2: Prepare training/validation/test splits
python prepare_data.py              # Validates Methods Section 4.2

# Step 3: Train the latent filter on precession interaction
visdom # If browser based visualisation of learning is required,
# In another terminal - # set parameter to false if visualisation is not required
python train.py --validate True --visdom True --showplots True   # Train the latent filter

# Step 4: Evaluate trained models on test set
python test.py

# Step 5: Please change condition type to load specific modality type
python plot_umap.py         # Precession row of Fig 4a

# Step 6: Please change condition type to load specific modality type
python plot_distance.py    # Precession row of Fig 4b

# Step 7: Run regression evaluation (required before plotting)
python evaluate_regression.py

# Step 8: Plot multimodality evaluation for precession
python plot_multimodality_result.py
```

> skin types (`ecoflex-00-31`, `dragonskin-30`) can be configured in the scripts.

---

## 🧪 Pretrained Models

Pretrained latent_filter models are results/[skin_type]/precession/

acc/latent_model.pth      - Latent filter using only accelerometer input  
fsr_t/latent_model.pth    - Latent filter using FSR top layer only  
fsr_b/latent_model.pth    - Latent filter using FSR bottom layer only  
fsr_tb/latent_model.pth   - Latent filter using both FSR top and bottom layers  
multi_e/latent_model.pth  - Latent filter using early fusion of all modalities  
multi_l/latent_model.pth  - Latent filter using late fusion of modality-specific encoders  


You can load and use them directly in `test.py`.

---
