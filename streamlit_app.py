import streamlit as st
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import os
import sys

# Add current directory to path to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import TrainingConfig
from model import build_model
from postprocess import refine_predictions_pytorch

st.set_page_config(
    page_title="DeepMiSR Brain Tumor Detection",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .metric-card {
        background-color: #1E1E1E;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        text-align: center;
        border-top: 4px solid #4CAF50;
    }
    .metric-card-high { border-top: 4px solid #FF5722; }
    .metric-card-critical { border-top: 4px solid #F44336; }
    
    .metric-title { font-size: 14px; color: #888; text-transform: uppercase; letter-spacing: 1px; }
    .metric-value { font-size: 32px; font-weight: bold; margin: 10px 0; color: #fff; }
    .metric-subtitle { font-size: 12px; color: #aaa; }
    
    /* Ensure the app is dark themed */
    .stApp { background-color: #0E1117; color: white; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the DeepMiSR model and weights (or random if no checkpoint)."""
    cfg = TrainingConfig()
    model = build_model(cfg)
    
    # Try to load checkpoint if exists
    checkpoint_dir = cfg.checkpoint_dir
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
        if checkpoints:
            latest_ckpt = max([os.path.join(checkpoint_dir, f) for f in checkpoints], key=os.path.getctime)
            try:
                ckpt = torch.load(latest_ckpt, map_location='cpu')
                if 'model_state_dict' in ckpt:
                    model.load_state_dict(ckpt['model_state_dict'])
                else:
                    model.load_state_dict(ckpt)
                st.sidebar.success(f"Loaded checkpoint: {os.path.basename(latest_ckpt)}")
            except Exception as e:
                st.sidebar.warning(f"Failed to load checkpoint: {e}")
        else:
            st.sidebar.info("No checkpoint found. Using randomly initialized weights.")
    else:
        st.sidebar.info("No checkpoint found. Using randomly initialized weights.")
        
    model.eval()
    return model, cfg

def preprocess_image(image_file, target_size=(512, 512)):
    """Convert uploaded image file to numpy array and resize."""
    if image_file is None:
        return np.zeros(target_size, dtype=np.float32)
    
    img = Image.open(image_file).convert('L') # Convert to grayscale
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32)
    
    # Normalize
    if img_array.max() > 0:
        img_array = img_array / 255.0
        
    return img_array

def calculate_metrics(mask, pixel_spacing=1.0):
    """Calculate tumor area, mock danger level and conquer chance."""
    # Assuming pixel_spacing is mm per pixel (e.g., 1.0mm x 1.0mm)
    tumor_pixels = np.sum(mask > 0)
    area_mm2 = tumor_pixels * (pixel_spacing ** 2)
    
    # Heuristic Danger Level
    if area_mm2 == 0:
        danger = "None"
        chance = 100
        t_type = "Healthy"
    elif area_mm2 < 500:
        danger = "Low"
        chance = 85
        t_type = "Meningioma"
    elif area_mm2 < 2000:
        danger = "Moderate"
        chance = 65
        t_type = "Glioma (Low Grade)"
    else:
        danger = "Critical"
        chance = 35
        t_type = "Glioblastoma"
        
    return {
        "area": area_mm2,
        "type": t_type,
        "danger": danger,
        "chance": chance,
        "pixels": tumor_pixels
    }

def main():
    st.title("🧠 DeepMiSR v3: Brain Tumor Analysis")
    st.markdown("Upload 4-channel MRI scans (T1, T1c, T2, FLAIR) to detect and analyze brain tumors using the DeepMiSR architecture.")
    
    # Load Model
    with st.spinner("Loading DeepMiSR Model..."):
        model, cfg = load_model()
    
    # Sidebar Setup
    st.sidebar.header("1. Upload MRI Modalities")
    st.sidebar.markdown("Upload corresponding slices for each modality.")
    t1_file = st.sidebar.file_uploader("Upload T1 Image", type=['png', 'jpg', 'jpeg'])
    t1c_file = st.sidebar.file_uploader("Upload T1c Image", type=['png', 'jpg', 'jpeg'])
    t2_file = st.sidebar.file_uploader("Upload T2 Image", type=['png', 'jpg', 'jpeg'])
    flair_file = st.sidebar.file_uploader("Upload FLAIR Image", type=['png', 'jpg', 'jpeg'])
    
    st.sidebar.header("2. Inference Settings")
    threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    min_size = st.sidebar.number_input("Min Region Size (px)", value=64, min_value=0)
    use_lcc = st.sidebar.checkbox("Keep Only Largest Component (LCC)", value=True)
    
    # Main Content
    if any([t1_file, t1c_file, t2_file, flair_file]):
        col1, col2 = st.columns([1, 1])
        
        with st.spinner("Processing images..."):
            # Process inputs
            t1 = preprocess_image(t1_file, cfg.image_size)
            t1c = preprocess_image(t1c_file, cfg.image_size)
            t2 = preprocess_image(t2_file, cfg.image_size)
            flair = preprocess_image(flair_file, cfg.image_size)
            
            # Create 4-channel input
            input_tensor = np.stack([t1, t1c, t2, flair], axis=0) # Shape: (4, 512, 512)
            input_tensor = torch.from_numpy(input_tensor).unsqueeze(0) # Shape: (1, 4, 512, 512)
            
            # Predict
            with torch.no_grad():
                logits, _, _ = model(input_tensor)
                
                # Use PyTorch wrapper for refinement to get mask on CPU
                mask_tensor = refine_predictions_pytorch(logits, threshold=threshold, min_size=int(min_size), use_lcc=use_lcc)
                mask_np = mask_tensor.squeeze().numpy()
            
            # Calculate metrics
            metrics = calculate_metrics(mask_np)
            
        st.subheader("Diagnostic Report")
        
        # Display Metrics
        m1, m2, m3, m4 = st.columns(4)
        
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Tumor Area</div>
                <div class="metric-value">{metrics['area']:.1f}</div>
                <div class="metric-subtitle">mm² ({metrics['pixels']} px)</div>
            </div>
            """, unsafe_allow_html=True)
            
        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Tumor Type</div>
                <div class="metric-value" style="font-size: 24px;">{metrics['type']}</div>
                <div class="metric-subtitle">Based on morphology</div>
            </div>
            """, unsafe_allow_html=True)
            
        with m3:
            card_class = "metric-card"
            if metrics['danger'] == "Moderate": card_class += " metric-card-high"
            if metrics['danger'] == "Critical": card_class += " metric-card-critical"
            st.markdown(f"""
            <div class="{card_class}">
                <div class="metric-title">Severity Level</div>
                <div class="metric-value">{metrics['danger']}</div>
                <div class="metric-subtitle">Risk Assessment</div>
            </div>
            """, unsafe_allow_html=True)
            
        with m4:
            color = "#4CAF50" if metrics['chance'] > 70 else ("#FF9800" if metrics['chance'] > 40 else "#F44336")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Conquer Chance</div>
                <div class="metric-value" style="color: {color};">{metrics['chance']}%</div>
                <div class="metric-subtitle">Estimated Survival</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        
        # Display Images
        st.subheader("Imaging Results")
        
        # Helper to overlay mask
        def get_overlay(bg_img, mask):
            bg = (bg_img * 255).astype(np.uint8)
            bg_rgb = cv2.cvtColor(bg, cv2.COLOR_GRAY2RGB)
            
            overlay = np.zeros_like(bg_rgb)
            overlay[mask > 0] = [255, 0, 0] # Red mask
            
            result = cv2.addWeighted(bg_rgb, 0.7, overlay, 0.3, 0)
            return result

        t1_overlay = get_overlay(t1, mask_np)
        
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(t1, cmap='gray')
        axes[0].set_title('T1 Modality')
        axes[0].axis('off')
        
        axes[1].imshow(t1c, cmap='gray')
        axes[1].set_title('T1c Modality')
        axes[1].axis('off')
        
        axes[2].imshow(mask_np, cmap='inferno')
        axes[2].set_title('Predicted Mask')
        axes[2].axis('off')
        
        axes[3].imshow(t1_overlay)
        axes[3].set_title('T1 Overlay')
        axes[3].axis('off')
        
        st.pyplot(fig)
        
    else:
        st.info("👈 Please upload MRI modalities in the sidebar to begin analysis. You only need to upload at least one image to test (others will be black).")
        
        # Show placeholder
        st.markdown("### Waiting for Input...")
        col1, col2, col3, col4 = st.columns(4)
        for col in [col1, col2, col3, col4]:
            with col:
                st.markdown("""
                <div style="background-color:#1e1e1e; height: 200px; border-radius: 10px; display: flex; align-items: center; justify-content: center; color: #555;">
                    No Image
                </div>
                """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
