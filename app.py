import streamlit as st
import os
import tempfile
import shutil
from PIL import Image

# Import the backend engine you built
from main import SubjectAwareCurator

st.set_page_config(page_title="IMGCSE", page_icon="", layout="wide")
# --- CACHE THE HEAVY AI MODELS ---
@st.cache_resource
def load_ai_engine():
    # This ensures PyTorch models only load into memory ONCE
    return SubjectAwareCurator()

# Get the cached engine
curator = load_ai_engine()

st.title("🎞️ Image Classification and Suggestion Enchancement Engine")
st.markdown("Upload your trip photos. ImgCSE engine would automatically group similar scenes, suggest and enchance the best photo.")

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown("Adjust these if the AI is grouping photos incorrectly.")
    
    time_gap = st.slider("Time Gap", min_value=1, max_value=30, value=10, 
                         help="If you take a break longer than this, the AI assumes you are in a new 'Chapter'.")
    
    strictness = st.slider("Visual Strictness", min_value=0.10, max_value=0.50, value=0.30, step=0.05,
                           help="Lower = Stricter matching. Raise this if the AI is splitting one scene into too many folders.")

# --- MAIN UI ---
uploaded_files = st.file_uploader("Select your raw photos", accept_multiple_files=True, type=['jpg', 'jpeg', 'png', 'webp'])

if st.button("Curate & Enhance My Photos", type="primary"):
    if not uploaded_files:
        st.warning("Please upload some photos first!")
    else:
        # Create temporary folders to hold the images while the model runs securely
        with tempfile.TemporaryDirectory() as temp_input_dir:
            with tempfile.TemporaryDirectory() as temp_output_dir:
                
                # 1. Save all uploaded files from the browser to the temporary input folder
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(temp_input_dir, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                
                # 2. Run your existing AI Pipeline
                with st.spinner('AI is organizing the timeline, detecting subjects, and color grading aesthetics... (This may take a minute)'):
                    # Initialize your engine with the slider values
                    curator = SubjectAwareCurator(
                        phash_thresh=4, 
                        dbscan_eps=strictness, 
                        min_samples=1, 
                        time_gap_threshold=time_gap * 60
                    )
                    curator.run_pipeline(temp_input_dir, temp_output_dir)
                
                st.success("Curation Complete! Scroll down to see your Hero Shots.")
                
                # 3. Create a downloadable ZIP of the entire curated folder structure
                zip_path = shutil.make_archive(os.path.join(tempfile.gettempdir(), "Curated_Camera_Roll"), 'zip', temp_output_dir)
                
                with open(zip_path, "rb") as fp:
                    st.download_button(
                        label="📦 Download Full Curated Folder (ZIP)",
                        data=fp,
                        file_name="Curated_Camera_Roll.zip",
                        mime="application/zip",
                    )
                
                # 4. Display the Enhanced Hero Shots on the Web Page
                st.divider()
                st.subheader("🏆 Your Enhanced Best Shots")
                
                cols = st.columns(3) # Create a 3-column grid for the UI
                col_index = 0
                
                for root, dirs, files in os.walk(temp_output_dir):
                    # We only want to display the ENHANCED images on the main feed
                    for file in files:
                        if file.startswith("ENHANCED_HERO_SCORE_"):
                            img_path = os.path.join(root, file)
                            folder_name = os.path.basename(root) # e.g., Chapter_0_Valley_0
                            
                            # Extract the score from the filename: ENHANCED_HERO_SCORE_123_...
                            try:
                                score_str = file.split("_")[3] 
                            except:
                                score_str = "N/A"
                            
                            # Clean up the folder name for display
                            display_name = " ".join(folder_name.split("_")[1:-1]).title()
                            if not display_name:
                                display_name = "Scene"
                                
                            # Display it in the grid
                            with cols[col_index % 3]:
                                st.image(Image.open(img_path), use_container_width=True)
                                
                                
                            col_index += 1