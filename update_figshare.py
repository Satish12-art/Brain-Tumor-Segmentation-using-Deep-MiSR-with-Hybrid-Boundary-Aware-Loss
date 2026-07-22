import json
import re

nb_path = "/Users/satishyadav/Downloads/DeepMiSR_v3/DeepMiSR_v3_Full_Pipeline.ipynb"

with open(nb_path, "r") as f:
    nb = json.load(f)

for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
        
    src = "".join(cell["source"])
    
    # 1. Imports
    if "import torch" in src and "import h5py" not in src:
        src = src.replace("import torch", "import h5py\nimport glob\nimport torch")
        
    # 2. Model in_chans (Cell 12)
    if "in_chans=4" in src:
        src = src.replace("in_chans=4", "in_chans=1")
    if "torch.zeros(1, 4, 512, 512)" in src:
        src = src.replace("torch.zeros(1, 4, 512, 512)", "torch.zeros(1, 1, 512, 512)")
        
    # 3. Dataset (Cell 4)
    if "class BrainTumorDataset(Dataset):" in src:
        new_dataset = """class BrainTumorDataset(Dataset):
    def __init__(self, image_paths=None, mask_paths=None, image_size=(512, 512), is_train=True, **kwargs):
        self.image_paths = image_paths if image_paths else []
        self.image_size = image_size
        self.is_train = is_train
        
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        mat_path = self.image_paths[idx]
        with h5py.File(mat_path, 'r') as f:
            img = np.array(f['cjdata']['image']).astype(np.float32)
            mask = np.array(f['cjdata']['tumorMask']).astype(np.float32)
            label = int(np.array(f['cjdata']['label'])[0][0])
            
        # Resize
        img = cv2.resize(img, self.image_size, interpolation=cv2.INTER_CUBIC)
        mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)
        
        # Apply label (1, 2, 3) to mask
        mask = mask * label
        
        # Normalize
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
            
        # Add channel dim (1, H, W)
        img = np.expand_dims(img, axis=0)
        
        img_t = torch.from_numpy(img).float()
        mask_t = torch.from_numpy(mask).long()
        return img_t, mask_t
"""
        # We replace the entire cell source with the new dataset class, and keep the imports at the top
        top_imports = src[:src.find("class BrainTumorDataset")]
        src = top_imports + new_dataset

    # 4. Cell 19 setup paths
    if "image_paths = []" in src:
        src = src.replace("image_paths = []   # empty → uses synthetic generator", 'image_paths = glob.glob("/Users/satishyadav/Downloads/DeepMiSR_v3/brain/dataset_files/*.mat")')
        src = src.replace("mask_paths  = []   # empty → uses synthetic generator", 'mask_paths = image_paths')
        src = src.replace("len(self.image_paths)", "len(image_paths)")
        
    # 5. Cell 11 & 27 visuals
    if "img_np = img_t.numpy().transpose(1,2,0)" in src:
        src = src.replace("img_np = img_t.numpy().transpose(1,2,0)", "img_np = img_t.numpy().transpose(1,2,0)\nif img_np.shape[-1] == 1: img_np = np.repeat(img_np, 4, axis=2)")
    
    if "axes[0, 0].imshow(img_t[0].numpy()" in src:
        src = src.replace("img_t[1]", "img_t[0]").replace("img_t[2]", "img_t[0]").replace("img_t[3]", "img_t[0]")
        
    # Rewrite cell lines properly
    cell["source"] = [line + "\n" for line in src.split("\n")]

with open(nb_path, "w") as f:
    json.dump(nb, f, indent=1)
print("Notebook Figshare integration complete.")
