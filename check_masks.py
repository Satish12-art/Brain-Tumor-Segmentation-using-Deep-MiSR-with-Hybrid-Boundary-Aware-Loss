import h5py
import glob
import numpy as np

DATASET_DIR = "/Users/satishyadav/Downloads/DeepMiSR_v3/brain/dataset_files"
all_paths = sorted([p for p in glob.glob(f"{DATASET_DIR}/*.mat") if "cvind" not in p])
path = all_paths[0]

try:
    with h5py.File(path, 'r') as f:
        print("File opened with h5py!")
        print("Keys:", list(f.keys()))
        msk = np.array(f['cjdata']['tumorMask'])
        print(f"Mask sum: {msk.sum()}")
except Exception as e:
    print("h5py failed:", e)
