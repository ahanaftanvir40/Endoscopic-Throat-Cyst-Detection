"""
Simple unzip utility for Google Colab
Just change the paths below and run the file!
"""

import zipfile
import os

# ============================================================
# CHANGE THESE PATHS
# ============================================================
ZIP_PATH = '/content/Root_2.zip'  # Your zip file path
EXTRACT_TO = '/content/'          # Where to extract
# ============================================================


def unzip():
    """Extract the zip file"""
    try:
        print(f"Extracting: {ZIP_PATH}")
        print(f"To: {EXTRACT_TO}")
        print("-" * 50)
        
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_TO)
        
        print("✓ Done!")
        print(f"Files extracted to: {EXTRACT_TO}")
        
    except FileNotFoundError:
        print(f"❌ Error: Zip file not found: {ZIP_PATH}")
    except Exception as e:
        print(f"❌ Error: {e}")


# Run automatically when imported
if __name__ == "__main__":
    print("Run this in Colab:")
    print("  import utils.unzip")
    print("\nOr run the function:")
    print("  from utils.unzip import unzip")
    print("  unzip()")
